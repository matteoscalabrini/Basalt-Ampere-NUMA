// tests/kernels/cpu/pool_numa_wide_test.cpp - NUMA mode-10 wide-token parity, sparse W_down metadata,
// dirty refresh, duplicate slots, host-assist, and <G worker-count guard tests (CPU only).
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/mxfp4_avx2.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/numa.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace {

double bench_now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct NumaArena {
    int G = 0;
    size_t arena_bytes = 0;
    size_t stride = 0;
    uint8_t* ptr[8] = {};
    ~NumaArena() {
        for (int g = 0; g < G; ++g)
            if (ptr[g]) basalt::platform::free_numa_bound(ptr[g], arena_bytes);
    }
};

bool alloc_bench_arena(const cpu::ExpertPool& pool, const cpu::NativeFmt& f, int n_slots, bool sparse_down,
                       float neg_bias, NumaArena& out) {
    const int G = pool.numa_groups();
    const bool gateless = f.relu2_cap > 0.f;
    const size_t g_ff = (size_t) f.n_ff / (size_t) G;
    const size_t g_d = (size_t) f.n_embd / (size_t) G;
    const size_t gate_b = g_ff * (gateless ? f.up_row : f.gu_row);
    const size_t down_b = g_d * f.d_row;
    const size_t raw = (gateless ? 1u : 2u) * gate_b + down_b;
    const size_t stride = (raw + 63u) & ~size_t(63u);
    const size_t raw_arena = (size_t) n_slots * stride;
    const size_t arena_sz = (raw_arena + (2ull << 20) - 1) & ~((size_t) (2ull << 20) - 1);
    out.G = G;
    out.stride = stride;
    out.arena_bytes = arena_sz;

    std::atomic<bool> ok{true};
    std::vector<std::thread> th;
    for (int g = 0; g < G; ++g) {
        th.emplace_back([&, g] {
            const int pin = pool.numa_first_cpu(g);
            if (pin >= 0) (void) basalt::platform::pin_current_thread_to_cpu(pin);
            void* mem = basalt::platform::alloc_numa_bound(arena_sz, pool.numa_node_id(g));
            if (!mem) { ok.store(false); return; }
            out.ptr[g] = (uint8_t*) mem;
            // Fill deterministic realistic MXFP4 weights in parallel on the owning node.
            std::mt19937_64 rng(0xB34C01ull + (uint64_t) g * 0x9e3779b97f4a7c15ull);
            // For gateless ReLU2 sparse testing, bias up-row nibbles toward negative codes (8..15) if requested.
            auto fill_mxfp4 = [&](uint8_t* dst, size_t bytes, bool bias_neg) {
                for (size_t o = 0; o + 17 <= bytes; o += 17) {
                    dst[o] = (uint8_t) (0x74 + (rng() & 0x07u));
                    if (!bias_neg) {
                        uint64_t a = rng(), b = rng();
                        std::memcpy(dst + o + 1, &a, 8);
                        std::memcpy(dst + o + 9, &b, 8);
                    } else {
                        for (int k = 0; k < 16; ++k) {
                            // Map uniform byte to negative-biased nibble pair so ~15% of dot products are positive.
                            const uint64_t r = rng();
                            const uint8_t lo = ((r & 0xffu) < (uint8_t) (neg_bias * 255.f))
                                                   ? (uint8_t) (9u + ((r >> 8) % 7u))
                                                   : (uint8_t) (1u + ((r >> 8) % 7u));
                            const uint8_t hi = (((r >> 16) & 0xffu) < (uint8_t) (neg_bias * 255.f))
                                                   ? (uint8_t) (9u + ((r >> 24) % 7u))
                                                   : (uint8_t) (1u + ((r >> 24) % 7u));
                            dst[o + 1 + k] = (uint8_t) (lo | (hi << 4));
                        }
                    }
                }
            };
            for (int s = 0; s < n_slots; ++s) {
                uint8_t* base = out.ptr[g] + (size_t) s * stride;
                if (gateless) {
                    fill_mxfp4(base, gate_b, neg_bias > 0.f);
                    fill_mxfp4(base + gate_b, down_b, false);
                    if (sparse_down) cpu::mxfp4_permute_down_colmajor(base + gate_b, (int) g_d, (int) f.n_ff);
                } else {
                    fill_mxfp4(base, 2 * gate_b, false);
                    fill_mxfp4(base + 2 * gate_b, down_b, false);
                }
            }
        });
    }
    for (auto& t : th) t.join();
    return ok.load();
}

int run_numa_bench(const char* filter) {
    auto want = [&](const char* tag) {
        return !filter || std::strcmp(filter, "all") == 0 || std::strcmp(filter, tag) == 0;
    };
    const bool prev_numa = basalt::platform::numa_shard_enabled();
    basalt::platform::set_numa_shard_enabled(true);
    const auto topo = cpu::detect_cpu_topology(true);
    const int W = (int) topo.worker_cores.size();
    cpu::ExpertPool pool(W);
    const int G = pool.numa_groups();
    std::printf("numa_bench: workers=%d G=%d host_assist=%d exact=%s\n",
                pool.workers(), G, (int) pool.numa_host_assist_configured(),
                std::getenv("BASALT_MXFP4_EXACT") ? std::getenv("BASALT_MXFP4_EXACT") : "0");
    if (G < 2) {
        std::printf("numa_bench: skipped (G=%d < 2)\n", G);
        basalt::platform::set_numa_shard_enabled(prev_numa);
        return 0;
    }

    auto run_shape = [&](const char* name, int H, int FF, float swiglu_lim, float relu2_cap,
                         int n_slots, bool sparse_down, float neg_bias,
                         const std::vector<std::pair<int, int>>& cases, int base_reps) {
        cpu::NativeFmt f{};
        std::string err;
        if (!cpu::native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, H, FF, f, err, swiglu_lim)) {
            std::printf("FAIL bench fmt %s: %s\n", name, err.c_str());
            return;
        }
        if (relu2_cap > 0.f) cpu::native_fmt_gateless(f, relu2_cap);
        NumaArena arena;
        if (!alloc_bench_arena(pool, f, n_slots, sparse_down, neg_bias, arena)) {
            std::printf("FAIL bench alloc %s\n", name);
            return;
        }
        // Build Q8_0 activations (positive-mean when testing biased ReLU2 sparsity, zero-mean otherwise).
        std::vector<std::vector<uint8_t>> nacts(cpu::kJobMaxT, std::vector<uint8_t>(f.act_bytes));
        std::mt19937 rng(0x123456u);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) H);
        for (int t = 0; t < cpu::kJobMaxT; ++t) {
            for (int i = 0; i < H; ++i) x[(size_t) i] = neg_bias > 0.f ? (0.45f + 0.5f * nd(rng)) : nd(rng);
            cpu::native_quant_act(f, x.data(), nacts[(size_t) t].data());
        }
        std::printf("--- %s (H=%d FF=%d %.2f MB/exp, slots=%d=%.2f GB, sparse=%d) ---\n",
                    name, H, FF, (double) f.bytes / 1e6, n_slots, (double) n_slots * (double) f.bytes / 1e9,
                    (int) sparse_down);
        int cursor = 0;
        for (auto [n_exp, nt] : cases) {
            std::vector<float> out((size_t) n_exp * (size_t) nt * (size_t) H, 0.f);
            std::vector<cpu::ExpertJobMulti> jobs((size_t) n_exp);
            auto prep_jobs = [&](int start_slot) {
                for (int e = 0; e < n_exp; ++e) {
                    const int s = (start_slot + e) % n_slots;
                    auto& j = jobs[(size_t) e];
                    j = {};
                    j.blob = nullptr;
                    j.nt = nt;
                    j.numa_sparse_down = sparse_down;
                    for (int g = 0; g < G; ++g) j.numa_blobs[g] = arena.ptr[g] + (size_t) s * arena.stride;
                    for (int t = 0; t < nt; ++t) {
                        j.nact[t] = nacts[(size_t) t].data();
                        j.out[t] = out.data() + ((size_t) e * (size_t) nt + (size_t) t) * (size_t) H;
                    }
                }
            };
            const int warm = (base_reps >= 500) ? 100 : 6;
            const int reps = (base_reps >= 500) ? base_reps : (n_exp >= 16 ? std::max(12, base_reps / 2) : base_reps);
            for (int r = 0; r < warm; ++r) {
                prep_jobs(cursor);
                cursor = (cursor + n_exp) % n_slots;
                pool.run_split_multi_native(f, jobs.data(), n_exp, false);
            }
            std::vector<double> us;
            us.reserve((size_t) reps);
            for (int r = 0; r < reps; ++r) {
                prep_jobs(cursor);
                cursor = (cursor + n_exp) % n_slots;
                const double t0 = bench_now_us();
                pool.run_split_multi_native(f, jobs.data(), n_exp, false);
                us.push_back(bench_now_us() - t0);
            }
            std::sort(us.begin(), us.end());
            const double p10 = us[us.size() / 10];
            const double med = us[us.size() / 2];
            const double p90 = us[(us.size() * 9) / 10];
            const double gbps = (double) n_exp * (double) f.bytes / (med * 1e3);
            std::printf("  %-14s n=%2d T=%2d: med=%7.1f us (p10=%6.1f p90=%7.1f)  %6.1f GB/s\n",
                        name, n_exp, nt, med, p10, p90, gbps);
        }
    };

    if (want("barrier")) {
        run_shape("barrier_tiny", 256, 256, 10.f, 0.f, 4, false, 0.f, {{1, 1}, {1, 4}, {4, 1}}, 1000);
    }
    if (want("ds41")) {
        run_shape("DS41_gated", 5120, 2304, 10.f, 0.f, 128, false, 0.f,
                  {{1, 1}, {1, 4}, {1, 8},
                   {4, 1}, {4, 2}, {4, 4}, {4, 6}, {4, 8}, {4, 12}, {4, 16},
                   {16, 1}, {16, 2}, {16, 4}, {16, 6}, {16, 8}, {16, 12}, {16, 16}, {16, 32}},
                  32);
    }
    if (want("m5")) {
        // neg_bias=0.58 with positive-mean x gives ~15% non-zero ReLU2 density (realistic Mistral-5 sparsity).
        run_shape("M5_dense", 1536, 7168, 0.f, 16.f, 160, false, 0.58f,
                  {{1, 1}, {1, 4},
                   {4, 1}, {4, 2}, {4, 4}, {4, 6}, {4, 8}, {4, 12}, {4, 16},
                   {16, 1}, {16, 2}, {16, 4}, {16, 8}, {16, 16}},
                  32);
    }
    if (want("sparse")) {
        run_shape("M5_sparse", 1536, 7168, 0.f, 16.f, 160, true, 0.58f,
                  {{1, 1}, {1, 4},
                   {4, 1}, {4, 2}, {4, 4}, {4, 6}, {4, 8}, {4, 12}, {4, 16},
                   {16, 1}, {16, 2}, {16, 4}, {16, 8}, {16, 16}},
                  32);
    }
    basalt::platform::set_numa_shard_enabled(prev_numa);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        return run_numa_bench(argc > 2 ? argv[2] : "all");
    }
    int bad = 0;
    const bool prev_numa_outer = basalt::platform::numa_shard_enabled();
    basalt::platform::set_numa_shard_enabled(false);
    cpu::ExpertPool pool(8);
    basalt::platform::set_numa_shard_enabled(prev_numa_outer);
    {   // NUMA mode 10: <G worker guard, wide-nt (8/9/16/32), dirty refresh, duplicate slots, sparse W_down, host assist
        const bool prev_numa = basalt::platform::numa_shard_enabled();
        basalt::platform::set_numa_shard_enabled(true);
        const auto topo = cpu::detect_cpu_topology(true);
        const auto nodes = basalt::platform::discover_numa_nodes(8);
        int eligible_nodes = 0;
        for (const auto& nd : nodes) {
            for (int c : nd.cpus) {
                if (c != (topo.host_core >= 0 ? topo.host_core : 0)) { ++eligible_nodes; break; }
            }
        }
        if (topo.is_hybrid || eligible_nodes < 2) {
            std::printf("  numa mode 10 parity: skipped (hybrid=%d eligible_nodes=%d)\n", (int) topo.is_hybrid, eligible_nodes);
        } else {
            // (a) Fewer workers than NUMA groups must never activate mode 10 with an empty group (would deadlock).
            {
                const int few = std::max(1, eligible_nodes - 1);
                cpu::ExpertPool small_pool(few);
                if (small_pool.numa_groups() != 0) {
                    std::printf("FAIL: numa_groups()=%d with %d workers < %d nodes\n",
                                small_pool.numa_groups(), few, eligible_nodes);
                    ++bad;
                }
            }
            // Test both balanced workers (2*G) and host-assisted under-populated Node 0 (2*G - 1).
            auto fill_mxfp4_clean = [](uint8_t* p, const cpu::NativeFmt& f, uint64_t seed) {
                std::mt19937_64 rng(seed);
                for (size_t i = 0; i < f.bytes; ++i) p[i] = (uint8_t) (rng() & 0xffu);
                auto fix_exp = [&](size_t off, size_t len) {
                    for (size_t b = 0; b + 17 <= len; b += 17)
                        p[off + b] = (uint8_t) (0x74 + (p[off + b] & 0x07u));
                };
                if (f.relu2_cap > 0.f) {
                    fix_exp(f.up_off, (size_t) f.n_ff * f.up_row);
                } else {
                    fix_exp(0, (size_t) f.n_ff * f.gu_row);
                    fix_exp(f.up_off, (size_t) f.n_ff * f.up_row);
                }
                fix_exp(f.down_off, (size_t) f.n_embd * f.d_row);
            };
            auto build_shards = [](const std::vector<std::vector<uint8_t>>& blobs, const cpu::NativeFmt& f, int G,
                                   bool sparse, std::vector<std::vector<std::vector<uint8_t>>>& shards) {
                const bool gateless = f.relu2_cap > 0.f;
                const size_t g_ff = (size_t) f.n_ff / (size_t) G;
                const size_t g_d = (size_t) f.n_embd / (size_t) G;
                const size_t gate_b = g_ff * (gateless ? f.up_row : f.gu_row);
                const size_t down_b = g_d * f.d_row;
                const size_t raw = (gateless ? 1u : 2u) * gate_b + down_b;
                const size_t stride = (raw + 63u) & ~size_t(63u);
                shards.assign(blobs.size(), std::vector<std::vector<uint8_t>>((size_t) G, std::vector<uint8_t>(stride, 0)));
                for (size_t e = 0; e < blobs.size(); ++e) {
                    const uint8_t* src = blobs[e].data();
                    for (int g = 0; g < G; ++g) {
                        uint8_t* dst = shards[e][(size_t) g].data();
                        if (gateless) {
                            std::memcpy(dst, src + f.up_off + (size_t) g * gate_b, gate_b);
                            std::memcpy(dst + gate_b, src + f.down_off + (size_t) g * down_b, down_b);
                            if (sparse) cpu::mxfp4_permute_down_colmajor(dst + gate_b, (int) g_d, (int) f.n_ff);
                        } else {
                            std::memcpy(dst, src + (size_t) g * gate_b, gate_b);
                            std::memcpy(dst + gate_b, src + f.up_off + (size_t) g * gate_b, gate_b);
                            std::memcpy(dst + 2 * gate_b, src + f.down_off + (size_t) g * down_b, down_b);
                        }
                    }
                }
            };
            const int avail = (int) topo.worker_cores.size();
            const int cfg_workers[2] = {std::min(avail, eligible_nodes * 2), avail};
            for (int ci = 0; ci < 2; ++ci) {
                if (ci == 1 && cfg_workers[1] == cfg_workers[0]) continue;
                cpu::ExpertPool npool(cfg_workers[ci]);
                const int G = npool.numa_groups();
                if (G < 2) {
                    std::printf("FAIL: expected numa_groups() >= 2 for %d workers, got %d\n", cfg_workers[ci], G);
                    ++bad;
                    continue;
                }
                const int nH = 64 * G, nFF = 64 * G;
                cpu::NativeFmt nf{};
                std::string nerr;
                if (!cpu::native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, nH, nFF, nf, nerr)) {
                    std::printf("FAIL: numa native_fmt: %s\n", nerr.c_str());
                    ++bad;
                    continue;
                }
                const int nE = 4;
                std::vector<std::vector<uint8_t>> nblobs((size_t) nE, std::vector<uint8_t>(nf.bytes));
                for (int e = 0; e < nE; ++e) fill_mxfp4_clean(nblobs[(size_t) e].data(), nf, 12000u + (uint64_t) e);
                std::vector<std::vector<std::vector<uint8_t>>> nshards;
                build_shards(nblobs, nf, G, false, nshards);
                std::vector<std::vector<uint8_t>> nacts((size_t) cpu::kJobMaxT, std::vector<uint8_t>(nf.act_bytes));
                std::vector<float> nx((size_t) nH);
                for (int t = 0; t < cpu::kJobMaxT; ++t) {
                    for (int i = 0; i < nH; ++i) nx[(size_t) i] = std::sin((float) (t * 17 + i) * 0.019f) * 0.75f;
                    cpu::native_quant_act(nf, nx.data(), nacts[(size_t) t].data());
                }
                // Narrow mode-8 exact reference (ggml two-accumulator dot) AND narrow mode-10 reference (bitwise target for wide mode 10).
                std::vector<float> ref_m8((size_t) nE * (size_t) cpu::kJobMaxT * (size_t) nH, 0.f);
                std::vector<float> ref_m10((size_t) nE * (size_t) cpu::kJobMaxT * (size_t) nH, 0.f);
                {
                    std::vector<cpu::ExpertJobMulti> jm8, jm10;
                    for (int e = 0; e < nE; ++e) {
                        for (int t0 = 0; t0 < cpu::kJobMaxT; t0 += cpu::MAXT) {
                            cpu::ExpertJobMulti j{};
                            j.blob = nblobs[(size_t) e].data();
                            j.nt = cpu::MAXT;
                            for (int t = 0; t < cpu::MAXT; ++t) {
                                j.nact[t] = nacts[(size_t) (t0 + t)].data();
                                j.out[t] = ref_m8.data() + ((size_t) e * (size_t) cpu::kJobMaxT + (size_t) (t0 + t)) * (size_t) nH;
                            }
                            jm8.push_back(j);
                            cpu::ExpertJobMulti j10 = j;
                            for (int g = 0; g < G; ++g) j10.numa_blobs[g] = nshards[(size_t) e][(size_t) g].data();
                            for (int t = 0; t < cpu::MAXT; ++t)
                                j10.out[t] = ref_m10.data() + ((size_t) e * (size_t) cpu::kJobMaxT + (size_t) (t0 + t)) * (size_t) nH;
                            jm10.push_back(j10);
                        }
                    }
                    pool.run_split_multi_native(nf, jm8.data(), (int) jm8.size(), false);
                    const uint64_t rb0 = npool.numa_batches();
                    npool.run_split_multi_native(nf, jm10.data(), (int) jm10.size(), false);
                    if (npool.numa_batches() <= rb0) {
                        std::printf("FAIL: narrow mode-10 reference did not enter mode 10\n");
                        ++bad;
                    }
                }
                // (b) Mixed 8/9/16/32-token jobs in one mode-10 batch (both run and start/finish), plus dirty refresh & dup slot.
                const int mix_nt[4] = {8, 9, 16, 32};
                for (int use_split : {0, 1}) {
                    std::vector<float> got((size_t) nE * (size_t) cpu::kJobMaxT * (size_t) nH, -123.f);
                    std::vector<uint8_t> dirty((size_t) nE, 0);
                    // Poison expert 2's shards and mark dirty to test parallel dirty refresh in wide mode 10.
                    for (int g = 0; g < G; ++g) std::memset(nshards[2][(size_t) g].data(), 0xA5, nshards[2][(size_t) g].size());
                    dirty[2] = 1;
                    std::vector<cpu::ExpertJobMulti> jobs;
                    for (int e = 0; e < nE; ++e) {
                        cpu::ExpertJobMulti j{};
                        j.blob = nblobs[(size_t) e].data();
                        j.nt = mix_nt[e];
                        for (int g = 0; g < G; ++g) j.numa_blobs[g] = nshards[(size_t) e][(size_t) g].data();
                        if (dirty[(size_t) e]) j.numa_dirty = &dirty[(size_t) e];
                        for (int t = 0; t < j.nt; ++t) {
                            j.nact[t] = nacts[(size_t) t].data();
                            j.out[t] = got.data() + ((size_t) e * (size_t) cpu::kJobMaxT + (size_t) t) * (size_t) nH;
                        }
                        jobs.push_back(j);
                    }
                    // Duplicate slot for expert 2 (tokens 16..23) in the same batch after its dirty job!
                    {
                        cpu::ExpertJobMulti jd{};
                        jd.blob = nblobs[2].data();
                        jd.nt = 8;
                        for (int g = 0; g < G; ++g) jd.numa_blobs[g] = nshards[2][(size_t) g].data();
                        for (int t = 0; t < 8; ++t) {
                            jd.nact[t] = nacts[(size_t) (16 + t)].data();
                            jd.out[t] = got.data() + ((size_t) 2 * (size_t) cpu::kJobMaxT + (size_t) (16 + t)) * (size_t) nH;
                        }
                        jobs.push_back(jd);
                    }
                    const uint64_t b0 = npool.numa_batches();
                    if (use_split) {
                        if (npool.start_split_multi_native(nf, jobs.data(), (int) jobs.size()))
                            npool.finish_split_multi_native();
                    } else {
                        npool.run_split_multi_native(nf, jobs.data(), (int) jobs.size(), false);
                    }
                    if (npool.numa_batches() <= b0) {
                        std::printf("FAIL: numa mode 10 did not enter (workers=%d split=%d)\n", cfg_workers[ci], use_split);
                        ++bad;
                    }
                    if (dirty[2] != 0) {
                        std::printf("FAIL: numa dirty flag not cleared (workers=%d split=%d)\n", cfg_workers[ci], use_split);
                        ++bad;
                    }
                    for (int e = 0; e < nE; ++e) {
                        const int check_t = (e == 2) ? 24 : mix_nt[e];
                        const size_t nvals = (size_t) check_t * (size_t) nH;
                        const float* rp10 = ref_m10.data() + (size_t) e * (size_t) cpu::kJobMaxT * (size_t) nH;
                        const float* rp8 = ref_m8.data() + (size_t) e * (size_t) cpu::kJobMaxT * (size_t) nH;
                        const float* gp = got.data() + (size_t) e * (size_t) cpu::kJobMaxT * (size_t) nH;
                        if (std::memcmp(rp10, gp, nvals * sizeof(float)) != 0) {
                            std::printf("FAIL: numa mode 10 wide vs narrow-mode10 bit mismatch e=%d nt=%d workers=%d split=%d\n",
                                        e, check_t, cfg_workers[ci], use_split);
                            ++bad;
                        }
                        double se = 0.0, sr = 0.0;
                        bool all_fin = true;
                        for (size_t k = 0; k < nvals; ++k) {
                            if (!std::isfinite(gp[k])) all_fin = false;
                            const double d = (double) gp[k] - (double) rp8[k];
                            se += d * d;
                            sr += (double) rp8[k] * (double) rp8[k];
                        }
                        const double rms_rel = std::sqrt(se / std::max(sr, 1e-30));
                        // Mode 10 uses factored-bias _fast dots before Q8_0 intermediate quant; a single 1-ULP
                        // boundary flip in ff can shift one Q8_0 step, so rms_rel bounds agreement vs exact mode 8.
                        if (!all_fin || rms_rel > 1e-3) {
                            std::printf("FAIL: numa mode 10 vs mode 8 numeric mismatch e=%d nt=%d workers=%d split=%d rms_rel=%.2e fin=%d\n",
                                        e, check_t, cfg_workers[ci], use_split, rms_rel, (int) all_fin);
                            ++bad;
                        }
                    }
                }
                // (c) Gateless ReLU^2 sparse column-major W_down: narrow + wide split + dirty refresh + mixed dense/sparse guard.
                if (cpu::cpu_avx2_ok() && cpu::mxfp4_sparse_down_fits(nH / G, nFF)) {
                    cpu::NativeFmt sf{};
                    if (!cpu::native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, nH, nFF, sf, nerr)) {
                        std::printf("FAIL: sparse native_fmt: %s\n", nerr.c_str());
                        ++bad;
                    } else {
                        cpu::native_fmt_gateless(sf, 32.f);
                        std::vector<std::vector<uint8_t>> sblobs(2, std::vector<uint8_t>(sf.bytes));
                        for (int e = 0; e < 2; ++e) fill_mxfp4_clean(sblobs[(size_t) e].data(), sf, 15000u + (uint64_t) e);
                        std::vector<std::vector<std::vector<uint8_t>>> sshards;
                        build_shards(sblobs, sf, G, true, sshards);
                        // Compute exact single-thread sparse reference for tokens 0..15.
                        std::vector<float> sref(2 * 16 * (size_t) nH, 0.f);
                        for (int e = 0; e < 2; ++e) {
                            const size_t g_ff = (size_t) nFF / (size_t) G;
                            const size_t g_d = (size_t) nH / (size_t) G;
                            const size_t down_off_s = g_ff * sf.up_row;
                            for (int t = 0; t < 16; ++t) {
                                std::vector<float> ff((size_t) nFF, 0.f);
                                const void* a1[1] = {nacts[(size_t) t].data()};
                                float* fp1[1] = {ff.data()};
                                cpu::native_gu_rows(sf, sblobs[(size_t) e].data(), a1, 1, fp1, 0, nFF);
                                const float* ffp[1] = {ff.data()};
                                for (int g = 0; g < G; ++g) {
                                    float* op1[1] = {sref.data() + ((size_t) e * 16 + (size_t) t) * (size_t) nH + (size_t) g * g_d};
                                    cpu::mxfp4_256_sparse_down_rows(sshards[(size_t) e][(size_t) g].data() + down_off_s,
                                                                    (int) g_d, nFF, ffp, 1, op1, 0, (int) g_d);
                                }
                            }
                        }
                        // Verify numa_job_max_t enables native wide sparse_down on gateless MXFP4 and rejects gated.
                        {
                            const char* we = std::getenv("BASALT_MXFP4_WIDE_T");
                            const int want_max = (!we || we[0] != '0') ? cpu::kJobMaxT : cpu::MAXT;
                            const int got_s = npool.numa_job_max_t(sf, true);
                            const int got_g = npool.numa_job_max_t(nf, true);
                            if (got_s != want_max || got_g != cpu::MAXT) {
                                std::printf("FAIL: numa_job_max_t sparse_down workers=%d sf=%d(want %d) nf=%d(want %d)\n",
                                            cfg_workers[ci], got_s, want_max, got_g, cpu::MAXT);
                                ++bad;
                            }
                        }
                        // Poison expert 1's sparse shard, mark dirty, and submit a WIDE nt=16 sparse batch:
                        // runs natively in mode 10, refreshes in column-major layout, and matches sref bitwise.
                        for (int g = 0; g < G; ++g) std::memset(sshards[1][(size_t) g].data(), 0x5A, sshards[1][(size_t) g].size());
                        uint8_t sdirty = 1;
                        std::vector<float> sgot(2 * 16 * (size_t) nH, -99.f);
                        cpu::ExpertJobMulti sjobs[2] = {};
                        for (int e = 0; e < 2; ++e) {
                            sjobs[e].blob = sblobs[(size_t) e].data();
                            sjobs[e].nt = (e == 0) ? 9 : 16;
                            sjobs[e].numa_sparse_down = true;
                            for (int g = 0; g < G; ++g) sjobs[e].numa_blobs[g] = sshards[(size_t) e][(size_t) g].data();
                            if (e == 1) sjobs[e].numa_dirty = &sdirty;
                            for (int t = 0; t < sjobs[e].nt; ++t) {
                                sjobs[e].nact[t] = nacts[(size_t) t].data();
                                sjobs[e].out[t] = sgot.data() + ((size_t) e * 16 + (size_t) t) * (size_t) nH;
                            }
                        }
                        const uint64_t sb0 = npool.numa_batches();
                        if (npool.start_split_multi_native(sf, sjobs, 2)) npool.finish_split_multi_native();
                        if (npool.numa_batches() <= sb0 || sdirty != 0) {
                            std::printf("FAIL: sparse wide split did not enter mode 10 or clear dirty (batches=%llu dirty=%u)\n",
                                        (unsigned long long) (npool.numa_batches() - sb0), (unsigned) sdirty);
                            ++bad;
                        }
                        auto check_close = [&](const float* refp, const float* gotp, size_t nvals, const char* tag) {
                            double se = 0.0, sr = 0.0;
                            bool all_fin = true;
                            for (size_t k = 0; k < nvals; ++k) {
                                if (!std::isfinite(gotp[k])) all_fin = false;
                                const double d = (double) gotp[k] - (double) refp[k];
                                se += d * d;
                                sr += (double) refp[k] * (double) refp[k];
                            }
                            const double rms_rel = std::sqrt(se / std::max(sr, 1e-30));
                            if (!all_fin || rms_rel > 1e-3) {
                                std::printf("FAIL: %s mismatch workers=%d rms_rel=%.2e fin=%d\n",
                                            tag, cfg_workers[ci], rms_rel, (int) all_fin);
                                ++bad;
                            }
                        };
                        for (int e = 0; e < 2; ++e) {
                            const int nt_e = sjobs[e].nt;
                            check_close(sref.data() + (size_t) e * 16 * (size_t) nH,
                                        sgot.data() + (size_t) e * 16 * (size_t) nH,
                                        (size_t) nt_e * (size_t) nH, "sparse wide mode 10");
                        }
                        // Follow-up clean narrow sparse call on expert 1 proves dirty refresh preserved column-major bytes
                        // and matches the first 4 tokens of the wide sparse call bitwise.
                        std::vector<float> sgot2(4 * (size_t) nH, -88.f);
                        cpu::ExpertJobMulti sj2{};
                        sj2.blob = sblobs[1].data();
                        sj2.nt = 4;
                        sj2.numa_sparse_down = true;
                        for (int g = 0; g < G; ++g) sj2.numa_blobs[g] = sshards[1][(size_t) g].data();
                        for (int t = 0; t < 4; ++t) {
                            sj2.nact[t] = nacts[(size_t) t].data();
                            sj2.out[t] = sgot2.data() + (size_t) t * (size_t) nH;
                        }
                        const uint64_t sb1 = npool.numa_batches();
                        npool.run_split_multi_native(sf, &sj2, 1, false);
                        if (npool.numa_batches() <= sb1 ||
                            std::memcmp(sgot.data() + 16 * (size_t) nH, sgot2.data(), 4 * (size_t) nH * sizeof(float)) != 0) {
                            std::printf("FAIL: sparse post-dirty clean call bit mismatch workers=%d\n", cfg_workers[ci]);
                            ++bad;
                        }
                        check_close(sref.data() + 16 * (size_t) nH, sgot2.data(), 4 * (size_t) nH, "sparse post-dirty clean");
                        // Mixed dense + sparse batch must be rejected by mode 10 and fall back safely to dense j.blob.
                        std::vector<std::vector<std::vector<uint8_t>>> dshards;
                        build_shards(sblobs, sf, G, false, dshards);
                        std::vector<float> mgot(2 * (size_t) nH, -77.f), mref(2 * (size_t) nH, 0.f);
                        cpu::ExpertJobMulti mjobs[2] = {};
                        for (int e = 0; e < 2; ++e) {
                            mjobs[e].blob = sblobs[(size_t) e].data();
                            mjobs[e].nt = 1;
                            mjobs[e].numa_sparse_down = (e == 1);
                            for (int g = 0; g < G; ++g)
                                mjobs[e].numa_blobs[g] = (e == 1 ? sshards : dshards)[(size_t) e][(size_t) g].data();
                            mjobs[e].nact[0] = nacts[0].data();
                            mjobs[e].out[0] = mgot.data() + (size_t) e * (size_t) nH;
                        }
                        const uint64_t mb0 = npool.numa_batches();
                        npool.run_split_multi_native(sf, mjobs, 2, false);
                        cpu::ExpertJobMulti mrefj[2] = {};
                        for (int e = 0; e < 2; ++e) {
                            mrefj[e].blob = sblobs[(size_t) e].data();
                            mrefj[e].nt = 1;
                            mrefj[e].nact[0] = nacts[0].data();
                            mrefj[e].out[0] = mref.data() + (size_t) e * (size_t) nH;
                        }
                        pool.run_split_multi_native(sf, mrefj, 2, false);
                        if (npool.numa_batches() != mb0 ||
                            std::memcmp(mref.data(), mgot.data(), mref.size() * sizeof(float)) != 0) {
                            std::printf("FAIL: mixed sparse/dense batch did not safely fall back to dense\n");
                            ++bad;
                        }
                    }
                }
                std::printf("  numa mode 10 parity (G=%d workers=%d host_assist=%d): OK\n",
                            G, cfg_workers[ci], (int) npool.numa_host_assist_configured());
            }
        }
        basalt::platform::set_numa_shard_enabled(prev_numa);
    }
    if (bad) {
        std::printf("pool_numa_wide_test: FAILED (%d)\n", bad);
        return 1;
    }
    std::printf("pool_numa_wide_test: ok\n");
    return 0;
}
