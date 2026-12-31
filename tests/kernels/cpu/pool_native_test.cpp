// tests/kernels/cpu/pool_native_test.cpp - the pool's multi-token native path against a serial reference.
//
//     build/pool_native_test [--bench]
//
// `run_split_multi_native` cuts a layer's experts into row ranges and hands them to the workers; whatever the
// cut, every output row must be bitwise what one thread computes alone (the gate/up rows, the intermediate's
// quantization, the down rows).  The check runs the formats of the i-quant and NVFP4 packs on random blobs, 1 to 130
// experts (more than the pool's buffers too), 1 to 8 tokens per expert, at several active worker counts, with a
// pause longer than the workers' spin in the middle, and fails on the first differing word or untouched output.
// `--bench` prints the time and rate of one layer of 15 experts.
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

constexpr int H = cpu::H, FF = cpu::FF, MAXT = cpu::MAXT;
constexpr int kBlobs = 48;   // distinct blobs per format; experts index into them

// NVFP4: rows quantized from random values with a spread of block scales, and the blob's FP32 scale tail.
void fill_nvfp4_blob(uint8_t* p, const cpu::NativeFmt& f, uint64_t seed) {
    std::mt19937 rng((uint32_t) seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ex(-6.f, 2.f), ts(0.004f, 0.03f);
    const auto* tr = ggml_get_type_traits(GGML_TYPE_NVFP4);
    std::vector<float> row((size_t) std::max(f.n_embd, f.n_ff));
    auto fill = [&](uint8_t* dst, int rows, int cols, size_t row_bytes) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; c += 16) {
                const float m = std::exp2(ex(rng));
                for (int j = 0; j < 16; ++j) row[(size_t) (c + j)] = nd(rng) * m;
            }
            tr->from_float_ref(row.data(), dst + (size_t) r * row_bytes, cols);
        }
    };
    fill(p, 2 * FF, (int) f.n_embd, f.gu_row);
    fill(p + f.down_off, H, (int) f.n_ff, f.d_row);
    const float tail[4] = {ts(rng), ts(rng), ts(rng), 0.f};
    std::memcpy(p + f.bytes - cpu::kNvfp4Tail, tail, sizeof tail);
}

// Random bytes with a valid small fp16 scale at the start of every block of the gate/up and down parts.
void fill_blob(uint8_t* p, const cpu::NativeFmt& f, uint64_t seed) {
    if (f.gu_type == GGML_TYPE_NVFP4) { fill_nvfp4_blob(p, f, seed); return; }
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i + 8 <= f.bytes; i += 8) {
        const uint64_t v = rng();
        std::memcpy(p + i, &v, 8);
    }
    auto scales = [&](size_t off, size_t len, int type) {
        const size_t bs = ggml_type_size((ggml_type) type);
        for (size_t b = 0; b + bs <= len; b += bs) {
            const uint16_t d = (uint16_t) (0x2800 + (p[off + b] & 0xff));
            if (type == GGML_TYPE_IQ1_M) {
                uint16_t sc[4];
                std::memcpy(sc, p + off + b + bs - 8, 8);
                for (int k = 0; k < 4; ++k) sc[k] = (uint16_t) ((sc[k] & 0x0fffu) | (((d >> (4 * k)) & 0xfu) << 12));
                std::memcpy(p + off + b + bs - 8, sc, 8);
            } else {
                std::memcpy(p + off + b, &d, 2);
            }
        }
    };
    scales(0, 2 * f.up_off, f.gu_type);
    scales(f.down_off, f.bytes - f.down_off, f.d_type);
}

struct Format {
    int gu, d;
    cpu::NativeFmt f;
    std::vector<std::vector<uint8_t>> blobs;
    std::vector<std::vector<uint8_t>> nact;   // one gate/up activation per token slot
    std::vector<cpu::ActQ> actq;              // the same inputs for a Q2_0 gate/up
};

// One expert for `nt` tokens on a single thread: the definition of the right answer.
void serial_expert(const Format& fm, const uint8_t* blob, int nt, float* const* out) {
    const cpu::NativeFmt& f = fm.f;
    alignas(64) float ff[MAXT][FF];
    float* ffp[MAXT];
    const void* act[MAXT];
    for (int t = 0; t < nt; ++t) { ffp[t] = ff[t]; act[t] = fm.nact[(size_t) t].data(); }
    if (cpu::q2_native_kernels(f.gu_type)) {
        alignas(64) float gate[MAXT][FF], up[MAXT][FF];
        float *gp[MAXT], *upp[MAXT];
        const cpu::ActQ* ap[MAXT];
        for (int t = 0; t < nt; ++t) { gp[t] = gate[t]; upp[t] = up[t]; ap[t] = &fm.actq[(size_t) t]; }
        const int nbk = (int) (f.n_embd / 64);
        cpu::q2_rows_any(blob, f.gu_row, nbk, ap, nt, gp, 0, FF);
        cpu::q2_rows_any(blob + f.up_off, f.gu_row, nbk, ap, nt, upp, 0, FF);
        for (int t = 0; t < nt; ++t)
            for (int r = 0; r < FF; ++r) ff[t][r] = (gate[t][r] / (1.f + std::exp(-gate[t][r]))) * up[t][r];
    } else {
        cpu::native_gu_rows(f, blob, act, nt, ffp, 0, FF);
    }
    if (cpu::q2_native_kernels(f.d_type)) {
        cpu::ActQ a2[MAXT];
        const cpu::ActQ* ap[MAXT];
        for (int t = 0; t < nt; ++t) { cpu::act_quant_any(ff[t], FF, a2[t]); ap[t] = &a2[t]; }
        cpu::q2_rows_any(blob + f.down_off, f.d_row, (int) (f.n_ff / 64), ap, nt, out, 0, H);
    } else {
        alignas(64) uint8_t hq[MAXT][cpu::kNativeHBytes];
        const void* hp[MAXT];
        for (int t = 0; t < nt; ++t) { cpu::native_quant_h(f, ff[t], hq[t]); hp[t] = hq[t]; }
        cpu::native_down_rows(f, blob, hp, nt, out, 0, H);
    }
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    if (!cpu::cpu_avx2_ok()) {
        std::printf("pool_native_test SKIPPED: this CPU lacks AVX2\n");
        return 0;
    }
    std::vector<Format> formats;
    for (auto g : {std::pair<int, int>{22, 20}, {18, 20}, {21, 20}, {23, 20}, {22, 42}, {21, 42}, {42, 20}, {42, 42}, {40, 40}}) {
        Format fm;
        fm.gu = g.first;
        fm.d = g.second;
        std::string err;
        if (!cpu::native_fmt(fm.gu, fm.d, H, FF, fm.f, err)) {
            std::printf("native_fmt(%d, %d): %s\n", fm.gu, fm.d, err.c_str());
            return 1;
        }
        fm.blobs.resize(kBlobs);
        for (int b = 0; b < kBlobs; ++b) {
            fm.blobs[(size_t) b].resize(fm.f.bytes);
            fill_blob(fm.blobs[(size_t) b].data(), fm.f, (uint64_t) fm.gu * 1000 + (uint64_t) fm.d * 100 + (uint64_t) b);
        }
        std::mt19937 rng((uint32_t) (fm.gu * 31 + fm.d));
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x(H);
        fm.nact.assign(MAXT, std::vector<uint8_t>(cpu::kNativeActBytes));
        fm.actq.resize(MAXT);
        for (int t = 0; t < MAXT; ++t) {
            for (auto& v : x) v = nd(rng);
            cpu::native_quant_act(fm.f, x.data(), fm.nact[(size_t) t].data());
            cpu::act_quant_any(x.data(), H, fm.actq[(size_t) t]);
        }
        formats.push_back(std::move(fm));
    }

    const int hw = (int) std::thread::hardware_concurrency();
    const int W = std::max(3, std::min(15, hw - 1));
    cpu::ExpertPool pool(W);
    const float kSentinel = -1.2345e30f;
    const int ns[] = {1, 2, 3, 7, 15, 16, 33, 64, 96, 97, 130};
    int checked = 0, bad = 0;
    std::mt19937 rng(5);
    for (const Format& fm : formats) {
        for (int n : ns) {
            std::vector<int> nts((size_t) n), idx((size_t) n);
            for (int e = 0; e < n; ++e) { nts[(size_t) e] = 1 + (int) (rng() % MAXT); idx[(size_t) e] = (int) (rng() % kBlobs); }
            std::vector<std::vector<float>> want((size_t) n * MAXT, std::vector<float>(H)), got((size_t) n * MAXT, std::vector<float>(H));
            for (int e = 0; e < n; ++e) {
                float* o[MAXT];
                for (int t = 0; t < nts[(size_t) e]; ++t) o[t] = want[(size_t) e * MAXT + (size_t) t].data();
                serial_expert(fm, fm.blobs[(size_t) idx[(size_t) e]].data(), nts[(size_t) e], o);
            }
            std::vector<cpu::ExpertJobMulti> jobs((size_t) n);
            for (int e = 0; e < n; ++e) {
                cpu::ExpertJobMulti& j = jobs[(size_t) e];
                j.blob = fm.blobs[(size_t) idx[(size_t) e]].data();
                j.nt = nts[(size_t) e];
                for (int t = 0; t < j.nt; ++t) {
                    j.nact[t] = fm.nact[(size_t) t].data();
                    j.act[t] = &fm.actq[(size_t) t];
                    j.out[t] = got[(size_t) e * MAXT + (size_t) t].data();
                }
            }
            for (int k : {W, 1, 2, std::max(1, W / 2), W, W}) {
                pool.set_active_workers(k);
                for (auto& v : got) std::fill(v.begin(), v.end(), kSentinel);
                pool.run_split_multi_native(fm.f, jobs.data(), n);
                ++checked;
                bool ok = true;
                for (int e = 0; e < n && ok; ++e)
                    for (int t = 0; t < nts[(size_t) e]; ++t)
                        if (std::memcmp(want[(size_t) e * MAXT + (size_t) t].data(), got[(size_t) e * MAXT + (size_t) t].data(), H * sizeof(float)) != 0) {
                            std::printf("MISMATCH gu %d down %d: %d experts, active workers %d, expert %d token %d\n", fm.gu, fm.d, n, k, e, t);
                            ok = false;
                            break;
                        }
                if (!ok) ++bad;
            }
            pool.set_active_workers(W);
        }
        // workers that went to sleep between batches wake into the next one
        {
            std::this_thread::sleep_for(cpu::ExpertPool::kSpinBeforeSleep + std::chrono::milliseconds(15));
            const int n = 3;
            std::vector<cpu::ExpertJobMulti> jobs((size_t) n);
            std::vector<std::vector<float>> want((size_t) n * MAXT, std::vector<float>(H)), got((size_t) n * MAXT, std::vector<float>(H));
            for (int e = 0; e < n; ++e) {
                cpu::ExpertJobMulti& j = jobs[(size_t) e];
                j.blob = fm.blobs[(size_t) e].data();
                j.nt = 2;
                float* o[MAXT];
                for (int t = 0; t < 2; ++t) {
                    j.nact[t] = fm.nact[(size_t) t].data();
                    j.act[t] = &fm.actq[(size_t) t];
                    j.out[t] = got[(size_t) e * MAXT + (size_t) t].data();
                    o[t] = want[(size_t) e * MAXT + (size_t) t].data();
                }
                serial_expert(fm, j.blob, 2, o);
            }
            pool.run_split_multi_native(fm.f, jobs.data(), n);
            ++checked;
            for (int e = 0; e < n; ++e)
                for (int t = 0; t < 2; ++t)
                    if (std::memcmp(want[(size_t) e * MAXT + (size_t) t].data(), got[(size_t) e * MAXT + (size_t) t].data(), H * sizeof(float)) != 0) {
                        std::printf("MISMATCH after sleep, gu %d down %d expert %d token %d\n", fm.gu, fm.d, e, t);
                        ++bad;
                        e = n;
                        break;
                    }
        }
    }
    std::printf("pool_native_test: %d runs over %zu formats, %d mismatches\n", checked, formats.size(), bad);

    // Bounds checks in native_fmt and expert_layout_load_text, Q2_0 null-act fallback, and Q2_0 swiglu_limit parity.
    {
        cpu::NativeFmt bad_f;
        std::string ferr;
        if (cpu::native_fmt(GGML_TYPE_IQ2_XS, GGML_TYPE_IQ4_NL, H, cpu::kNativeMaxFF + 256, bad_f, ferr)) {
            std::printf("FAIL: native_fmt accepted n_ff > kNativeMaxFF\n");
            ++bad;
        }
        if (cpu::native_fmt(GGML_TYPE_Q2_0, GGML_TYPE_Q2_0, cpu::kActMaxWidth + 256, FF, bad_f, ferr)) {
            std::printf("FAIL: native_fmt accepted Q2_0 n_embd > kActMaxWidth\n");
            ++bad;
        }
        if (cpu::native_fmt(GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, 0, FF, bad_f, ferr) ||
            cpu::native_fmt(GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, H, 0, bad_f, ferr)) {
            std::printf("FAIL: native_fmt accepted zero geometry\n");
            ++bad;
        }
        if (cpu::expert_layout_load_text("# experts v6 (n_expert 0)\n0 20 20 0 100\n", 1, 4, ferr, H, FF) ||
            cpu::expert_layout_load_text("# experts v6\n0 20 20 0 100\n0 20 20 0 100\n", 1, 4, ferr, H, FF) ||
            cpu::expert_layout_load_text("# experts v6\n", 0, 4, ferr, H, FF)) {
            std::printf("FAIL: expert_layout_load_text accepted invalid layout\n");
            ++bad;
        }

        // Q2_0 job with j.act == nullptr must fall back to j.nact cleanly without dereferencing null.
        for (const Format& fm : formats) {
            if (fm.gu != GGML_TYPE_Q2_0 || fm.d != GGML_TYPE_Q2_0) continue;
            cpu::ExpertJobMulti j;
            j.blob = fm.blobs[0].data();
            j.nt = 2;
            std::vector<float> got0(H, kSentinel), got1(H, kSentinel);
            j.nact[0] = fm.nact[0].data();
            j.nact[1] = fm.nact[1].data();
            j.out[0] = got0.data();
            j.out[1] = got1.data();
            pool.run_split_multi_native(fm.f, &j, 1);
            if (got0[0] == kSentinel || got1[0] == kSentinel || !std::isfinite(got0[0]) || !std::isfinite(got1[0])) {
                std::printf("FAIL: Q2_0 null-act fallback produced invalid output\n");
                ++bad;
            }
            // Q2_0 with swiglu_limit > 0 must clamp gate/up via SwiGlu, matching the scalar swiglu() reference.
            cpu::NativeFmt lim_f = fm.f;
            lim_f.swiglu_limit = 0.05f;
            cpu::ExpertJobMulti lj;
            lj.blob = fm.blobs[0].data();
            lj.nt = 2;
            std::vector<float> lout0(H), lout1(H), ref0(H), ref1(H);
            lj.act[0] = &fm.actq[0];
            lj.act[1] = &fm.actq[1];
            lj.nact[0] = fm.nact[0].data();
            lj.nact[1] = fm.nact[1].data();
            lj.out[0] = lout0.data();
            lj.out[1] = lout1.data();
            pool.run_split_multi_native(lim_f, &lj, 1);
            // Serial reference with swiglu_limit
            alignas(64) float g[MAXT][FF], u[MAXT][FF], ff[MAXT][FF];
            float *gp[2] = {g[0], g[1]}, *up[2] = {u[0], u[1]};
            const cpu::ActQ* ap[2] = {&fm.actq[0], &fm.actq[1]};
            cpu::q2_rows_any(lj.blob, lim_f.gu_row, (int) (lim_f.n_embd / 64), ap, 2, gp, 0, FF);
            cpu::q2_rows_any(lj.blob + lim_f.up_off, lim_f.gu_row, (int) (lim_f.n_embd / 64), ap, 2, up, 0, FF);
            const cpu::SwiGlu glu{lim_f.swiglu_limit, 0.f, 0.f};
            for (int t = 0; t < 2; ++t)
                for (int r = 0; r < FF; ++r) ff[t][r] = cpu::swiglu(glu, g[t][r], u[t][r]);
            cpu::ActQ a2[2];
            const cpu::ActQ* a2p[2] = {&a2[0], &a2[1]};
            for (int t = 0; t < 2; ++t) cpu::act_quant_any(ff[t], FF, a2[t]);
            float* rp[2] = {ref0.data(), ref1.data()};
            cpu::q2_rows_any(lj.blob + lim_f.down_off, lim_f.d_row, (int) (lim_f.n_ff / 64), a2p, 2, rp, 0, H);
            if (std::memcmp(lout0.data(), ref0.data(), H * sizeof(float)) != 0 ||
                std::memcmp(lout1.data(), ref1.data(), H * sizeof(float)) != 0) {
                std::printf("FAIL: Q2_0 pool did not apply swiglu_limit\n");
                ++bad;
            }
            // Q2_0 with gelu = true must apply the GELU gate via SwiGlu, matching the scalar swiglu() reference.
            cpu::NativeFmt gelu_f = fm.f;
            gelu_f.gelu = true;
            cpu::ExpertJobMulti gj;
            gj.blob = fm.blobs[0].data();
            gj.nt = 2;
            std::vector<float> gout0(H), gout1(H), gref0(H), gref1(H), sref0(H), sref1(H);
            gj.act[0] = &fm.actq[0];
            gj.act[1] = &fm.actq[1];
            gj.nact[0] = fm.nact[0].data();
            gj.nact[1] = fm.nact[1].data();
            gj.out[0] = gout0.data();
            gj.out[1] = gout1.data();
            pool.run_split_multi_native(gelu_f, &gj, 1);
            const cpu::SwiGlu gglu{0.f, 0.f, 0.f, true};
            for (int t = 0; t < 2; ++t)
                for (int r = 0; r < FF; ++r) ff[t][r] = cpu::swiglu(gglu, g[t][r], u[t][r]);
            for (int t = 0; t < 2; ++t) cpu::act_quant_any(ff[t], FF, a2[t]);
            float* grp[2] = {gref0.data(), gref1.data()};
            cpu::q2_rows_any(gj.blob + gelu_f.down_off, gelu_f.d_row, (int) (gelu_f.n_ff / 64), a2p, 2, grp, 0, H);
            float* srp[2] = {sref0.data(), sref1.data()};
            serial_expert(fm, gj.blob, 2, srp);
            if (std::memcmp(gref0.data(), sref0.data(), H * sizeof(float)) == 0) {
                std::printf("FAIL: Q2_0 GELU reference did not differ from SiLU\n");
                ++bad;
            }
            if (std::memcmp(gout0.data(), gref0.data(), H * sizeof(float)) != 0 ||
                std::memcmp(gout1.data(), gref1.data(), H * sizeof(float)) != 0) {
                std::printf("FAIL: Q2_0 pool did not apply GELU gate\n");
                ++bad;
            }
            break;
        }
        // EXL3 and STQ_PAIR1 through native_gu_rows and ExpertPool with swiglu_limit, softcap, and gelu.
        {
            constexpr int kExH = 256, kExFF = 256;
            std::mt19937 exrng(0x51a7u);
            std::normal_distribution<float> exnd(0.f, 1.f);
            std::uniform_real_distribution<float> vecd(0.5f, 1.5f);
            std::vector<float> ex0(kExH), ex1(kExH);
            for (int i = 0; i < kExH; ++i) { ex0[(size_t) i] = exnd(exrng); ex1[(size_t) i] = exnd(exrng); }
            for (int etype : {cpu::kExl3TypeBase + 6, cpu::kStqPairTypeBase + 4}) {
                const bool is_stq = cpu::stq_pair_supported(etype);
                cpu::NativeFmt base_f;
                if (!cpu::native_fmt(etype, etype, kExH, kExFF, base_f, ferr)) {
                    std::printf("FAIL: native_fmt(%d, %d): %s\n", etype, etype, ferr.c_str());
                    ++bad;
                    continue;
                }
                std::vector<uint8_t> eblob(base_f.bytes);
                for (size_t i = 0; i < base_f.bytes - base_f.tail; ++i) eblob[i] = (uint8_t) (exrng() & 0xffu);
                const size_t n_vec = base_f.tail / 2;
                uint8_t* tail = eblob.data() + base_f.bytes - base_f.tail;
                for (size_t i = 0; i < n_vec; ++i) {
                    const uint16_t h16 = basalt::kernels::f16_from_f32(vecd(exrng));
                    std::memcpy(tail + 2 * i, &h16, 2);
                }
                std::vector<uint8_t> aq0(base_f.act_bytes), aq1(base_f.act_bytes);
                cpu::native_quant_act(base_f, ex0.data(), aq0.data());
                cpu::native_quant_act(base_f, ex1.data(), aq1.data());
                const void* actp[2] = {aq0.data(), aq1.data()};
                const float* xp[2] = {ex0.data(), ex1.data()};
                std::vector<float> plain0(kExFF), plain1(kExFF);
                float* plainp[2] = {plain0.data(), plain1.data()};
                cpu::native_gu_rows(base_f, eblob.data(), actp, 2, plainp, 0, kExFF);

                struct Mode { float limit; float gcap; float ucap; bool gelu; const char* name; };
                const Mode modes[] = {
                    {0.25f, 0.f, 0.f, false, "swiglu_limit"},
                    {0.f, 1.5f, 2.0f, false, "softcap"},
                    {0.f, 0.f, 0.f, true, "gelu"},
                };
                for (const Mode& m : modes) {
                    cpu::NativeFmt mf = base_f;
                    mf.swiglu_limit = m.limit;
                    mf.gate_softcap = m.gcap;
                    mf.up_softcap = m.ucap;
                    mf.gelu = m.gelu;
                    std::vector<float> got_ff0(kExFF), got_ff1(kExFF), ref_ff0(kExFF), ref_ff1(kExFF);
                    float* gfp[2] = {got_ff0.data(), got_ff1.data()};
                    float* rfp[2] = {ref_ff0.data(), ref_ff1.data()};
                    cpu::native_gu_rows(mf, eblob.data(), actp, 2, gfp, 0, kExFF);
                    if (is_stq) cpu::stq_gu_rows(cpu::exl3_isa(), mf, eblob.data(), xp, 2, rfp, 0, kExFF);
                    else cpu::exl3_gu_rows(cpu::exl3_isa(), mf, eblob.data(), xp, 2, rfp, 0, kExFF);
                    if (std::memcmp(got_ff0.data(), plain0.data(), kExFF * sizeof(float)) == 0) {
                        std::printf("FAIL: type %d %s did not differ from plain SiLU\n", etype, m.name);
                        ++bad;
                    }
                    if (std::memcmp(got_ff0.data(), ref_ff0.data(), kExFF * sizeof(float)) != 0 ||
                        std::memcmp(got_ff1.data(), ref_ff1.data(), kExFF * sizeof(float)) != 0) {
                        std::printf("FAIL: type %d native_gu_rows %s mismatch vs direct kernel\n", etype, m.name);
                        ++bad;
                    }
                    std::vector<uint8_t> hq0(mf.h_bytes), hq1(mf.h_bytes);
                    cpu::native_quant_h(mf, ref_ff0.data(), hq0.data());
                    cpu::native_quant_h(mf, ref_ff1.data(), hq1.data());
                    const void* hqp[2] = {hq0.data(), hq1.data()};
                    std::vector<float> dref0(kExH), dref1(kExH), pout0(kExH, kSentinel), pout1(kExH, kSentinel);
                    float* drp[2] = {dref0.data(), dref1.data()};
                    cpu::native_down_rows(mf, eblob.data(), hqp, 2, drp, 0, kExH);
                    cpu::ExpertJobMulti ej;
                    ej.blob = eblob.data();
                    ej.nt = 2;
                    ej.nact[0] = aq0.data();
                    ej.nact[1] = aq1.data();
                    ej.out[0] = pout0.data();
                    ej.out[1] = pout1.data();
                    pool.run_split_multi_native(mf, &ej, 1);
                    if (std::memcmp(pout0.data(), dref0.data(), kExH * sizeof(float)) != 0 ||
                        std::memcmp(pout1.data(), dref1.data(), kExH * sizeof(float)) != 0) {
                        std::printf("FAIL: type %d pool %s mismatch vs native_gu_rows/native_down_rows\n", etype, m.name);
                        ++bad;
                    }
                }
            }
        }
        // Non-64B-aligned byte slices in warm_work and prefetch_until_ready (Q2_0 tails with bytes % 64 in 1..7).
        {
            cpu::ExpertPool tail_pool(std::max(3, std::min(7, W)));
            std::mt19937 trng(0x7a11u);
            std::normal_distribution<float> tnd(0.f, 1.f);
            auto check_tail_shape = [&](int te_h, int te_ff, int nb, bool grouped) {
                cpu::NativeFmt tf;
                if (!cpu::native_fmt(GGML_TYPE_Q2_0, GGML_TYPE_Q2_0, te_h, te_ff, tf, ferr)) {
                    std::printf("FAIL: native_fmt(Q2_0, %d, %d): %s\n", te_h, te_ff, ferr.c_str());
                    ++bad;
                    return;
                }
                std::vector<uint8_t> tblob(tf.bytes);
                fill_blob(tblob.data(), tf, (uint64_t) te_h * 97 + (uint64_t) te_ff);
                std::vector<float> tx0((size_t) te_h), tx1((size_t) te_h);
                for (int i = 0; i < te_h; ++i) { tx0[(size_t) i] = tnd(trng); tx1[(size_t) i] = tnd(trng); }
                cpu::ActQ taq[2];
                cpu::act_quant_any(tx0.data(), te_h, taq[0]);
                cpu::act_quant_any(tx1.data(), te_h, taq[1]);
                std::vector<uint8_t> tnact0(tf.act_bytes), tnact1(tf.act_bytes);
                cpu::native_quant_act(tf, tx0.data(), tnact0.data());
                cpu::native_quant_act(tf, tx1.data(), tnact1.data());

                std::vector<float> tg0((size_t) te_ff), tg1((size_t) te_ff), tu0((size_t) te_ff), tu1((size_t) te_ff);
                std::vector<float> tff0((size_t) te_ff), tff1((size_t) te_ff);
                float* tgp[2] = {tg0.data(), tg1.data()};
                float* tup[2] = {tu0.data(), tu1.data()};
                const cpu::ActQ* tap[2] = {&taq[0], &taq[1]};
                cpu::q2_rows_any(tblob.data(), tf.gu_row, te_h / 64, tap, 2, tgp, 0, te_ff);
                cpu::q2_rows_any(tblob.data() + tf.up_off, tf.gu_row, te_h / 64, tap, 2, tup, 0, te_ff);
                const cpu::SwiGlu tglu{};
                for (int r = 0; r < te_ff; ++r) {
                    tff0[(size_t) r] = cpu::swiglu(tglu, tg0[(size_t) r], tu0[(size_t) r]);
                    tff1[(size_t) r] = cpu::swiglu(tglu, tg1[(size_t) r], tu1[(size_t) r]);
                }
                cpu::ActQ ta2[2];
                cpu::act_quant_any(tff0.data(), te_ff, ta2[0]);
                cpu::act_quant_any(tff1.data(), te_ff, ta2[1]);
                const cpu::ActQ* ta2p[2] = {&ta2[0], &ta2[1]};
                std::vector<float> tref0((size_t) te_h), tref1((size_t) te_h);
                float* trp[2] = {tref0.data(), tref1.data()};
                cpu::q2_rows_any(tblob.data() + tf.down_off, tf.d_row, te_ff / 64, ta2p, 2, trp, 0, te_h);

                std::vector<std::vector<float>> tout((size_t) nb * 2, std::vector<float>((size_t) te_h, kSentinel));
                std::vector<cpu::ExpertJobMulti> tjobs((size_t) nb);
                for (int e = 0; e < nb; ++e) {
                    cpu::ExpertJobMulti& tj = tjobs[(size_t) e];
                    tj.blob = tblob.data();
                    tj.nt = 2;
                    tj.act[0] = &taq[0];
                    tj.act[1] = &taq[1];
                    tj.nact[0] = tnact0.data();
                    tj.nact[1] = tnact1.data();
                    tj.out[0] = tout[(size_t) e * 2].data();
                    tj.out[1] = tout[(size_t) e * 2 + 1].data();
                }

                if (grouped) {
                    tail_pool.warm_clear();
                    for (int rep = 0; rep < 64; ++rep) tail_pool.warm_expert(tf, tblob.data());
                    tail_pool.warm_start();
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                    tail_pool.warm_stop();
                    if (tail_pool.start_split_multi_native(tf, tjobs.data(), nb)) tail_pool.finish_split_multi_native();
                    for (int e = 0; e < nb; ++e)
                        if (std::memcmp(tout[(size_t) e * 2].data(), tref0.data(), (size_t) te_h * sizeof(float)) != 0 ||
                            std::memcmp(tout[(size_t) e * 2 + 1].data(), tref1.data(), (size_t) te_h * sizeof(float)) != 0) {
                            std::printf("FAIL: Q2_0 grouped tail (%d, %d) mismatch\n", te_h, te_ff);
                            ++bad;
                            break;
                        }
                    return;
                }
                for (int wk : {1, tail_pool.workers()}) {
                    tail_pool.set_active_workers(wk);
                    for (int rep = 0; rep < 8; ++rep) {
                        for (auto& v : tout) std::fill(v.begin(), v.end(), kSentinel);
                        tail_pool.run_split_multi_native(tf, tjobs.data(), nb);
                        bool ok = true;
                        for (int e = 0; e < nb && ok; ++e)
                            if (std::memcmp(tout[(size_t) e * 2].data(), tref0.data(), (size_t) te_h * sizeof(float)) != 0 ||
                                std::memcmp(tout[(size_t) e * 2 + 1].data(), tref1.data(), (size_t) te_h * sizeof(float)) != 0) {
                                std::printf("FAIL: Q2_0 tail (%d, %d) workers=%d mismatch\n", te_h, te_ff, wk);
                                ++bad;
                                ok = false;
                            }
                        if (!ok) break;
                    }
                }
            };
            // Final down slice ends on a non-64-byte boundary (bytes % 64 in {2, 4, 6}).
            check_tail_shape(64, 1920, 6, false);
            check_tail_shape(64, 640, 6, false);
            check_tail_shape(128, 640, 1, false);
            const std::vector<int> cores = cpu::detect_cpu_topology(false).worker_cores;
            if (cores.size() >= 3 && tail_pool.split_by_groups({{cores[0]}, {cores[1]}, {cores[2]}})) {
                tail_pool.set_active_workers(tail_pool.workers());
                // Final group down span ends on a non-64-byte boundary at blob + tf.bytes.
                check_tail_shape(128, 64, 1, true);
                check_tail_shape(64, 640, 2, true);
            }
        }
        // IQ1_M gate/up and IQ2_XXS/IQ2_XS/IQ1_M down with swiglu_limit == 0 must match ggml single-token bitwise.
        constexpr int kFFK = 512;   // QK_K-aligned (256) intermediate width for IQ2/IQ1 down projections
        std::mt19937 krng(0x2026u);
        std::normal_distribution<float> knd(0.f, 1.f);
        std::vector<float> kx0(H), kx1(H);
        for (int i = 0; i < H; ++i) { kx0[(size_t) i] = knd(krng); kx1[(size_t) i] = knd(krng); }
        for (auto pair : {std::pair<int, int>{GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS},
                          std::pair<int, int>{GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XS},
                          std::pair<int, int>{GGML_TYPE_IQ1_M, GGML_TYPE_IQ1_M}}) {
            cpu::NativeFmt ef;
            if (!cpu::native_fmt(pair.first, pair.second, H, kFFK, ef, ferr, 0.f)) {
                std::printf("FAIL: native_fmt(%d, %d): %s\n", pair.first, pair.second, ferr.c_str());
                ++bad;
                continue;
            }
            std::vector<uint8_t> blob(ef.bytes);
            fill_blob(blob.data(), ef, (uint64_t) pair.first * 100 + (uint64_t) pair.second);
            std::vector<uint8_t> xq0(ef.act_bytes), xq1(ef.act_bytes);
            cpu::native_quant_act(ef, kx0.data(), xq0.data());
            cpu::native_quant_act(ef, kx1.data(), xq1.data());
            std::vector<float> ff_got[2] = {std::vector<float>(kFFK), std::vector<float>(kFFK)};
            std::vector<float> ff_ref[2] = {std::vector<float>(kFFK), std::vector<float>(kFFK)};
            float* fp[2] = {ff_got[0].data(), ff_got[1].data()};
            const void* act[2] = {xq0.data(), xq1.data()};
            cpu::native_gu_rows(ef, blob.data(), act, 2, fp, 0, kFFK);
            const auto* tg = ggml_get_type_traits_cpu((ggml_type) pair.first);
            for (int r = 0; r < kFFK; ++r)
                for (int t = 0; t < 2; ++t) {
                    float g = 0.f, u = 0.f;
                    tg->vec_dot(H, &g, 0, blob.data() + (size_t) r * ef.gu_row, 0, act[t], 0, 1);
                    tg->vec_dot(H, &u, 0, blob.data() + ef.up_off + (size_t) r * ef.up_row, 0, act[t], 0, 1);
                    ff_ref[t][(size_t) r] = (g / (1.f + std::exp(-g))) * u;
                }
            if (std::memcmp(ff_got[0].data(), ff_ref[0].data(), kFFK * sizeof(float)) != 0 ||
                std::memcmp(ff_got[1].data(), ff_ref[1].data(), kFFK * sizeof(float)) != 0) {
                std::printf("FAIL: IQ1_M native_gu_rows mismatch vs ggml\n");
                ++bad;
            }
            std::vector<uint8_t> hq0(ef.h_bytes), hq1(ef.h_bytes);
            cpu::native_quant_h(ef, ff_ref[0].data(), hq0.data());
            cpu::native_quant_h(ef, ff_ref[1].data(), hq1.data());
            const void* hqp[2] = {hq0.data(), hq1.data()};
            std::vector<float> d_got[2] = {std::vector<float>(H), std::vector<float>(H)};
            std::vector<float> d_ref[2] = {std::vector<float>(H), std::vector<float>(H)};
            float* dp[2] = {d_got[0].data(), d_got[1].data()};
            cpu::native_down_rows(ef, blob.data(), hqp, 2, dp, 0, H);
            const auto* td = ggml_get_type_traits_cpu((ggml_type) pair.second);
            for (int r = 0; r < H; ++r)
                for (int t = 0; t < 2; ++t) {
                    float s = 0.f;
                    td->vec_dot(kFFK, &s, 0, blob.data() + ef.down_off + (size_t) r * ef.d_row, 0, hqp[t], 0, 1);
                    d_ref[t][(size_t) r] = s;
                }
            if (std::memcmp(d_got[0].data(), d_ref[0].data(), H * sizeof(float)) != 0 ||
                std::memcmp(d_got[1].data(), d_ref[1].data(), H * sizeof(float)) != 0) {
                std::printf("FAIL: type %d native_down_rows mismatch vs ggml\n", pair.second);
                ++bad;
            }
        }
    }

    {   // wide-nt (nt > MAXT, up to kJobMaxT=32): verify split_wide_jobs fallback (mode 8) matches MAXT chunks bitwise
        cpu::NativeFmt wf{};
        std::string werr;
        const int wH = 512, wFF = 256;
        if (!cpu::native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, wH, wFF, wf, werr)) {
            std::printf("FAIL: wide_nt_pool native_fmt: %s\n", werr.c_str());
            ++bad;
        } else {
            const int wN = 3;
            std::vector<std::vector<uint8_t>> wblobs((size_t) wN, std::vector<uint8_t>(wf.bytes));
            for (int e = 0; e < wN; ++e) fill_blob(wblobs[(size_t) e].data(), wf, 9000u + (uint64_t) e);
            std::vector<std::vector<uint8_t>> wacts((size_t) cpu::kJobMaxT, std::vector<uint8_t>(wf.act_bytes));
            std::vector<float> wx((size_t) wH);
            for (int t = 0; t < cpu::kJobMaxT; ++t) {
                for (int i = 0; i < wH; ++i) wx[(size_t) i] = std::sin((float) (t * 13 + i) * 0.021f) * 0.6f;
                cpu::native_quant_act(wf, wx.data(), wacts[(size_t) t].data());
            }
            for (int nt : {9, 16, 24, 32}) {
                std::vector<float> ref((size_t) wN * (size_t) nt * (size_t) wH, 0.f);
                std::vector<float> got((size_t) wN * (size_t) nt * (size_t) wH, 0.f);
                std::vector<cpu::ExpertJobMulti> jref, jwide;
                for (int e = 0; e < wN; ++e) {
                    for (int t0 = 0; t0 < nt; t0 += cpu::MAXT) {
                        cpu::ExpertJobMulti j{};
                        j.blob = wblobs[(size_t) e].data();
                        j.nt = std::min(cpu::MAXT, nt - t0);
                        for (int t = 0; t < j.nt; ++t) {
                            j.nact[t] = wacts[(size_t) (t0 + t)].data();
                            j.out[t] = ref.data() + ((size_t) e * (size_t) nt + (size_t) (t0 + t)) * (size_t) wH;
                        }
                        jref.push_back(j);
                    }
                    cpu::ExpertJobMulti jw{};
                    jw.blob = wblobs[(size_t) e].data();
                    jw.nt = nt;
                    for (int t = 0; t < nt; ++t) {
                        jw.nact[t] = wacts[(size_t) t].data();
                        jw.out[t] = got.data() + ((size_t) e * (size_t) nt + (size_t) t) * (size_t) wH;
                    }
                    jwide.push_back(jw);
                }
                pool.run_split_multi_native(wf, jref.data(), (int) jref.size(), false);
                pool.run_split_multi_native(wf, jwide.data(), (int) jwide.size(), false);
                if (std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) != 0) {
                    std::printf("FAIL: wide_nt_pool fallback nt=%d mismatch\n", nt);
                    ++bad;
                }
            }
        }
    }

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
                        // Poison expert 1's sparse shard, mark dirty, and submit a WIDE nt=16 sparse batch:
                        // must split to <=8 sparse mode-10 jobs, refresh in column-major layout, and match sref bitwise.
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

    if (bench) {   // a decode layer (15 experts x 2 tokens) and a prompt-sized one (96 x 8), experts far apart in memory
        for (const Format& fm : formats) {
            for (auto shape : {std::pair<int, int>{15, 2}, {96, 8}}) {
                const int n = shape.first, nt = shape.second, reps = n > 32 ? 40 : 200;
                std::vector<std::vector<float>> got((size_t) n * (size_t) nt, std::vector<float>(H));
                std::vector<cpu::ExpertJobMulti> jobs((size_t) n);
                std::vector<double> us;
                for (int r = 0; r < reps; ++r) {
                    for (int e = 0; e < n; ++e) {
                        cpu::ExpertJobMulti& j = jobs[(size_t) e];
                        j.blob = fm.blobs[(size_t) ((r * n + e) % kBlobs)].data();
                        j.nt = nt;
                        for (int t = 0; t < nt; ++t) {
                            j.nact[t] = fm.nact[(size_t) t].data();
                            j.act[t] = &fm.actq[(size_t) t];
                            j.out[t] = got[(size_t) e * (size_t) nt + (size_t) t].data();
                        }
                    }
                    const double t0 = now_ms();
                    pool.run_split_multi_native(fm.f, jobs.data(), n);
                    us.push_back((now_ms() - t0) * 1e3);
                }
                std::sort(us.begin(), us.end());
                const double med = us[us.size() / 2];
                std::printf("  gu %2d down %2d: %2d experts x %d tokens, %d workers + host: median %.1f us (%.1f GB/s)\n", fm.gu, fm.d, n, nt,
                            pool.workers(), med, (double) n * (double) fm.f.bytes / (med * 1e3));
            }
        }
    }
    return bad == 0 ? 0 : 1;
}
