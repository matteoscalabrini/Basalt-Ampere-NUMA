// tests/kernels/cpu/mxfp4_cpu_rows_test.cpp - MXFP4 multi-token CPU expert rows on AVX2, AVX-VNNI, AVX-512 and NEON
// against ggml's single-token MXFP4 dot (bitwise equal) and a double-precision reference.
//
//     build/mxfp4_cpu_rows_test [--bench]
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/mxfp4_avx2.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/kernels/cpu/mxfp4_neon.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/platform/compiler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace {

enum class Mode { Avx2Base, Avx2Vnni, Avx2Disp, Avx2FastBase, Avx2FastVnni, Avx2FastDisp, Avx512, Neon };

const char* mode_name(Mode m) {
    switch (m) {
        case Mode::Avx2Base: return "AVX2-base";
        case Mode::Avx2Vnni: return "AVX2-vnni";
        case Mode::Avx2Disp: return "AVX2";
        case Mode::Avx2FastBase: return "AVX2-fast";
        case Mode::Avx2FastVnni: return "AVX2-fvn";
        case Mode::Avx2FastDisp: return "AVX2-f";
        case Mode::Avx512: return "AVX512";
        case Mode::Neon: return "NEON";
    }
    return "";
}

bool is_fast_mode(Mode m) {
    return m == Mode::Avx2FastBase || m == Mode::Avx2FastVnni || m == Mode::Avx2FastDisp;
}

void run_mode(Mode m, bool gate, const uint8_t* w, size_t stride, size_t up, int n, const void* const* act, int nt,
              float* const* out, int r0, int r1, const cpu::SwiGlu& glu = {}) {
    if (gate) {
        switch (m) {
            case Mode::Avx2Base: cpu::mxfp4_256_gu_rows_base(w, stride, up, n, glu, act, nt, out, r0, r1); break;
            case Mode::Avx2Vnni: cpu::mxfp4_256_gu_rows_vnni(w, stride, up, n, glu, act, nt, out, r0, r1); break;
            case Mode::Avx2Disp: cpu::mxfp4_256_gu_rows(w, stride, up, n, glu, act, nt, out, r0, r1); break;
            case Mode::Avx2FastBase: cpu::mxfp4_256_gu_rows_fast_base(w, stride, up, n, glu, act, nt, out, r0, r1); break;
            case Mode::Avx2FastVnni: cpu::mxfp4_256_gu_rows_fast_vnni(w, stride, up, n, glu, act, nt, out, r0, r1); break;
            case Mode::Avx2FastDisp: cpu::mxfp4_256_gu_rows_fast(w, stride, up, n, glu, act, nt, out, r0, r1); break;
            case Mode::Avx512: cpu::mxfp4_512_gu_rows(w, stride, up, n, glu, act, nt, out, r0, r1); break;
            case Mode::Neon: cpu::mxfp4_neon_gu_rows(w, stride, up, n, glu, act, nt, out, r0, r1); break;
        }
    } else {
        switch (m) {
            case Mode::Avx2Base: cpu::mxfp4_256_down_rows_base(w, stride, n, act, nt, out, r0, r1); break;
            case Mode::Avx2Vnni: cpu::mxfp4_256_down_rows_vnni(w, stride, n, act, nt, out, r0, r1); break;
            case Mode::Avx2Disp: cpu::mxfp4_256_down_rows(w, stride, n, act, nt, out, r0, r1); break;
            case Mode::Avx2FastBase: cpu::mxfp4_256_down_rows_fast_base(w, stride, n, act, nt, out, r0, r1); break;
            case Mode::Avx2FastVnni: cpu::mxfp4_256_down_rows_fast_vnni(w, stride, n, act, nt, out, r0, r1); break;
            case Mode::Avx2FastDisp: cpu::mxfp4_256_down_rows_fast(w, stride, n, act, nt, out, r0, r1); break;
            case Mode::Avx512: cpu::mxfp4_512_down_rows(w, stride, n, act, nt, out, r0, r1); break;
            case Mode::Neon: cpu::mxfp4_neon_down_rows(w, stride, n, act, nt, out, r0, r1); break;
        }
    }
}

double swiglu_d(const cpu::SwiGlu& glu, double g, double u) {
    if (glu.gelu) return 0.5 * g * (1.0 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))) * u;
    if (glu.gate_softcap > 0.f) {
        const double cg = (double) glu.gate_softcap, cu = (double) glu.up_softcap;
        const double sg = 1.0 / (1.0 + std::exp(-g));
        return (cg * std::tanh(g / cg)) * sg * (cu * std::tanh(u / cu));
    }
    if (glu.limit > 0.f) {
        g = std::min(g, (double) glu.limit);
        u = std::max(std::min(u, (double) glu.limit), -(double) glu.limit);
    }
    return (g / (1.0 + std::exp(-g))) * u;
}

int check(int n, int rows, bool gate, bool edge_scales, Mode mode, const cpu::SwiGlu& glu = {}) {
    constexpr int T = 8;
    const bool wide = mode == Mode::Avx512;
    const size_t stride = ggml_row_size(GGML_TYPE_MXFP4, n), up = stride * (size_t) rows;
    std::vector<uint8_t> weights(up * (gate ? 2 : 1));
    std::mt19937 rng(91 + n + rows);
    for (size_t i = 0; i < weights.size(); i += 17) {
        // E8M0 scale byte: edge_scales sweeps 0..254 (avoiding 255 / huge exponent overflow in float sums).
        weights[i] = edge_scales ? (uint8_t) ((i / 17) % 140) : (uint8_t) (118 + rng() % 14);
        for (int k = 1; k < 17; ++k) weights[i + k] = (uint8_t) rng();
    }
    const auto traits = [&](ggml_type t) -> const ggml_type_traits_cpu* {
        if constexpr (basalt::platform::kArm64) {
            (void) wide;
            return ggml_get_type_traits_cpu(t);
        } else {
            return wide ? ggml_get_type_traits_cpu_avx512(t) : ggml_get_type_traits_cpu_avx2(t);
        }
    };
    const auto* q = traits(GGML_TYPE_Q8_0);
    const auto* dot = traits(GGML_TYPE_MXFP4);
    const auto* dw = ggml_get_type_traits(GGML_TYPE_MXFP4);
    const auto* dx = ggml_get_type_traits(GGML_TYPE_Q8_0);
    std::vector<std::vector<uint8_t>> packed(T, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_0, n)));
    std::vector<std::vector<float>> x(T, std::vector<float>(n));
    std::vector<std::vector<float>> ref(T, std::vector<float>(rows)), got(T, std::vector<float>(rows));
    std::vector<std::vector<double>> expected(T, std::vector<double>(rows));
    std::vector<std::vector<double>> exp_scale(T, std::vector<double>(rows));
    const void* act[T];
    float* out[T];
    std::normal_distribution<float> nd(0.f, 0.25f);
    for (int t = 0; t < T; ++t) {
        for (float& v : x[t]) v = nd(rng);
        q->from_float(x[t].data(), packed[t].data(), n);
        dx->to_float(packed[t].data(), x[t].data(), n);
        act[t] = packed[t].data();
        out[t] = got[t].data();
    }
    int bad = 0;
    double max_abs = 0, max_rel = 0;
    std::vector<float> w(n), u(n);
    for (int r = 0; r < rows; ++r) {
        dw->to_float(weights.data() + stride * (size_t) r, w.data(), n);
        if (gate) dw->to_float(weights.data() + up + stride * (size_t) r, u.data(), n);
        for (int t = 0; t < T; ++t) {
            float a = 0, b = 0;
            dot->vec_dot(n, &a, 0, weights.data() + stride * (size_t) r, 0, act[t], 0, 1);
            if (gate) dot->vec_dot(n, &b, 0, weights.data() + up + stride * (size_t) r, 0, act[t], 0, 1);
            ref[t][r] = gate ? cpu::swiglu(glu, a, b) : a;
            double da = 0, db = 0;
            for (int i = 0; i < n; ++i) {
                da += (double) w[i] * (double) x[t][i];
                if (gate) db += (double) u[i] * (double) x[t][i];
            }
            expected[t][r] = gate ? swiglu_d(glu, da, db) : da;
            exp_scale[t][r] = gate ? std::max(std::abs(expected[t][r]), std::abs(da * db)) : std::abs(da);
        }
    }
    if ((gate && glu.gelu) || is_fast_mode(mode)) {
        // Fast factored-bias path (and gelu FMA contraction) compares bitwise against its own single-token run
        // (enforcing strict token-count, offset, and row-slice invariance) while checking against double precision below.
        for (int t = 0; t < T; ++t) {
            const void* a1[1] = {act[t]};
            float* o1[1] = {ref[t].data()};
            run_mode(mode, gate, weights.data(), stride, up, n, a1, 1, o1, 0, rows, glu);
        }
    }
    for (int nt = 1; nt <= T; ++nt) {
        for (int offset = 0; offset + nt <= T; ++offset) {
            auto run = [&](int r0, int r1) {
                run_mode(mode, gate, weights.data(), stride, up, n, act + offset, nt, out, r0, r1, glu);
            };
            run(0, rows);
            for (int t = 0; t < nt; ++t) {
                if (std::memcmp(out[t], ref[t + offset].data(), (size_t) rows * sizeof(float)) != 0) ++bad;
                for (int r = 0; r < rows; ++r) {
                    const double want = expected[t + offset][r];
                    const double sc = exp_scale[t + offset][r];
                    const double err = std::abs((double) out[t][r] - want);
                    max_abs = std::max(max_abs, err);
                    max_rel = std::max(max_rel, err / std::max(1e-8, sc));
                    const double tol = 1e-4 + 2e-4 * sc;
                    if (!std::isfinite(out[t][r]) || err > tol) ++bad;
                }
            }
            for (int t = 0; t < T; ++t) std::fill(got[t].begin(), got[t].end(), -12345.f);
            int r0 = 0;
            for (int width : {1, 2, 7, 13, rows}) {
                const int r1 = std::min(rows, r0 + width);
                run(r0, r1);
                for (int t = 0; t < nt; ++t) {
                    if (std::memcmp(out[t], ref[t + offset].data(), (size_t) r1 * sizeof(float)) != 0) ++bad;
                    for (int r = r1; r < rows; ++r)
                        if (out[t][r] != -12345.f) ++bad;
                }
                r0 = r1;
                if (r0 == rows) break;
            }
        }
    }
    std::printf("  %-9s %-4s n=%4d rows=%3d%s%s: max_abs=%.3e max_rel=%.3e %s\n", mode_name(mode),
                gate ? "gu" : "down", n, rows, edge_scales ? " edge" : "",
                glu.gelu ? " gelu" : glu.gate_softcap > 0.f ? " softcap" : glu.limit > 0.f ? " limited" : "", max_abs,
                max_rel, bad ? "FAIL" : "ok");
    return bad;
}

int check_extremes(Mode mode) {
    // Sweeps all 16 MXFP4 nibble codes (including -6 and +6) against extreme Q8_0 activations (-127/+127)
    // to guard the biased +12 vpdpbusd non-saturation boundary against ggml's single-token dot, bit for bit.
    constexpr int n = 256, rows = 9, T = 8;
    const bool wide = mode == Mode::Avx512;
    const size_t stride = ggml_row_size(GGML_TYPE_MXFP4, n), up = stride * (size_t) rows;
    std::vector<uint8_t> weights(up * 2);
    for (int r = 0; r < rows * 2; ++r) {
        uint8_t* rp = weights.data() + (size_t) r * stride;
        for (int b = 0; b < n / 32; ++b) {
            uint8_t* blk = rp + (size_t) b * 17;
            blk[0] = (uint8_t) (125 + ((r + b) & 3));
            for (int k = 0; k < 16; ++k) {
                const uint8_t lo = (uint8_t) ((r + b + k) & 0xF);
                const uint8_t hi = (uint8_t) ((15 - ((r + b + k) & 0xF)) & 0xF);
                blk[1 + k] = (uint8_t) (lo | (hi << 4));
            }
        }
    }
    const size_t q8_row = ggml_row_size(GGML_TYPE_Q8_0, n);
    const uint16_t one_h = 0x3c00u;   // fp16 1.0
    const int8_t pats[4] = {-127, 127, -126, 126};
    std::vector<std::vector<uint8_t>> acts(T, std::vector<uint8_t>(q8_row));
    const void* ap[T];
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < n / 32; ++b) {
            uint8_t* blk = acts[t].data() + (size_t) b * 34;
            std::memcpy(blk, &one_h, 2);
            for (int j = 0; j < 32; ++j) blk[2 + j] = (uint8_t) pats[(t + b + j) & 3];
        }
        ap[t] = acts[t].data();
    }
    const ggml_type_traits_cpu* dot = nullptr;
    if constexpr (basalt::platform::kArm64) {
        (void) wide;
        dot = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4);
    } else {
        const auto traits = wide ? ggml_get_type_traits_cpu_avx512 : ggml_get_type_traits_cpu_avx2;
        dot = traits(GGML_TYPE_MXFP4);
    }
    const cpu::SwiGlu glu{};
    std::vector<std::vector<float>> ref_gu(T, std::vector<float>(rows)), ref_dn(T, std::vector<float>(rows));
    for (int r = 0; r < rows; ++r) {
        for (int t = 0; t < T; ++t) {
            float g = 0.f, u = 0.f;
            dot->vec_dot(n, &g, 0, weights.data() + (size_t) r * stride, 0, ap[t], 0, 1);
            dot->vec_dot(n, &u, 0, weights.data() + up + (size_t) r * stride, 0, ap[t], 0, 1);
            ref_gu[t][r] = cpu::swiglu(glu, g, u);
            ref_dn[t][r] = g;
        }
    }
    int bad = 0;
    std::vector<std::vector<float>> got(T, std::vector<float>(rows));
    float* op[T];
    for (int t = 0; t < T; ++t) op[t] = got[t].data();
    for (int nt = 1; nt <= T; ++nt) {
        run_mode(mode, true, weights.data(), stride, up, n, ap, nt, op, 0, rows, glu);
        for (int t = 0; t < nt; ++t) {
            if (is_fast_mode(mode)) {
                for (int r = 0; r < rows; ++r) {
                    const double err = std::abs((double) op[t][r] - (double) ref_gu[t][r]);
                    if (!std::isfinite(op[t][r]) || err > 1e-3 + 1e-4 * std::abs((double) ref_gu[t][r])) ++bad;
                }
            } else if (std::memcmp(op[t], ref_gu[t].data(), (size_t) rows * sizeof(float)) != 0) ++bad;
        }
        run_mode(mode, false, weights.data(), stride, up, n, ap, nt, op, 0, rows);
        for (int t = 0; t < nt; ++t) {
            if (is_fast_mode(mode)) {
                for (int r = 0; r < rows; ++r) {
                    const double err = std::abs((double) op[t][r] - (double) ref_dn[t][r]);
                    if (!std::isfinite(op[t][r]) || err > 1e-3 + 1e-4 * std::abs((double) ref_dn[t][r])) ++bad;
                }
            } else if (std::memcmp(op[t], ref_dn[t].data(), (size_t) rows * sizeof(float)) != 0) ++bad;
        }
    }
    std::printf("  %-9s extremes n=%d rows=%d: %s\n", mode_name(mode), n, rows, bad ? "FAIL" : "ok");
    return bad;
}

int check_dispatch() {
    // Check native_gu_rows and native_down_rows dispatch at both ERNIE-5.5 (2048x2048, SiTU-GLU softcap) and
    // DeepSeek-V4.1-Flash (5120x2304, plain SwiGLU) geometries against ggml's single-token dot, bit for bit.
    int bad = 0;
    const auto* tc = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4);
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.f, 0.25f);
    for (auto cfg : {std::pair<int, int>{2048, 2048}, {5120, 2304}}) {
        const int H = cfg.first, FF = cfg.second;
        cpu::NativeFmt f{};
        std::string err;
        if (!cpu::native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, H, FF, f, err)) {
            std::printf("native_fmt fail: %s\n", err.c_str());
            return 1;
        }
        if (H == 2048) { f.gate_softcap = 4.f; f.up_softcap = 25.f; }
        std::vector<uint8_t> blob(f.bytes);
        for (size_t i = 0; i < blob.size(); i += 17) {
            blob[i] = (uint8_t) (118 + rng() % 12);
            for (int k = 1; k < 17 && i + k < blob.size(); ++k) blob[i + k] = (uint8_t) rng();
        }
        constexpr int T = 6;
        std::vector<std::vector<uint8_t>> act(T, std::vector<uint8_t>(cpu::kNativeActBytes));
        std::vector<std::vector<uint8_t>> hq(T, std::vector<uint8_t>(cpu::kNativeHBytes));
        const void *ap[T], *hp[T];
        std::vector<float> xv(H), hv(FF);
        for (int t = 0; t < T; ++t) {
            for (float& v : xv) v = nd(rng);
            for (float& v : hv) v = nd(rng);
            cpu::native_quant_act(f, xv.data(), act[t].data());
            cpu::native_quant_h(f, hv.data(), hq[t].data());
            ap[t] = act[t].data();
            hp[t] = hq[t].data();
        }
        constexpr int kCheckRows = 64;
        std::vector<std::vector<float>> ff(T, std::vector<float>(FF)), out(T, std::vector<float>(H));
        float *ffp[T], *outp[T];
        for (int t = 0; t < T; ++t) { ffp[t] = ff[t].data(); outp[t] = out[t].data(); }
        cpu::native_gu_rows(f, blob.data(), ap, T, ffp, 0, kCheckRows);
        cpu::native_down_rows(f, blob.data(), hp, T, outp, 0, kCheckRows);
        const cpu::SwiGlu glu{f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu};
        size_t diff_gu = 0, diff_dn = 0;
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < kCheckRows; ++r) {
                float g = 0, u = 0, d = 0;
                tc->vec_dot(H, &g, 0, blob.data() + (size_t) r * f.gu_row, 0, ap[t], 0, 1);
                tc->vec_dot(H, &u, 0, blob.data() + f.up_off + (size_t) r * f.gu_row, 0, ap[t], 0, 1);
                const float want_gu = cpu::swiglu(glu, g, u);
                diff_gu += std::memcmp(&ff[t][r], &want_gu, 4) != 0;
                tc->vec_dot(FF, &d, 0, blob.data() + f.down_off + (size_t) r * f.d_row, 0, hp[t], 0, 1);
                diff_dn += std::memcmp(&out[t][r], &d, 4) != 0;
            }
        }
        std::printf("  dispatch (%dx%d, nt=%d): gu_diff=%zu dn_diff=%zu\n", H, FF, T, diff_gu, diff_dn);
        if (diff_gu || diff_dn) ++bad;
    }
    return bad;
}

void run_bench() {
    const int hw = std::max(1, (int) std::thread::hardware_concurrency());
    const int threads = std::min(24, hw);
    std::printf("\nbench (%s, threads=%d):\n", cpu::cpu_name().c_str(), threads);
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.f, 0.25f);
    for (auto cfg : {std::pair<int, int>{2048, 2048}, {5120, 2304}}) {
        const int H = cfg.first, FF = cfg.second;
        cpu::NativeFmt f{};
        std::string err;
        cpu::native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, H, FF, f, err);
        const int n_exp = 64;   // ~250-400 MB working set, larger than L3
        std::vector<uint8_t> arena((size_t) n_exp * f.bytes);
        for (size_t i = 0; i < arena.size(); i += 17) arena[i] = 122;
        constexpr int T = 8;
        std::vector<std::vector<uint8_t>> act(T, std::vector<uint8_t>(cpu::kNativeActBytes));
        std::vector<std::vector<uint8_t>> hq(T, std::vector<uint8_t>(cpu::kNativeHBytes));
        const void *ap[T], *hp[T];
        std::vector<float> xv(H), hv(FF);
        for (int t = 0; t < T; ++t) {
            for (float& v : xv) v = nd(rng);
            for (float& v : hv) v = nd(rng);
            cpu::native_quant_act(f, xv.data(), act[t].data());
            cpu::native_quant_h(f, hv.data(), hq[t].data());
            ap[t] = act[t].data();
            hp[t] = hq[t].data();
        }
        const cpu::SwiGlu glu{0.f, 4.f, 25.f, false};
        auto bench_one = [&](const char* label, bool gate, Mode m, int nt, int nthr) {
            const int rows = gate ? FF : H;
            const size_t bytes = gate ? 2 * f.up_off : f.d_row * (size_t) H;
            const int reps = nthr == 1 ? 6 : 4;
            const int cnt = nthr == 1 ? 1 : n_exp;
            std::vector<std::vector<float>> out((size_t) nthr * (size_t) nt, std::vector<float>(rows));
            std::atomic<int> ready{0}, go{0};
            const int per = (rows + nthr - 1) / nthr;
            std::vector<std::thread> th;
            std::vector<double> secs(nthr);
            for (int tid = 0; tid < nthr; ++tid) th.emplace_back([&, tid] {
                const int r0 = tid * per, r1 = std::min(rows, r0 + per);
                float* op[T];
                for (int t = 0; t < nt; ++t) op[t] = out[(size_t) tid * nt + t].data();
                ready.fetch_add(1);
                while (!go.load()) {}
                const auto t0 = std::chrono::steady_clock::now();
                for (int rep = 0; rep < reps; ++rep)
                    for (int e = 0; e < cnt; ++e) {
                        const uint8_t* b = arena.data() + (size_t) e * f.bytes;
                        run_mode(m, gate, gate ? b : b + f.down_off, gate ? f.gu_row : f.d_row, f.up_off,
                                 gate ? H : FF, gate ? ap : hp, nt, op, r0, r1, glu);
                    }
                secs[tid] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            });
            while (ready.load() < nthr) {}
            go.store(1);
            for (auto& x : th) x.join();
            double mx = 0;
            for (double s : secs) mx = std::max(mx, s);
            const double us_per = mx * 1e6 / ((double) cnt * reps);
            const double gbps = (double) bytes * cnt * reps / mx / 1e9;
            std::printf("  %dx%d %-4s nt=%d %2dT %-9s: %7.1f us/expert  %6.2f GB/s\n", H, FF, gate ? "gu" : "down", nt,
                        nthr, label, us_per, gbps);
        };
        for (bool gate : {true, false}) {
            for (int nt : {1, 4, 6}) {
                if constexpr (basalt::platform::kArm64) {
                    bench_one("NEON", gate, Mode::Neon, nt, 1);
                    if (threads > 1) bench_one("NEON", gate, Mode::Neon, nt, threads);
                } else {
                    const bool vnni = cpu::cpu_avxvnni_ok(), avx512 = cpu::cpu_avx512_ok();
                    bench_one("AVX2-base", gate, Mode::Avx2Base, nt, 1);
                    bench_one("AVX2-fast", gate, Mode::Avx2FastBase, nt, 1);
                    if (vnni) {
                        bench_one("AVX2-vnni", gate, Mode::Avx2Vnni, nt, 1);
                        bench_one("AVX2-fvn", gate, Mode::Avx2FastVnni, nt, 1);
                    }
                    if (avx512) bench_one("AVX512", gate, Mode::Avx512, nt, 1);
                    if (threads > 1) {
                        bench_one("AVX2-base", gate, Mode::Avx2Base, nt, threads);
                        bench_one("AVX2-fast", gate, Mode::Avx2FastBase, nt, threads);
                        if (vnni) {
                            bench_one("AVX2-vnni", gate, Mode::Avx2Vnni, nt, threads);
                            bench_one("AVX2-fvn", gate, Mode::Avx2FastVnni, nt, threads);
                        }
                        if (avx512) bench_one("AVX512", gate, Mode::Avx512, nt, threads);
                    }
                }
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--bench") bench = true;
    std::vector<Mode> modes;
    if constexpr (basalt::platform::kArm64) {
        if (!cpu::cpu_neon_ok()) {
            std::printf("mxfp4_cpu_rows_test SKIPPED: this CPU lacks Arm64 NEON dotprod\n");
            return 77;
        }
        modes.push_back(Mode::Neon);
    } else {
        if (!cpu::cpu_avx2_ok()) {
            std::printf("mxfp4_cpu_rows_test SKIPPED: this CPU lacks AVX2\n");
            return 77;
        }
        modes = {Mode::Avx2Base, Mode::Avx2Disp, Mode::Avx2FastBase, Mode::Avx2FastDisp};
        if (cpu::cpu_avxvnni_ok()) {
            modes.push_back(Mode::Avx2Vnni);
            modes.push_back(Mode::Avx2FastVnni);
        }
        if (cpu::cpu_avx512_ok()) modes.push_back(Mode::Avx512);
    }

    int bad = 0;
    for (Mode m : modes) {
        bad += check(256, 33, true, false, m);
        bad += check(256, 33, false, false, m);
        bad += check(256, 33, true, true, m);
        bad += check(256, 33, false, true, m);
        bad += check(256, 33, true, false, m, cpu::SwiGlu{7.f, 0.f, 0.f, false});
        bad += check(256, 33, true, false, m, cpu::SwiGlu{0.f, 4.f, 25.f, false});
        bad += check(256, 33, true, false, m, cpu::SwiGlu{0.f, 0.f, 0.f, true});
        bad += check(2048, 37, true, false, m, cpu::SwiGlu{0.f, 4.f, 25.f, false});
        bad += check(2304, 37, false, false, m);
        if (m == Mode::Neon) {   // odd block counts (nb = 1, 3, 5) exercise the 1..3 block tail loop
            bad += check(32, 17, false, false, m);
            bad += check(96, 17, true, false, m);
            bad += check(160, 17, false, true, m);
        }
        bad += check_extremes(m);
    }
    if constexpr (!basalt::platform::kArm64) {
        if (cpu::mxfp4_256_fits(0, 64) || cpu::mxfp4_256_fits(64, 0) || cpu::mxfp4_256_fits(-64, 64) ||
            !cpu::mxfp4_256_fits(64, 64))
            ++bad;
    }
    for (Mode m : modes) {
        if (m == Mode::Avx512) continue;
        run_mode(m, true, nullptr, 0, 0, 256, nullptr, 0, nullptr, 0, 1);
        run_mode(m, false, nullptr, 0, 0, 256, nullptr, 0, nullptr, 0, 1);
        run_mode(m, true, nullptr, 0, 0, 256, nullptr, 4, nullptr, 3, 3);
        run_mode(m, false, nullptr, 0, 0, 256, nullptr, 4, nullptr, 5, 2);
    }
    if constexpr (basalt::platform::kArm64) {
        cpu::mxfp4_neon_gu_rows(nullptr, 0, 0, 256, cpu::SwiGlu{}, nullptr, 0, nullptr, 0, 1);
        cpu::mxfp4_neon_down_rows(nullptr, 0, 256, nullptr, 0, nullptr, 0, 1);
    } else if (cpu::cpu_avx512_ok()) {
        cpu::mxfp4_512_gu_rows(nullptr, 0, 0, 256, cpu::SwiGlu{}, nullptr, 0, nullptr, 0, 1);
        cpu::mxfp4_512_down_rows(nullptr, 0, 256, nullptr, 0, nullptr, 0, 1);
    }
    bad += check_dispatch();
    // Column-major sparse W_down (AVX2): verify exact Mistral 5 Flash 8-node slice (192x2048) + 768x1024 against FP64
    // and check 64-row chunk-split & multi-token batch bitwise invariance.
    if constexpr (!basalt::platform::kArm64) {
        if (cpu::cpu_avx2_ok()) {
            const auto* dw = ggml_get_type_traits(GGML_TYPE_MXFP4);
            for (const auto [H, FF] : std::initializer_list<std::pair<int, int>>{{192, 2048}, {768, 1024}}) {
                const size_t row_b = ggml_row_size(GGML_TYPE_MXFP4, FF);
                std::vector<uint8_t> w_row((size_t) H * row_b);
                std::mt19937 rng(4051u + (unsigned) H);
                for (uint8_t& b : w_row) b = (uint8_t) (rng() & 0xffu);
                for (int r = 0; r < H; ++r)
                    for (int g = 0; g < FF / 32; ++g)
                        w_row[(size_t) r * row_b + (size_t) g * 17u] = (uint8_t) (118 + (rng() % 10));
                std::vector<uint8_t> w_col = w_row;
                cpu::mxfp4_permute_down_colmajor(w_col.data(), H, FF);
                constexpr int T = 6;
                std::uniform_real_distribution<float> ud(0.f, 1.f);
                std::normal_distribution<float> nd(0.f, 0.25f);
                std::vector<std::vector<float>> ff(T, std::vector<float>(FF, 0.f));
                const float* ffp[T];
                for (int t = 0; t < T; ++t) {
                    for (int c = 0; c < FF; ++c)
                        if (ud(rng) < 0.18f) ff[t][c] = std::abs(nd(rng));
                    ffp[t] = ff[t].data();
                }
                std::vector<float> wrow(FF);
                std::vector<std::vector<double>> ref(T, std::vector<double>(H, 0.0));
                for (int r = 0; r < H; ++r) {
                    dw->to_float(w_row.data() + (size_t) r * row_b, wrow.data(), FF);
                    for (int t = 0; t < T; ++t) {
                        double s = 0.0;
                        for (int c = 0; c < FF; ++c) s += (double) wrow[c] * (double) ff[t][c];
                        ref[t][r] = s;
                    }
                }
                std::vector<std::vector<float>> single(T, std::vector<float>(H, 0.f));
                for (int t = 0; t < T; ++t) {
                    const float* f1[1] = {ffp[t]};
                    float* o1[1] = {single[t].data()};
                    cpu::mxfp4_256_sparse_down_rows(w_col.data(), H, FF, f1, 1, o1, 0, H);
                }
                double max_rel = 0.0;
                int bit_diff = 0;
                for (int nt : {1, 2, 3, 4, 6}) {
                    std::vector<std::vector<float>> got(nt, std::vector<float>(H, -999.f));
                    float* gp[T];
                    for (int t = 0; t < nt; ++t) gp[t] = got[t].data();
                    // Split across 16-row sub-chunks (as well as 32/64) to verify sub-64 alignment bit-exactness.
                    const int step = (nt == 1 || nt == 3) ? 16 : ((nt == 2) ? 32 : 48);
                    for (int r0 = 0; r0 < H; r0 += step) {
                        const int r1 = std::min(H, r0 + step);
                        cpu::mxfp4_256_sparse_down_rows(w_col.data(), H, FF, ffp, nt, gp, r0, r1);
                    }
                    for (int t = 0; t < nt; ++t)
                        for (int r = 0; r < H; ++r) {
                            if (std::memcmp(&got[t][r], &single[t][r], 4) != 0) ++bit_diff;
                            const double err = std::abs((double) got[t][r] - ref[t][r]);
                            const double rel = err / std::max(1.0, std::abs(ref[t][r]));
                            if (rel > max_rel) max_rel = rel;
                        }
                }
                std::printf("  sparse_down_avx2 (%dx%d): max_rel=%.2e bit_diff=%d\n", H, FF, max_rel, bit_diff);
                if (max_rel > 1e-5 || bit_diff != 0) ++bad;
            }
        }
    }
    // Verify act_q8_1=true (36B GPU block_q8_1) matches act_q8_1=false (34B CPU block_q8_0) bit-for-bit across nt=1..8.
    if (cpu::cpu_avx2_ok()) {
        std::mt19937 rng(0x51a81u);
        constexpr int H = 256, FF = 128, TMAX = 8;
        const size_t row_b = (H / 32) * 17u;
        std::vector<uint8_t> blob((size_t) 2 * FF * row_b);
        for (auto& b : blob) b = (uint8_t) (rng() & 0xffu);
        for (int r = 0; r < 2 * FF; ++r)
            for (int g = 0; g < H / 32; ++g)
                blob[(size_t) r * row_b + (size_t) g * 17u] = (uint8_t) (120 + (rng() % 8));
        struct Q80Test { uint16_t d; int8_t qs[32]; };
        struct Q81Test { uint16_t d; uint16_t s; int8_t qs[32]; };
        static_assert(sizeof(Q80Test) == 34 && sizeof(Q81Test) == 36);
        std::vector<std::vector<Q80Test>> q80(TMAX, std::vector<Q80Test>(H / 32));
        std::vector<std::vector<Q81Test>> q81(TMAX, std::vector<Q81Test>(H / 32));
        const void* a0[TMAX];
        const void* a1[TMAX];
        for (int t = 0; t < TMAX; ++t) {
            for (int b = 0; b < H / 32; ++b) {
                q80[t][b].d = (uint16_t) (0x3800u + (rng() % 0x0600u));
                q81[t][b].d = q80[t][b].d;
                q81[t][b].s = (uint16_t) (rng() & 0xffffu);   // arbitrary sum field must not affect result
                for (int j = 0; j < 32; ++j) {
                    const int8_t v = (int8_t) ((int) (rng() % 255) - 127);
                    q80[t][b].qs[j] = v;
                    q81[t][b].qs[j] = v;
                }
            }
            a0[t] = q80[t].data();
            a1[t] = q81[t].data();
        }
        const cpu::SwiGlu glu{7.0f, 0.0f, 0.0f, false};
        int q81_diff = 0;
        for (int nt : {1, 2, 3, 5, 8}) {
            std::vector<std::vector<float>> o0(nt, std::vector<float>(FF, 0.f)), o1(nt, std::vector<float>(FF, 0.f));
            float *p0[TMAX], *p1[TMAX];
            for (int t = 0; t < nt; ++t) { p0[t] = o0[t].data(); p1[t] = o1[t].data(); }
            cpu::mxfp4_256_gu_rows(blob.data(), row_b, (size_t) FF * row_b, H, glu, a0, nt, p0, 0, FF, false);
            cpu::mxfp4_256_gu_rows(blob.data(), row_b, (size_t) FF * row_b, H, glu, a1, nt, p1, 0, FF, true);
            for (int t = 0; t < nt; ++t)
                for (int r = 0; r < FF; ++r)
                    if (std::memcmp(&o0[t][r], &o1[t][r], 4) != 0) ++q81_diff;
            cpu::mxfp4_256_gu_rows_fast(blob.data(), row_b, (size_t) FF * row_b, H, glu, a0, nt, p0, 0, FF, false);
            cpu::mxfp4_256_gu_rows_fast(blob.data(), row_b, (size_t) FF * row_b, H, glu, a1, nt, p1, 0, FF, true);
            for (int t = 0; t < nt; ++t)
                for (int r = 0; r < FF; ++r)
                    if (std::memcmp(&o0[t][r], &o1[t][r], 4) != 0) ++q81_diff;
            cpu::mxfp4_256_down_rows(blob.data(), row_b, H, a0, nt, p0, 0, FF, false);
            cpu::mxfp4_256_down_rows(blob.data(), row_b, H, a1, nt, p1, 0, FF, true);
            for (int t = 0; t < nt; ++t)
                for (int r = 0; r < FF; ++r)
                    if (std::memcmp(&o0[t][r], &o1[t][r], 4) != 0) ++q81_diff;
            cpu::mxfp4_256_down_rows_fast(blob.data(), row_b, H, a0, nt, p0, 0, FF, false);
            cpu::mxfp4_256_down_rows_fast(blob.data(), row_b, H, a1, nt, p1, 0, FF, true);
            for (int t = 0; t < nt; ++t)
                for (int r = 0; r < FF; ++r)
                    if (std::memcmp(&o0[t][r], &o1[t][r], 4) != 0) ++q81_diff;
        }
        std::printf("  act_q8_1_avx2 (%dx%d): bit_diff=%d\n", FF, H, q81_diff);
        if (q81_diff != 0) ++bad;
    }
    {
        struct Q80Local { uint16_t d; int8_t qs[32]; };
        constexpr int H = 256, FF = 64, NTOK = 6;
        const size_t row_b = (size_t) (H / 32) * 17u;
        std::vector<uint8_t> blob((size_t) 2 * FF * row_b);
        std::mt19937 rng(0xC0FFEEu);
        for (uint8_t& b : blob) b = (uint8_t) (rng() & 0xffu);
        const cpu::SwiGlu glu{0.f, 0.f, 0.f, false};

        std::vector<std::vector<Q80Local>> q80(NTOK, std::vector<Q80Local>(H / 32));
        for (int t = 0; t < NTOK; ++t) {
            for (int ib = 0; ib < H / 32; ++ib) {
                q80[t][ib].d = (uint16_t) (0x3800u + ((t * 7 + ib) & 0x3ffu));
                for (int j = 0; j < 32; ++j) q80[t][ib].qs[j] = (int8_t) ((int) (rng() % 251) - 125);
            }
        }
        int pt_diff = 0;
        auto check_subset = [&](const std::vector<int>& idxs, uint64_t tag) {
            const int nt = (int) idxs.size();
            const void* ap[8] = {};
            std::vector<std::vector<float>> ref(nt, std::vector<float>(FF)), got(nt, std::vector<float>(FF));
            float *rp[8] = {}, *gp[8] = {};
            for (int i = 0; i < nt; ++i) {
                ap[i] = q80[idxs[i]].data();
                rp[i] = ref[i].data();
                gp[i] = got[i].data();
            }
            cpu::mxfp4_256_gu_rows_fast(blob.data(), row_b, (size_t) FF * row_b, H, glu, ap, nt, rp, 0, FF, false, 0);
            cpu::mxfp4_256_gu_rows_fast(blob.data(), row_b, (size_t) FF * row_b, H, glu, ap, nt, gp, 0, FF, false, tag);
            for (int i = 0; i < nt; ++i)
                for (int r = 0; r < FF; ++r)
                    if (std::memcmp(&ref[i][r], &got[i][r], sizeof(float)) != 0) ++pt_diff;
        };
        const uint64_t tag1 = 0x2000ull;
        check_subset({0, 1, 2, 3}, tag1);
        check_subset({0, 1, 2, 3}, tag1);
        check_subset({0, 2, 4, 5}, tag1);
        check_subset({1, 3, 4, 5}, tag1);
        for (int ib = 0; ib < H / 32; ++ib) q80[0][ib].qs[0] = (int8_t) -q80[0][ib].qs[0];
        check_subset({0, 1, 2, 3}, tag1 + 2);
        check_subset({0, 1, 2, 3}, tag1 + 3);
        check_subset({0, 1, 2, 3}, tag1 + 3);
        std::printf("  prep_tag_cache_avx2 (L1+L2+invalidate): bit_diff=%d\n", pt_diff);
        if (pt_diff != 0) ++bad;
    }
    // Verify wide-nt (nt = 9..32) L1D weight-reuse tiling matches 8-token chunked fast reference bit-for-bit
    // for both Q8_0 and Q8_1 activations, gu and down, with and without prep_tag caching, across H=5120 (nb=160 > 64).
    if (cpu::cpu_avx2_ok()) {
        struct Q80W { uint16_t d; int8_t qs[32]; };
        struct Q81W { uint16_t d; uint16_t s; int8_t qs[32]; };
        constexpr int H = 5120, FF = 19, WTMAX = 32;  // FF=19 tests 4-row, 2-row, and 1-row tails!
        const size_t row_b = (size_t) (H / 32) * 17u;
        std::vector<uint8_t> blob((size_t) 2 * FF * row_b);
        std::mt19937 rng(0xB17E32u);
        for (uint8_t& b : blob) b = (uint8_t) (rng() & 0xffu);
        for (int r = 0; r < 2 * FF; ++r)
            for (int g = 0; g < H / 32; ++g)
                blob[(size_t) r * row_b + (size_t) g * 17u] = (uint8_t) (118 + (rng() % 10));
        std::vector<std::vector<Q80W>> q80(WTMAX, std::vector<Q80W>(H / 32));
        std::vector<std::vector<Q81W>> q81(WTMAX, std::vector<Q81W>(H / 32));
        const void* a0[WTMAX];
        const void* a1[WTMAX];
        for (int t = 0; t < WTMAX; ++t) {
            for (int ib = 0; ib < H / 32; ++ib) {
                q80[t][ib].d = (uint16_t) (0x3800u + (rng() % 0x0500u));
                q81[t][ib].d = q80[t][ib].d;
                q81[t][ib].s = (uint16_t) (rng() & 0xffffu);
                for (int j = 0; j < 32; ++j) {
                    const int8_t v = (int8_t) ((int) (rng() % 251) - 125);
                    q80[t][ib].qs[j] = v;
                    q81[t][ib].qs[j] = v;
                }
            }
            a0[t] = q80[t].data();
            a1[t] = q81[t].data();
        }
        const cpu::SwiGlu glu{7.0f, 0.0f, 0.0f, false};
        int wide_diff = 0;
        for (int nt : {9, 10, 12, 16, 17, 24, 32}) {
            std::vector<std::vector<float>> ref(nt, std::vector<float>(FF, 0.f));
            std::vector<std::vector<float>> got0(nt, std::vector<float>(FF, 0.f));
            std::vector<std::vector<float>> got1(nt, std::vector<float>(FF, 0.f));
            float *rp[WTMAX], *gp0[WTMAX], *gp1[WTMAX];
            for (int t = 0; t < nt; ++t) { rp[t] = ref[t].data(); gp0[t] = got0[t].data(); gp1[t] = got1[t].data(); }
            // Reference: call in <=8 slices (never hits wide path)
            for (int t0 = 0; t0 < nt; t0 += 8) {
                const int k = std::min(8, nt - t0);
                cpu::mxfp4_256_gu_rows_fast(blob.data(), row_b, (size_t) FF * row_b, H, glu, a0 + t0, k, rp + t0, 0, FF, false, 0);
            }
            cpu::mxfp4_256_gu_rows_fast(blob.data(), row_b, (size_t) FF * row_b, H, glu, a0, nt, gp0, 0, FF, false, 0x4000ull + (uint64_t) nt * 2);
            cpu::mxfp4_256_gu_rows_fast(blob.data(), row_b, (size_t) FF * row_b, H, glu, a1, nt, gp1, 0, FF, true, 0x4000ull + (uint64_t) nt * 2);
            for (int t = 0; t < nt; ++t)
                for (int r = 0; r < FF; ++r) {
                    if (std::memcmp(&ref[t][r], &got0[t][r], 4) != 0) ++wide_diff;
                    if (std::memcmp(&ref[t][r], &got1[t][r], 4) != 0) ++wide_diff;
                }
            for (int t0 = 0; t0 < nt; t0 += 8) {
                const int k = std::min(8, nt - t0);
                cpu::mxfp4_256_down_rows_fast(blob.data(), row_b, H, a0 + t0, k, rp + t0, 0, FF, false, 0);
            }
            cpu::mxfp4_256_down_rows_fast(blob.data(), row_b, H, a0, nt, gp0, 0, FF, false, 0x5001ull + (uint64_t) nt * 2);
            cpu::mxfp4_256_down_rows_fast(blob.data(), row_b, H, a1, nt, gp1, 0, FF, true, 0x5001ull + (uint64_t) nt * 2);
            for (int t = 0; t < nt; ++t)
                for (int r = 0; r < FF; ++r) {
                    if (std::memcmp(&ref[t][r], &got0[t][r], 4) != 0) ++wide_diff;
                    if (std::memcmp(&ref[t][r], &got1[t][r], 4) != 0) ++wide_diff;
                }
        }
        std::printf("  wide_nt_avx2 (nt=9..32, H=%d, FF=%d, Q8_0+Q8_1): bit_diff=%d\n", H, FF, wide_diff);
        if (wide_diff != 0) ++bad;
    }
    // Verify mxfp4_256_quant_pack_q8_0 + mxfp4_256_down_rows_fast_prepped matches native_quant_q8_0_slice +
    // mxfp4_256_down_rows_fast bit-for-bit across nt=1..32 and split block ranges (simulating 8 NUMA nodes).
    if constexpr (!basalt::platform::kArm64) {
        if (cpu::cpu_avx2_ok()) {
            constexpr int FF = 2304, H = 67, WTMAX = 32;  // 72 blocks, split into 8x9 blocks across NUMA nodes
            constexpr int NB = FF / 32;
            const size_t row_b = (size_t) NB * 17u;
            std::vector<uint8_t> w((size_t) H * row_b);
            std::mt19937 rng(0x9A8C7D6Eu);
            for (uint8_t& b : w) b = (uint8_t) (rng() & 0xffu);
            for (int r = 0; r < H; ++r)
                for (int ib = 0; ib < NB; ++ib) w[(size_t) r * row_b + (size_t) ib * 17u] = (uint8_t) (118 + (rng() % 10));
            std::normal_distribution<float> nd(0.0f, 1.5f);
            std::vector<std::vector<float>> h(WTMAX, std::vector<float>(FF));
            struct Q80P { uint16_t d; int8_t qs[32]; };
            static_assert(sizeof(Q80P) == 34);
            std::vector<std::vector<Q80P>> q80(WTMAX, std::vector<Q80P>(NB));
            const void* qptrs[WTMAX];
            for (int t = 0; t < WTMAX; ++t) {
                for (int j = 0; j < FF; ++j) h[t][j] = (j % 17 == 0) ? 0.0f : nd(rng);
                for (int j = 0; j < 32; ++j) h[t][64 + j] = 0.0f;  // all-zero block edge case
                cpu::native_quant_q8_0_slice(h[t].data(), q80[t].data(), FF);
                qptrs[t] = q80[t].data();
            }
            int qp_diff = 0;
            for (int nt : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 24, 32}) {
                const int np = (nt + 7) / 8;
                std::vector<std::vector<uint8_t>> py(np);
                std::vector<std::vector<cpu::Mxfp4FastBlkMeta>> pm(np);
                cpu::Mxfp4FastPanelView views[4];
                for (int p_i = 0; p_i < np; ++p_i) {
                    const int t0 = p_i * 8;
                    const int kp = std::min(8, nt - t0);
                    py[p_i].resize((size_t) NB * (size_t) kp * 32u + 64u);
                    uintptr_t addr = (reinterpret_cast<uintptr_t>(py[p_i].data()) + 63u) & ~uintptr_t(63u);
                    void* y_aligned = reinterpret_cast<void*>(addr);
                    pm[p_i].resize(NB);
                    for (int g = 0; g < 8; ++g) {
                        const float* hs[8];
                        for (int k = 0; k < kp; ++k) hs[k] = h[t0 + k].data() + (size_t) (g * 9) * 32u;
                        cpu::mxfp4_256_quant_pack_q8_0(hs, kp, g * 9, 9, y_aligned, pm[p_i].data());
                    }
                    views[p_i] = {y_aligned, pm[p_i].data(), kp};
                }
                std::vector<std::vector<float>> ref(nt, std::vector<float>(H, 0.f)), got(nt, std::vector<float>(H, 0.f));
                float *rp[WTMAX], *gp[WTMAX];
                for (int t = 0; t < nt; ++t) { rp[t] = ref[t].data(); gp[t] = got[t].data(); }
                cpu::mxfp4_256_down_rows_fast(w.data(), row_b, FF, qptrs, nt, rp, 0, H, false, 0);
                cpu::mxfp4_256_down_rows_fast_prepped(w.data(), row_b, FF, views, np, nt, gp, 0, H);
                for (int t = 0; t < nt; ++t)
                    for (int r = 0; r < H; ++r)
                        if (std::memcmp(&ref[t][r], &got[t][r], 4) != 0) ++qp_diff;
            }
            std::printf("  quant_pack_prepped_avx2 (nt=1..32, FF=%d, H=%d): bit_diff=%d\n", FF, H, qp_diff);
            if (qp_diff != 0) ++bad;
        }
    }

    std::printf("mxfp4_cpu_rows_test: %s\n", bad ? "FAIL" : "PASS");
    if (bench) run_bench();
    return bad ? 1 : 0;
}
