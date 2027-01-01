// src/kernels/cpu/mxfp4_avx2.cpp - MXFP4 multi-token expert rows in AVX2 (mxfp4_avx2_rows.inc) + AVX-VNNI dispatch.
#include "basalt/kernels/cpu/mxfp4_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "basalt/kernels/cpu/expert_layout.hpp"

#define BASALT_MXFP4_VNNI 0
#define BASALT_MXFP4_EXPORT(name) name##_base
#include "mxfp4_avx2_rows.inc"
#include "mxfp4_avx2_fast.inc"

namespace basalt::kernels::cpu {

bool mxfp4_256_fits(int n_embd, int n_ff) noexcept {
    return n_embd > 0 && n_ff > 0 && n_embd % (2 * QK_MXFP4) == 0 && n_ff % (2 * QK_MXFP4) == 0 && n_embd <= kMaxN &&
           n_ff <= kMaxN;
}

void mxfp4_256_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1, bool act_q8_1) {
    if (nt <= 0 || r0 >= r1) return;
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) mxfp4_256_gu_rows_vnni(blob, gu_row, up_off, n, glu, act, nt, ff, r0, r1, act_q8_1);
    else mxfp4_256_gu_rows_base(blob, gu_row, up_off, n, glu, act, nt, ff, r0, r1, act_q8_1);
}

void mxfp4_256_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                         int r0, int r1, bool act_q8_1) {
    if (nt <= 0 || r0 >= r1) return;
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) mxfp4_256_down_rows_vnni(w, row_bytes, n, act, nt, out, r0, r1, act_q8_1);
    else mxfp4_256_down_rows_base(w, row_bytes, n, act, nt, out, r0, r1, act_q8_1);
}

void mxfp4_256_gu_rows_fast(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                            const void* const* act, int nt, float* const* ff, int r0, int r1, bool act_q8_1,
                            uint64_t prep_tag) {
    if (nt <= 0 || r0 >= r1) return;
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) mxfp4_256_gu_rows_fast_vnni(blob, gu_row, up_off, n, glu, act, nt, ff, r0, r1, act_q8_1, prep_tag);
    else mxfp4_256_gu_rows_fast_base(blob, gu_row, up_off, n, glu, act, nt, ff, r0, r1, act_q8_1, prep_tag);
}

void mxfp4_256_down_rows_fast(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                              float* const* out, int r0, int r1, bool act_q8_1, uint64_t prep_tag) {
    if (nt <= 0 || r0 >= r1) return;
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) mxfp4_256_down_rows_fast_vnni(w, row_bytes, n, act, nt, out, r0, r1, act_q8_1, prep_tag);
    else mxfp4_256_down_rows_fast_base(w, row_bytes, n, act, nt, out, r0, r1, act_q8_1, prep_tag);
}


void mxfp4_256_quant_pack_q8_0(const float* const* h, int panel_nt, int b0, int n_blocks,
                               void* y_base, Mxfp4FastBlkMeta* meta_base) {
    if (panel_nt <= 0 || n_blocks <= 0) return;
    __m256i* y_out = (__m256i*) y_base;
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int ib = 0; ib < n_blocks; ++ib) {
        const int b = b0 + ib;
        __m256i* dy = y_out + (size_t) b * (size_t) panel_nt;
        Mxfp4FastBlkMeta& m = meta_base[b];
        for (int t = 0; t < panel_nt; ++t) {
            const float* x = h[t] + (size_t) ib * 32u;
            __m256 v0 = _mm256_loadu_ps(x);
            __m256 v1 = _mm256_loadu_ps(x + 8);
            __m256 v2 = _mm256_loadu_ps(x + 16);
            __m256 v3 = _mm256_loadu_ps(x + 24);
            __m256 am = _mm256_andnot_ps(sign_bit, v0);
            am = _mm256_max_ps(am, _mm256_andnot_ps(sign_bit, v1));
            am = _mm256_max_ps(am, _mm256_andnot_ps(sign_bit, v2));
            am = _mm256_max_ps(am, _mm256_andnot_ps(sign_bit, v3));
            __m128 m4 = _mm_max_ps(_mm256_extractf128_ps(am, 1), _mm256_castps256_ps128(am));
            m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
            const float max_s = _mm_cvtss_f32(m4);
            const float d = max_s / 127.0f;
            // Exact FP16 roundtrip matching GGML_CPU_FP32_TO_FP16 + h2f.
            const __m128i dh = _mm_cvtps_ph(_mm_set_ss(d), _MM_FROUND_TO_NEAREST_INT);
            m.d[t] = _mm_cvtss_f32(_mm_cvtph_ps(dh));
            const float id = (max_s != 0.0f) ? (127.0f / max_s) : 0.0f;
            const __m256 mul = _mm256_set1_ps(id);
            const __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, mul), _MM_ROUND_NEAREST));
            const __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, mul), _MM_ROUND_NEAREST));
            const __m256i i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, mul), _MM_ROUND_NEAREST));
            const __m256i i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, mul), _MM_ROUND_NEAREST));
            // Sum all 32 int32 quantized values directly in registers -> seed = -12 * sum(qs).
            const __m256i s8 = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
            const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s8), _mm256_extracti128_si256(s8, 1));
            const __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
            const __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(0, 1, 0, 1)));
            m.seed[t] = -12 * _mm_cvtsi128_si32(s1);
            const __m256i p01 = _mm256_packs_epi32(i0, i1);
            const __m256i p23 = _mm256_packs_epi32(i2, i3);
            const __m256i q = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm);
            _mm256_store_si256(dy + t, q);
        }
        for (int t = panel_nt; t < 8; ++t) {
            m.d[t] = 0.0f;
            m.seed[t] = 0;
        }
    }
}

void mxfp4_256_down_rows_fast_prepped(const uint8_t* w, size_t row_bytes, int n,
                                      const Mxfp4FastPanelView* panels, int n_panels, int total_nt,
                                      float* const* out, int r0, int r1) {
    if (total_nt <= 0 || n_panels <= 0 || r0 >= r1) return;
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) mxfp4_256_down_rows_fast_prepped_vnni(w, row_bytes, n, panels, n_panels, total_nt, out, r0, r1);
    else mxfp4_256_down_rows_fast_prepped_base(w, row_bytes, n, panels, n_panels, total_nt, out, r0, r1);
}

// Column-major sparse W_down. Keep the AVX-512 order of FP32 FMAs within a group and across its half-scales.
// Explicit register accumulators prevent GCC -fstack-protector-strong dead stack stores; packing active ff values
// once per call keeps inner loops in L1D even across multi-pass sub-chunks and cross-socket NUMA activations.
namespace {
constexpr int kMaxGroups = kMaxN / 32;

struct alignas(64) SparseScratch {
    uint32_t masks[kMaxGroups];
    int active_cg[kMaxGroups];
    alignas(32) float vals[kMaxN * 4];
};

SparseScratch* sparse_scratch() {
    alignas(64) static thread_local SparseScratch buf;
    return &buf;
}

BASALT_FORCE_INLINE __m256 e8m0_half_8(const uint8_t* p) {
    const __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) p));
    const __m256i normal = _mm256_slli_epi32(_mm256_sub_epi32(e, _mm256_set1_epi32(1)), 23);
    const __m256i sub_m = _mm256_cmpgt_epi32(_mm256_set1_epi32(2), e);
    if (_mm256_testz_si256(sub_m, sub_m)) [[likely]] return _mm256_castsi256_ps(normal);
    const __m256i sub = _mm256_sllv_epi32(_mm256_set1_epi32(0x00200000), e);
    return _mm256_castsi256_ps(_mm256_blendv_epi8(normal, sub, sub_m));
}

BASALT_FORCE_INLINE __m256 cvt8_lo(__m128i wi8) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wi8));
}

BASALT_FORCE_INLINE __m256 cvt8_hi(__m128i wi8) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(wi8, 8)));
}

template <int NT>
BASALT_NOINLINE int active_groups_pack(const float* const* ff, int n_groups, SparseScratch* sc) {
    const __m256 z = _mm256_setzero_ps();
    const float* f0 = ff[0];
    const float* f1 = NT >= 2 ? ff[1] : nullptr;
    const float* f2 = NT >= 3 ? ff[2] : nullptr;
    const float* f3 = NT >= 4 ? ff[3] : nullptr;
    int n_active = 0;
    float* vp = sc->vals;
    for (int cg = 0; cg < n_groups; ++cg) {
        const int off = cg * 32;
        __m256 m0 = _mm256_cmp_ps(_mm256_loadu_ps(f0 + off), z, _CMP_NEQ_UQ);
        __m256 m1 = _mm256_cmp_ps(_mm256_loadu_ps(f0 + off + 8), z, _CMP_NEQ_UQ);
        __m256 m2 = _mm256_cmp_ps(_mm256_loadu_ps(f0 + off + 16), z, _CMP_NEQ_UQ);
        __m256 m3 = _mm256_cmp_ps(_mm256_loadu_ps(f0 + off + 24), z, _CMP_NEQ_UQ);
        if constexpr (NT >= 2) {
            m0 = _mm256_or_ps(m0, _mm256_cmp_ps(_mm256_loadu_ps(f1 + off), z, _CMP_NEQ_UQ));
            m1 = _mm256_or_ps(m1, _mm256_cmp_ps(_mm256_loadu_ps(f1 + off + 8), z, _CMP_NEQ_UQ));
            m2 = _mm256_or_ps(m2, _mm256_cmp_ps(_mm256_loadu_ps(f1 + off + 16), z, _CMP_NEQ_UQ));
            m3 = _mm256_or_ps(m3, _mm256_cmp_ps(_mm256_loadu_ps(f1 + off + 24), z, _CMP_NEQ_UQ));
        }
        if constexpr (NT >= 3) {
            m0 = _mm256_or_ps(m0, _mm256_cmp_ps(_mm256_loadu_ps(f2 + off), z, _CMP_NEQ_UQ));
            m1 = _mm256_or_ps(m1, _mm256_cmp_ps(_mm256_loadu_ps(f2 + off + 8), z, _CMP_NEQ_UQ));
            m2 = _mm256_or_ps(m2, _mm256_cmp_ps(_mm256_loadu_ps(f2 + off + 16), z, _CMP_NEQ_UQ));
            m3 = _mm256_or_ps(m3, _mm256_cmp_ps(_mm256_loadu_ps(f2 + off + 24), z, _CMP_NEQ_UQ));
        }
        if constexpr (NT >= 4) {
            m0 = _mm256_or_ps(m0, _mm256_cmp_ps(_mm256_loadu_ps(f3 + off), z, _CMP_NEQ_UQ));
            m1 = _mm256_or_ps(m1, _mm256_cmp_ps(_mm256_loadu_ps(f3 + off + 8), z, _CMP_NEQ_UQ));
            m2 = _mm256_or_ps(m2, _mm256_cmp_ps(_mm256_loadu_ps(f3 + off + 16), z, _CMP_NEQ_UQ));
            m3 = _mm256_or_ps(m3, _mm256_cmp_ps(_mm256_loadu_ps(f3 + off + 24), z, _CMP_NEQ_UQ));
        }
        const __m256 any = _mm256_or_ps(_mm256_or_ps(m0, m1), _mm256_or_ps(m2, m3));
        if (_mm256_testz_ps(any, any)) continue;
        const uint32_t mask = (uint32_t) _mm256_movemask_ps(m0) | ((uint32_t) _mm256_movemask_ps(m1) << 8) |
                              ((uint32_t) _mm256_movemask_ps(m2) << 16) | ((uint32_t) _mm256_movemask_ps(m3) << 24);
        sc->masks[n_active] = mask;
        sc->active_cg[n_active] = cg;
        ++n_active;
        uint32_t pm = mask;
        while (pm) {
            const int j = std::countr_zero(pm);
            pm &= pm - 1;
            const int col = off + j;
            vp[0] = f0[col];
            if constexpr (NT >= 2) vp[1] = f1[col];
            if constexpr (NT >= 3) vp[2] = f2[col];
            if constexpr (NT >= 4) vp[3] = f3[col];
            vp += NT;
        }
    }
    return n_active;
}

BASALT_FORCE_INLINE void pf_sparse_group(const uint8_t* w, size_t group_bytes, size_t n_embd, size_t ch_byte,
                                         size_t col_stride, int r_base, int cg, uint32_t pm) {
    const uint8_t* pg = w + (size_t) cg * group_bytes;
    _mm_prefetch((const char*) (pg + (size_t) r_base), _MM_HINT_T0);
    const uint8_t* pcols = pg + n_embd + ch_byte;
    while (pm) {
        const int pj = std::countr_zero(pm);
        pm &= pm - 1;
        _mm_prefetch((const char*) (pcols + (size_t) pj * col_stride), _MM_HINT_T0);
    }
}

BASALT_NOINLINE void pass_1tok_64(const uint8_t* w, int n_embd, const SparseScratch* sc, int n_active,
                                  float* out0, int r_base) {
    constexpr int kPfAhead = 2;
    const size_t group_bytes = (size_t) n_embd * 17u;
    const size_t col_stride = (size_t) (n_embd >> 1);
    const size_t ch_byte = (size_t) (r_base >> 6) * 32u;
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_mxfp4);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    const __m256 z = _mm256_setzero_ps();
    alignas(32) float acc[64];
    for (int v = 0; v < 8; ++v) _mm256_store_ps(acc + 8 * v, z);

    const int prime = n_active < kPfAhead ? n_active : kPfAhead;
    for (int pi = 0; pi < prime; ++pi)
        pf_sparse_group(w, group_bytes, (size_t) n_embd, ch_byte, col_stride, r_base, sc->active_cg[pi], sc->masks[pi]);

    const float* vp = sc->vals;
    for (int ai = 0; ai < n_active; ++ai) {
        if (ai + kPfAhead < n_active)
            pf_sparse_group(w, group_bytes, (size_t) n_embd, ch_byte, col_stride, r_base,
                            sc->active_cg[ai + kPfAhead], sc->masks[ai + kPfAhead]);
        const uint8_t* g_ptr = w + (size_t) sc->active_cg[ai] * group_bytes;
        const uint8_t* cols = g_ptr + (size_t) n_embd + ch_byte;
        uint32_t mask = sc->masks[ai];
        __m256 g0 = z, g1 = z, g2 = z, g3 = z, g4 = z, g5 = z, g6 = z, g7 = z;
        while (mask) {
            const int j = std::countr_zero(mask);
            mask &= mask - 1;
            const uint8_t* cp = cols + (size_t) j * col_stride;
            const __m256 a0 = _mm256_broadcast_ss(vp++);
            const __m128i q0 = _mm_loadu_si128((const __m128i*) cp);
            const __m128i q1 = _mm_loadu_si128((const __m128i*) (cp + 16));
            const __m128i w0 = _mm_shuffle_epi8(values, _mm_and_si128(q0, m4b));
            g0 = _mm256_fmadd_ps(cvt8_lo(w0), a0, g0);
            g1 = _mm256_fmadd_ps(cvt8_hi(w0), a0, g1);
            const __m128i w1 = _mm_shuffle_epi8(values, _mm_and_si128(q1, m4b));
            g2 = _mm256_fmadd_ps(cvt8_lo(w1), a0, g2);
            g3 = _mm256_fmadd_ps(cvt8_hi(w1), a0, g3);
            const __m128i w2 = _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q0, 4), m4b));
            g4 = _mm256_fmadd_ps(cvt8_lo(w2), a0, g4);
            g5 = _mm256_fmadd_ps(cvt8_hi(w2), a0, g5);
            const __m128i w3 = _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q1, 4), m4b));
            g6 = _mm256_fmadd_ps(cvt8_lo(w3), a0, g6);
            g7 = _mm256_fmadd_ps(cvt8_hi(w3), a0, g7);
        }
        const uint8_t* s_ptr = g_ptr + (size_t) r_base;
        _mm256_store_ps(acc +  0, _mm256_fmadd_ps(g0, e8m0_half_8(s_ptr +  0), _mm256_load_ps(acc +  0)));
        _mm256_store_ps(acc +  8, _mm256_fmadd_ps(g1, e8m0_half_8(s_ptr +  8), _mm256_load_ps(acc +  8)));
        _mm256_store_ps(acc + 16, _mm256_fmadd_ps(g2, e8m0_half_8(s_ptr + 16), _mm256_load_ps(acc + 16)));
        _mm256_store_ps(acc + 24, _mm256_fmadd_ps(g3, e8m0_half_8(s_ptr + 24), _mm256_load_ps(acc + 24)));
        _mm256_store_ps(acc + 32, _mm256_fmadd_ps(g4, e8m0_half_8(s_ptr + 32), _mm256_load_ps(acc + 32)));
        _mm256_store_ps(acc + 40, _mm256_fmadd_ps(g5, e8m0_half_8(s_ptr + 40), _mm256_load_ps(acc + 40)));
        _mm256_store_ps(acc + 48, _mm256_fmadd_ps(g6, e8m0_half_8(s_ptr + 48), _mm256_load_ps(acc + 48)));
        _mm256_store_ps(acc + 56, _mm256_fmadd_ps(g7, e8m0_half_8(s_ptr + 56), _mm256_load_ps(acc + 56)));
    }
    float* dst = out0 + r_base;
    for (int v = 0; v < 8; ++v) _mm256_storeu_ps(dst + 8 * v, _mm256_load_ps(acc + 8 * v));
}

template <int NT>
BASALT_NOINLINE void pass_nt_16(const uint8_t* w, int n_embd, const SparseScratch* sc, int n_active,
                                float* const* out, int r_base, int p, bool do_pf) {
    static_assert(NT >= 1 && NT <= 4);
    constexpr int kPfAhead = 2;
    const size_t group_bytes = (size_t) n_embd * 17u;
    const size_t col_stride = (size_t) (n_embd >> 1);
    const size_t ch_byte = (size_t) (r_base >> 6) * 32u;
    const int b0 = p & 31, hi_half = p >= 32;
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_mxfp4);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    const __m256 z = _mm256_setzero_ps();

    __m256 acc00 = z, acc01 = z, acc10 = z, acc11 = z;
    alignas(32) float acc_mem[4][16];
    if constexpr (NT >= 3) {
        for (int t = 0; t < NT; ++t) {
            _mm256_store_ps(acc_mem[t], z);
            _mm256_store_ps(acc_mem[t] + 8, z);
        }
    }

    if (do_pf) {
        const int prime = n_active < kPfAhead ? n_active : kPfAhead;
        for (int pi = 0; pi < prime; ++pi)
            pf_sparse_group(w, group_bytes, (size_t) n_embd, ch_byte, col_stride, r_base, sc->active_cg[pi], sc->masks[pi]);
    }

    const float* vp = sc->vals;
    for (int ai = 0; ai < n_active; ++ai) {
        if (do_pf && ai + kPfAhead < n_active)
            pf_sparse_group(w, group_bytes, (size_t) n_embd, ch_byte, col_stride, r_base,
                            sc->active_cg[ai + kPfAhead], sc->masks[ai + kPfAhead]);
        const uint8_t* g_ptr = w + (size_t) sc->active_cg[ai] * group_bytes;
        const uint8_t* cols = g_ptr + (size_t) n_embd + ch_byte + (size_t) b0;
        uint32_t mask = sc->masks[ai];
        __m256 g00 = z, g01 = z, g10 = z, g11 = z, g20 = z, g21 = z, g30 = z, g31 = z;
        while (mask) {
            const int j = std::countr_zero(mask);
            mask &= mask - 1;
            const __m128i q = _mm_loadu_si128((const __m128i*) (cols + (size_t) j * col_stride));
            const __m128i nib = hi_half ? _mm_srli_epi16(q, 4) : q;
            const __m128i w0 = _mm_shuffle_epi8(values, _mm_and_si128(nib, m4b));
            const __m256 wv0 = cvt8_lo(w0);
            const __m256 wv1 = cvt8_hi(w0);
            const __m256 a0 = _mm256_broadcast_ss(vp + 0);
            g00 = _mm256_fmadd_ps(wv0, a0, g00);
            g01 = _mm256_fmadd_ps(wv1, a0, g01);
            if constexpr (NT >= 2) {
                const __m256 a1 = _mm256_broadcast_ss(vp + 1);
                g10 = _mm256_fmadd_ps(wv0, a1, g10);
                g11 = _mm256_fmadd_ps(wv1, a1, g11);
            }
            if constexpr (NT >= 3) {
                const __m256 a2 = _mm256_broadcast_ss(vp + 2);
                g20 = _mm256_fmadd_ps(wv0, a2, g20);
                g21 = _mm256_fmadd_ps(wv1, a2, g21);
            }
            if constexpr (NT >= 4) {
                const __m256 a3 = _mm256_broadcast_ss(vp + 3);
                g30 = _mm256_fmadd_ps(wv0, a3, g30);
                g31 = _mm256_fmadd_ps(wv1, a3, g31);
            }
            vp += NT;
        }
        const uint8_t* s_ptr = g_ptr + (size_t) r_base + (size_t) p;
        const __m256 s0 = e8m0_half_8(s_ptr);
        const __m256 s1 = e8m0_half_8(s_ptr + 8);
        if constexpr (NT <= 2) {
            acc00 = _mm256_fmadd_ps(g00, s0, acc00);
            acc01 = _mm256_fmadd_ps(g01, s1, acc01);
            if constexpr (NT == 2) {
                acc10 = _mm256_fmadd_ps(g10, s0, acc10);
                acc11 = _mm256_fmadd_ps(g11, s1, acc11);
            }
        } else {
            _mm256_store_ps(acc_mem[0], _mm256_fmadd_ps(g00, s0, _mm256_load_ps(acc_mem[0])));
            _mm256_store_ps(acc_mem[0] + 8, _mm256_fmadd_ps(g01, s1, _mm256_load_ps(acc_mem[0] + 8)));
            _mm256_store_ps(acc_mem[1], _mm256_fmadd_ps(g10, s0, _mm256_load_ps(acc_mem[1])));
            _mm256_store_ps(acc_mem[1] + 8, _mm256_fmadd_ps(g11, s1, _mm256_load_ps(acc_mem[1] + 8)));
            _mm256_store_ps(acc_mem[2], _mm256_fmadd_ps(g20, s0, _mm256_load_ps(acc_mem[2])));
            _mm256_store_ps(acc_mem[2] + 8, _mm256_fmadd_ps(g21, s1, _mm256_load_ps(acc_mem[2] + 8)));
            if constexpr (NT == 4) {
                _mm256_store_ps(acc_mem[3], _mm256_fmadd_ps(g30, s0, _mm256_load_ps(acc_mem[3])));
                _mm256_store_ps(acc_mem[3] + 8, _mm256_fmadd_ps(g31, s1, _mm256_load_ps(acc_mem[3] + 8)));
            }
        }
    }
    if constexpr (NT <= 2) {
        _mm256_storeu_ps(out[0] + r_base + p, acc00);
        _mm256_storeu_ps(out[0] + r_base + p + 8, acc01);
        if constexpr (NT == 2) {
            _mm256_storeu_ps(out[1] + r_base + p, acc10);
            _mm256_storeu_ps(out[1] + r_base + p + 8, acc11);
        }
    } else {
        for (int t = 0; t < NT; ++t) {
            float* dst = out[t] + r_base + p;
            _mm256_storeu_ps(dst, _mm256_load_ps(acc_mem[t]));
            _mm256_storeu_ps(dst + 8, _mm256_load_ps(acc_mem[t] + 8));
        }
    }
}

BASALT_NOINLINE void pass_2tok_32(const uint8_t* w, int n_embd, const SparseScratch* sc, int n_active,
                                  float* const* out, int r_base, int p, bool do_pf) {
    constexpr int kPfAhead = 2;
    const size_t group_bytes = (size_t) n_embd * 17u;
    const size_t col_stride = (size_t) (n_embd >> 1);
    const size_t ch_byte = (size_t) (r_base >> 6) * 32u;
    const int hi_half = p >= 32;
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_mxfp4);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    const __m256 z = _mm256_setzero_ps();
    alignas(32) float acc[2][32];
    for (int t = 0; t < 2; ++t)
        for (int v = 0; v < 4; ++v) _mm256_store_ps(acc[t] + 8 * v, z);

    if (do_pf) {
        const int prime = n_active < kPfAhead ? n_active : kPfAhead;
        for (int pi = 0; pi < prime; ++pi)
            pf_sparse_group(w, group_bytes, (size_t) n_embd, ch_byte, col_stride, r_base, sc->active_cg[pi], sc->masks[pi]);
    }

    const float* vp = sc->vals;
    for (int ai = 0; ai < n_active; ++ai) {
        if (do_pf && ai + kPfAhead < n_active)
            pf_sparse_group(w, group_bytes, (size_t) n_embd, ch_byte, col_stride, r_base,
                            sc->active_cg[ai + kPfAhead], sc->masks[ai + kPfAhead]);
        const uint8_t* g_ptr = w + (size_t) sc->active_cg[ai] * group_bytes;
        const uint8_t* cols = g_ptr + (size_t) n_embd + ch_byte;
        uint32_t mask = sc->masks[ai];
        __m256 g00 = z, g01 = z, g02 = z, g03 = z;
        __m256 g10 = z, g11 = z, g12 = z, g13 = z;
        while (mask) {
            const int j = std::countr_zero(mask);
            mask &= mask - 1;
            const uint8_t* cp = cols + (size_t) j * col_stride;
            const __m256 a0 = _mm256_broadcast_ss(vp + 0);
            const __m256 a1 = _mm256_broadcast_ss(vp + 1);
            vp += 2;
            const __m128i q0 = _mm_loadu_si128((const __m128i*) cp);
            const __m128i q1 = _mm_loadu_si128((const __m128i*) (cp + 16));
            const __m128i w0 = _mm_shuffle_epi8(values, _mm_and_si128(hi_half ? _mm_srli_epi16(q0, 4) : q0, m4b));
            const __m256 wv0 = cvt8_lo(w0);
            const __m256 wv1 = cvt8_hi(w0);
            g00 = _mm256_fmadd_ps(wv0, a0, g00); g10 = _mm256_fmadd_ps(wv0, a1, g10);
            g01 = _mm256_fmadd_ps(wv1, a0, g01); g11 = _mm256_fmadd_ps(wv1, a1, g11);
            const __m128i w1 = _mm_shuffle_epi8(values, _mm_and_si128(hi_half ? _mm_srli_epi16(q1, 4) : q1, m4b));
            const __m256 wv2 = cvt8_lo(w1);
            const __m256 wv3 = cvt8_hi(w1);
            g02 = _mm256_fmadd_ps(wv2, a0, g02); g12 = _mm256_fmadd_ps(wv2, a1, g12);
            g03 = _mm256_fmadd_ps(wv3, a0, g03); g13 = _mm256_fmadd_ps(wv3, a1, g13);
        }
        const uint8_t* s_ptr = g_ptr + (size_t) r_base + (size_t) p;
        const __m256 s0 = e8m0_half_8(s_ptr +  0);
        const __m256 s1 = e8m0_half_8(s_ptr +  8);
        const __m256 s2 = e8m0_half_8(s_ptr + 16);
        const __m256 s3 = e8m0_half_8(s_ptr + 24);
        _mm256_store_ps(acc[0] +  0, _mm256_fmadd_ps(g00, s0, _mm256_load_ps(acc[0] +  0)));
        _mm256_store_ps(acc[1] +  0, _mm256_fmadd_ps(g10, s0, _mm256_load_ps(acc[1] +  0)));
        _mm256_store_ps(acc[0] +  8, _mm256_fmadd_ps(g01, s1, _mm256_load_ps(acc[0] +  8)));
        _mm256_store_ps(acc[1] +  8, _mm256_fmadd_ps(g11, s1, _mm256_load_ps(acc[1] +  8)));
        _mm256_store_ps(acc[0] + 16, _mm256_fmadd_ps(g02, s2, _mm256_load_ps(acc[0] + 16)));
        _mm256_store_ps(acc[1] + 16, _mm256_fmadd_ps(g12, s2, _mm256_load_ps(acc[1] + 16)));
        _mm256_store_ps(acc[0] + 24, _mm256_fmadd_ps(g03, s3, _mm256_load_ps(acc[0] + 24)));
        _mm256_store_ps(acc[1] + 24, _mm256_fmadd_ps(g13, s3, _mm256_load_ps(acc[1] + 24)));
    }
    for (int t = 0; t < 2; ++t) {
        float* dst = out[t] + r_base + p;
        for (int v = 0; v < 4; ++v) _mm256_storeu_ps(dst + 8 * v, _mm256_load_ps(acc[t] + 8 * v));
    }
}

template <int NT>
void sparse_rows_nt(const uint8_t* w, int n_embd, int n_ff, const float* const* ff, float* const* out, int r0, int r1) {
    SparseScratch* sc = sparse_scratch();
    const int n_active = active_groups_pack<NT>(ff, n_ff / 32, sc);
    for (int r_base = r0 & ~63; r_base < r1; r_base += 64) {
        const int p_beg = (r0 > r_base) ? (r0 - r_base) : 0;
        const int p_end = (r1 - r_base < 64) ? (r1 - r_base) : 64;
        if constexpr (NT == 1) {
            if (p_beg == 0 && p_end == 64) {
                pass_1tok_64(w, n_embd, sc, n_active, out[0], r_base);
            } else {
                for (int p = p_beg; p < p_end; p += 16)
                    pass_nt_16<1>(w, n_embd, sc, n_active, out, r_base, p, p == p_beg);
            }
        } else if constexpr (NT == 2) {
            if ((p_beg & 31) == 0 && (p_end & 31) == 0) {
                for (int p = p_beg; p < p_end; p += 32)
                    pass_2tok_32(w, n_embd, sc, n_active, out, r_base, p, p == p_beg);
            } else {
                for (int p = p_beg; p < p_end; p += 16)
                    pass_nt_16<2>(w, n_embd, sc, n_active, out, r_base, p, p == p_beg);
            }
        } else {
            for (int p = p_beg; p < p_end; p += 16)
                pass_nt_16<NT>(w, n_embd, sc, n_active, out, r_base, p, p == p_beg);
        }
    }
}
}  // namespace

void mxfp4_256_sparse_down_rows(const uint8_t* w_colmajor, int n_embd, int n_ff, const float* const* ff, int nt,
                                float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t = 0; t < nt; t += 4) {
        switch (nt - t) {
            case 1: sparse_rows_nt<1>(w_colmajor, n_embd, n_ff, ff + t, out + t, r0, r1); break;
            case 2: sparse_rows_nt<2>(w_colmajor, n_embd, n_ff, ff + t, out + t, r0, r1); break;
            case 3: sparse_rows_nt<3>(w_colmajor, n_embd, n_ff, ff + t, out + t, r0, r1); break;
            default: sparse_rows_nt<4>(w_colmajor, n_embd, n_ff, ff + t, out + t, r0, r1); break;
        }
    }
}

}  // namespace basalt::kernels::cpu
