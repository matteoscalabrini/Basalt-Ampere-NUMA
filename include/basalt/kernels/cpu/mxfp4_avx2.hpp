// include/basalt/kernels/cpu/mxfp4_avx2.hpp - AVX2 / AVX-VNNI multi-token dot products for MXFP4 expert rows against
// Q8_0 activations, bitwise equal per token to ggml's single-token AVX2 MXFP4 dot.
#pragma once

#include <cstddef>
#include <cstdint>

#include "basalt/kernels/cpu/swiglu.hpp"

namespace basalt::kernels::cpu {

/// Whether a layer's geometry fits column-major sparse W_down (rows multiple of 64, cols multiple of 32, <= 16384).
bool mxfp4_sparse_down_fits(int n_embd, int n_ff) noexcept;
/// Permutes a row-major MXFP4 W_down matrix [n_embd x n_ff] in place to column-major groups of 32 columns x 64-row chunks.
void mxfp4_permute_down_colmajor(uint8_t* down_blob, int n_embd, int n_ff);

#if defined(__x86_64__) || defined(_M_X64)

/// Whether a layer's geometry fits these kernels (rows a multiple of 64 values, at most 16384).
bool mxfp4_256_fits(int n_embd, int n_ff) noexcept;

/// ff[t][r] = swiglu(glu, gate_r . a[t], up_r . a[t]) for rows [r0, r1); gate rows at blob, up at blob + up_off.
/// `act_q8_1`: when true, `act[t]` points to GPU-produced `block_q8_1` (36 B/block) instead of `block_q8_0` (34 B).
void mxfp4_256_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1, bool act_q8_1 = false);

/// out[t][r] = w_r . a[t] for rows [r0, r1).
void mxfp4_256_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                         int r0, int r1, bool act_q8_1 = false);

/// Explicit ISA rungs (`_base`: AVX2 vpmaddubsw+vpmaddwd; `_vnni`: AVX-VNNI vpdpbusd behind cpu_avxvnni_ok).
void mxfp4_256_gu_rows_base(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                            const void* const* act, int nt, float* const* ff, int r0, int r1, bool act_q8_1 = false);
void mxfp4_256_gu_rows_vnni(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                            const void* const* act, int nt, float* const* ff, int r0, int r1, bool act_q8_1 = false);
void mxfp4_256_down_rows_base(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                              float* const* out, int r0, int r1, bool act_q8_1 = false);
void mxfp4_256_down_rows_vnni(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                              float* const* out, int r0, int r1, bool act_q8_1 = false);

/// Factored-bias, L1D K-tiled single-pass MXFP4 multi-token rows (bitwise invariant across nt=1..8 and row splits,
/// within ~1e-6 FP32 of ggml's two-accumulator dot; eliminates per-token 32B seed loads & strided double weight scans).
void mxfp4_256_gu_rows_fast(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                            const void* const* act, int nt, float* const* ff, int r0, int r1, bool act_q8_1 = false,
                            uint64_t prep_tag = 0);
void mxfp4_256_down_rows_fast(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                              float* const* out, int r0, int r1, bool act_q8_1 = false, uint64_t prep_tag = 0);
void mxfp4_256_gu_rows_fast_base(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                                 const void* const* act, int nt, float* const* ff, int r0, int r1,
                                 bool act_q8_1 = false, uint64_t prep_tag = 0);
void mxfp4_256_gu_rows_fast_vnni(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                                 const void* const* act, int nt, float* const* ff, int r0, int r1,
                                 bool act_q8_1 = false, uint64_t prep_tag = 0);
void mxfp4_256_down_rows_fast_base(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                                   float* const* out, int r0, int r1, bool act_q8_1 = false, uint64_t prep_tag = 0);
void mxfp4_256_down_rows_fast_vnni(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                                   float* const* out, int r0, int r1, bool act_q8_1 = false, uint64_t prep_tag = 0);

/// Pre-packed Q8_0 block metadata (64B aligned) for zero-prep NUMA W_down.
struct alignas(64) Mxfp4FastBlkMeta {
    float d[8];
    int32_t seed[8];
};

/// Read-only view of one pre-packed 1..8-token panel for mxfp4_256_down_rows_fast_prepped.
struct Mxfp4FastPanelView {
    const void* y;                  ///< [nb * nt] 32B-aligned int8[32] blocks
    const Mxfp4FastBlkMeta* meta;   ///< [nb] aligned FP16-roundtripped scales and -12*sum(y) seeds
    int nt;                         ///< 1..8 active tokens in this panel
};

/// Quantizes `n_blocks * 32` floats per token (starting at `h[t]`, stored at block index `b0..b0+n_blocks`) directly
/// into pre-packed `[b * panel_nt + t]` int8 blocks and `meta[b]` (bit-exact with ggml Q8_0 + prep_tokens_fast).
void mxfp4_256_quant_pack_q8_0(const float* const* h, int panel_nt, int b0, int n_blocks,
                               void* y_base, Mxfp4FastBlkMeta* meta_base);

/// out[t][r] = w_r . a[t] for rows [r0, r1) directly from pre-packed panels (zero per-worker prep_tokens_fast).
void mxfp4_256_down_rows_fast_prepped(const uint8_t* w, size_t row_bytes, int n,
                                      const Mxfp4FastPanelView* panels, int n_panels, int total_nt,
                                      float* const* out, int r0, int r1);
void mxfp4_256_down_rows_fast_prepped_base(const uint8_t* w, size_t row_bytes, int n,
                                           const Mxfp4FastPanelView* panels, int n_panels, int total_nt,
                                           float* const* out, int r0, int r1);
void mxfp4_256_down_rows_fast_prepped_vnni(const uint8_t* w, size_t row_bytes, int n,
                                           const Mxfp4FastPanelView* panels, int n_panels, int total_nt,
                                           float* const* out, int r0, int r1);

/// Column-major sparse W_down in AVX2 + FMA: out[t][r] = sum_c w[r][c] * ff[t][c] in FP32 for rows [r0, r1)
/// (multiples of 64), reading only columns where some token's ff[t][c] != 0. Requires mxfp4_sparse_down_fits and cpu_avx2_ok().
void mxfp4_256_sparse_down_rows(const uint8_t* w_colmajor, int n_embd, int n_ff, const float* const* ff, int nt,
                                float* const* out, int r0, int r1);

#else

inline bool mxfp4_256_fits(int, int) noexcept { return false; }
inline void mxfp4_256_gu_rows(const uint8_t*, size_t, size_t, int, const SwiGlu&, const void* const*, int, float* const*,
                              int, int, bool = false) {}
inline void mxfp4_256_down_rows(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int,
                                bool = false) {}
inline void mxfp4_256_gu_rows_base(const uint8_t*, size_t, size_t, int, const SwiGlu&, const void* const*, int,
                                   float* const*, int, int, bool = false) {}
inline void mxfp4_256_gu_rows_vnni(const uint8_t*, size_t, size_t, int, const SwiGlu&, const void* const*, int,
                                   float* const*, int, int, bool = false) {}
inline void mxfp4_256_down_rows_base(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int,
                                     bool = false) {}
inline void mxfp4_256_down_rows_vnni(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int,
                                     bool = false) {}
inline void mxfp4_256_gu_rows_fast(const uint8_t*, size_t, size_t, int, const SwiGlu&, const void* const*, int,
                                   float* const*, int, int, bool = false, uint64_t = 0) {}
inline void mxfp4_256_down_rows_fast(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int,
                                     bool = false, uint64_t = 0) {}
inline void mxfp4_256_gu_rows_fast_base(const uint8_t*, size_t, size_t, int, const SwiGlu&, const void* const*, int,
                                        float* const*, int, int, bool = false, uint64_t = 0) {}
inline void mxfp4_256_gu_rows_fast_vnni(const uint8_t*, size_t, size_t, int, const SwiGlu&, const void* const*, int,
                                        float* const*, int, int, bool = false, uint64_t = 0) {}
inline void mxfp4_256_down_rows_fast_base(const uint8_t*, size_t, int, const void* const*, int, float* const*, int,
                                          int, bool = false, uint64_t = 0) {}
inline void mxfp4_256_down_rows_fast_vnni(const uint8_t*, size_t, int, const void* const*, int, float* const*, int,
                                          int, bool = false, uint64_t = 0) {}
struct alignas(64) Mxfp4FastBlkMeta { float d[8]; int32_t seed[8]; };
struct Mxfp4FastPanelView { const void* y; const Mxfp4FastBlkMeta* meta; int nt; };
inline void mxfp4_256_quant_pack_q8_0(const float* const*, int, int, int, void*, Mxfp4FastBlkMeta*) {}
inline void mxfp4_256_down_rows_fast_prepped(const uint8_t*, size_t, int, const Mxfp4FastPanelView*, int, int, float* const*, int, int) {}
inline void mxfp4_256_down_rows_fast_prepped_base(const uint8_t*, size_t, int, const Mxfp4FastPanelView*, int, int, float* const*, int, int) {}
inline void mxfp4_256_down_rows_fast_prepped_vnni(const uint8_t*, size_t, int, const Mxfp4FastPanelView*, int, int, float* const*, int, int) {}
inline void mxfp4_256_sparse_down_rows(const uint8_t*, int, int, const float* const*, int, float* const*, int, int) {}

#endif

}  // namespace basalt::kernels::cpu
