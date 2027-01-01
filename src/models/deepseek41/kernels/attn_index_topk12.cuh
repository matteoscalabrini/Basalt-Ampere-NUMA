// src/models/deepseek41/kernels/attn_index_topk12.cuh - 12-bit histogram single-block top-k (BASALT_TOPK12).
// Bit-exact with topk_kernel (same kept set, lower-index tie-break, ascending output order, -1 padding, *out_n).
#pragma once

#include "attn_index_topk.cuh"

namespace basalt::models::deepseek41 {
namespace {

__device__ __forceinline__ uint32_t order_key_fast(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t m = (uint32_t) ((int32_t) u >> 31);   // arithmetic: 0 or 0xFFFFFFFF
    uint32_t k = u ^ (m | 0x80000000u);                  // negatives flip, positives set sign bit
    if (k == 0x7FFFFFFFu) k = 0x80000000u;               // -0 ties +0
    return k;
}

__device__ void topk_block_impl12(const float* __restrict__ s, int n, int K, int32_t* __restrict__ out, int out_ld,
                                  int32_t* __restrict__ out_n) {
    constexpr int kHistBins = 4096;  // top 12 bits of order_key (shift 20)
    constexpr int kKeyShift = 20;
    __shared__ uint32_t hist[kHistBins];
    __shared__ int ids[kTopkMax];
    __shared__ uint32_t eq_keys[kTopkMax];
    __shared__ int eq_ids[kTopkMax];
    __shared__ int wsum[32];
    __shared__ uint32_t s_prefix;
    __shared__ int s_nvalid, s_thr_bin, s_need, s_gt_cnt, s_eq_cnt, s_base;

    const int tid = threadIdx.x;

    for (int i = tid; i < kHistBins; i += kTopkThreads) hist[i] = 0;
    __syncthreads();

    const int misalign = (int) ((((uintptr_t) s) >> 2) & 3u);
    const int head = min(n, (4 - misalign) & 3);
    const int n4 = (n - head) >> 2;
    const int tail_start = head + (n4 << 2);
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(s + head);

    // Pass 1: coalesced float4 scan -> count valid rows + 12-bit histogram.
    int local_valid = 0;
    if (tid < head) {
        const float v = s[tid];
        if (v > -INFINITY) { ++local_valid; atomicAdd(&hist[order_key_fast(v) >> kKeyShift], 1u); }
    }
#pragma unroll 2
    for (int base = 0; base < n4; base += kTopkThreads) {
        const int i4 = base + tid;
        float4 fv = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        if (i4 < n4) fv = s4[i4];
        const float vals[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (i4 < n4 && vals[q] > -INFINITY) {
                ++local_valid;
                atomicAdd(&hist[order_key_fast(vals[q]) >> kKeyShift], 1u);
            }
        }
    }
    if (tid < (n - tail_start)) {
        const float v = s[tail_start + tid];
        if (v > -INFINITY) { ++local_valid; atomicAdd(&hist[order_key_fast(v) >> kKeyShift], 1u); }
    }

    int lv = local_valid;
#pragma unroll
    for (int o = 16; o; o >>= 1) lv += __shfl_xor_sync(0xffffffffu, lv, o);
    if ((tid & 31) == 0) wsum[tid >> 5] = lv;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        for (int w = 0; w < 32; ++w) tot += wsum[w];
        s_nvalid = tot; s_gt_cnt = 0; s_eq_cnt = 0; s_base = 0; s_thr_bin = 0; s_need = K;
    }
    __syncthreads();

    const int nvalid = s_nvalid;
    const bool all = nvalid <= K;
    if (!all) {
        // Reverse suffix scan of the 4096 counts, 4 bins per thread; thr_bin = highest bin with count(>= b) >= K.
        const int b0 = tid * 4;
        const int c0 = (int) hist[b0], c1 = (int) hist[b0 + 1], c2 = (int) hist[b0 + 2], c3 = (int) hist[b0 + 3];
        int quad = c0 + c1 + c2 + c3;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_down_sync(0xffffffffu, quad, o);
            if ((tid & 31) + o < 32) quad += y;
        }
        if ((tid & 31) == 0) wsum[tid >> 5] = quad;
        __syncthreads();
        int hi_warps = 0;
#pragma unroll
        for (int w = 0; w < 32; ++w) if (w > (tid >> 5)) hi_warps += wsum[w];
        const int above = quad + hi_warps;
        const int a1 = above - c0, a2 = a1 - c1, a3 = a2 - c2, a4 = a3 - c3;
        if (above >= K && a1 < K) { s_thr_bin = b0; s_need = K - a1; }
        else if (a1 >= K && a2 < K) { s_thr_bin = b0 + 1; s_need = K - a2; }
        else if (a2 >= K && a3 < K) { s_thr_bin = b0 + 2; s_need = K - a3; }
        else if (a3 >= K && a4 < K) { s_thr_bin = b0 + 3; s_need = K - a4; }
        __syncthreads();
    }
    const uint32_t thr_bin = (uint32_t) s_thr_bin;

    // Pass 2: collect rows strictly above thr_bin into ids, and rows in thr_bin into eq_keys/eq_ids.
    auto emit_val = [&](float v, int idx) {
        if (!(v > -INFINITY)) return;
        if (all) { const int p = atomicAdd(&s_gt_cnt, 1); if (p < kTopkMax) ids[p] = idx; return; }
        const uint32_t key = order_key_fast(v);
        const uint32_t bin = key >> kKeyShift;
        if (bin > thr_bin) { const int p = atomicAdd(&s_gt_cnt, 1); if (p < kTopkMax) ids[p] = idx; }
        else if (bin == thr_bin) {
            const int p = atomicAdd(&s_eq_cnt, 1);
            if (p < kTopkMax) { eq_keys[p] = key; eq_ids[p] = idx; }
        }
    };
    if (tid < head) emit_val(s[tid], tid);
    for (int i4 = tid; i4 < n4; i4 += kTopkThreads) {
        const float4 fv = s4[i4];
        const int idx0 = head + (i4 << 2);
        emit_val(fv.x, idx0); emit_val(fv.y, idx0 + 1); emit_val(fv.z, idx0 + 2); emit_val(fv.w, idx0 + 3);
    }
    if (tid < (n - tail_start)) emit_val(s[tail_start + tid], tail_start + tid);
    __syncthreads();

    int cnt = s_gt_cnt;
    if (!all) {
        const int need_in_bin = s_need;
        const int eq_cnt = s_eq_cnt;
        if (eq_cnt <= kTopkMax) {
            if (eq_cnt > need_in_bin) {   // sort boundary bin by (key desc, id asc), take first need_in_bin
                int N = 1; while (N < eq_cnt) N <<= 1;
                for (int i = eq_cnt + tid; i < N; i += kTopkThreads) { eq_keys[i] = 0u; eq_ids[i] = INT32_MAX; }
                __syncthreads();
                for (int k = 2; k <= N; k <<= 1)
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        for (int i = tid; i < N; i += kTopkThreads) {
                            const int ix = i ^ j;
                            if (ix > i) {
                                const bool up = (i & k) == 0;
                                const uint32_t ka = eq_keys[i], kb = eq_keys[ix];
                                const int ia = eq_ids[i], ib = eq_ids[ix];
                                const bool a_worse = (ka < kb) || (ka == kb && ia > ib);
                                if (a_worse == up) { eq_keys[i] = kb; eq_keys[ix] = ka; eq_ids[i] = ib; eq_ids[ix] = ia; }
                            }
                        }
                        __syncthreads();
                    }
            }
            const int take = min(eq_cnt, need_in_bin);
            for (int i = tid; i < take; i += kTopkThreads) ids[cnt + i] = eq_ids[i];
            cnt += take;
            __syncthreads();
        } else {
            // Rare fallback (>kTopkMax entries in the same 12-bit bin): refine remaining 20 bits (7+7+6 passes).
            if (tid == 0) s_prefix = thr_bin << kKeyShift;
            __syncthreads();
            const int shifts[3] = {13, 6, 0};
            const int widths[3] = {7, 7, 6};
#pragma unroll
            for (int pass = 0; pass < 3; ++pass) {
                const int shift = shifts[pass];
                const int width = widths[pass];
                const int nb = 1 << width;
                for (int i = tid; i < nb; i += kTopkThreads) hist[i] = 0;
                __syncthreads();
                const uint32_t prefix = s_prefix;
                for (int i = tid; i < n; i += kTopkThreads) {
                    const float v = s[i];
                    if (!(v > -INFINITY)) continue;
                    const uint32_t key = order_key_fast(v);
                    if ((key >> kKeyShift) != thr_bin) continue;
                    if ((key >> (shift + width)) != (prefix >> (shift + width))) continue;
                    atomicAdd(&hist[(key >> shift) & (uint32_t) (nb - 1)], 1u);
                }
                __syncthreads();
                if (tid == 0) {
                    int need = s_need, cum = 0, sel = 0;
                    for (int b = nb - 1; b >= 0; --b) {
                        if (cum + (int) hist[b] >= need) { sel = b; break; }
                        cum += (int) hist[b];
                    }
                    s_need = need - cum;
                    s_prefix = (prefix & ~(((uint32_t) nb - 1u) << shift)) | ((uint32_t) sel << shift);
                }
                __syncthreads();
            }
            const uint32_t thr = s_prefix;
            const int need_eq = s_need;
            for (int i0 = 0; i0 < n; i0 += kTopkThreads) {
                const int i = i0 + tid;
                const bool ok = i < n && s[i] > -INFINITY && (order_key_fast(s[i]) >> kKeyShift) == thr_bin && order_key_fast(s[i]) > thr;
                int tot;
                const int r = block_scan(ok ? 1 : 0, tot, wsum);
                if (ok) ids[s_gt_cnt + r] = i;
                __syncthreads();
                if (tid == 0) s_gt_cnt += tot;
                __syncthreads();
            }
            for (int i0 = 0; i0 < n && s_base < need_eq; i0 += kTopkThreads) {
                const int i = i0 + tid;
                const bool eq = i < n && s[i] > -INFINITY && order_key_fast(s[i]) == thr;
                int tot;
                const int r = block_scan(eq ? 1 : 0, tot, wsum);
                if (eq && s_base + r < need_eq) ids[s_gt_cnt + s_base + r] = i;
                __syncthreads();
                if (tid == 0) s_base += min(tot, need_eq - s_base);
                __syncthreads();
            }
            if (tid == 0) s_gt_cnt += s_base;
            __syncthreads();
            cnt = s_gt_cnt;
        }
    }

    int N = 1; while (N < cnt) N <<= 1;
    for (int i = cnt + tid; i < N; i += kTopkThreads) ids[i] = INT32_MAX;
    __syncthreads();
    for (int k = 2; k <= N; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < N; i += kTopkThreads) {
                const int ix = i ^ j;
                if (ix > i) {
                    const bool up = (i & k) == 0;
                    const int a = ids[i], b = ids[ix];
                    if ((a > b) == up) { ids[i] = b; ids[ix] = a; }
                }
            }
            __syncthreads();
        }
    for (int i = tid; i < out_ld; i += kTopkThreads) out[i] = i < cnt ? ids[i] : -1;
    if (tid == 0) *out_n = cnt;
}

// One block per token, same contract as topk_kernel; Level-1 block-max (block_size != 0) keeps topk_kernel.
__global__ void __launch_bounds__(kTopkThreads) topk_kernel12(const float* __restrict__ scores, int n, int K,
                                                              int32_t* __restrict__ out, int out_ld,
                                                              int32_t* __restrict__ out_n, const int32_t* __restrict__ pos,
                                                              int ratio, int block_size) {
    (void) block_size;
    const int t = blockIdx.x;
    const float* s = scores + (size_t) t * n;
    if (pos) {
        n = eff_rows(pos, gridDim.x, ratio, n);
    }
    topk_block_impl12(s, n, K, out + (size_t) t * out_ld, out_ld, out_n + t);
}

}  // namespace
}  // namespace basalt::models::deepseek41
