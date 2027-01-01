// src/models/mistral5/kernels/streams.cu - the wide residual's step: a sublayer's write into the streams and the next
// reads through their norms, one launch; and the squared ReLU with its q8_1 codes
// (basalt/models/mistral5/kernels.hpp). A cluster of blocks per row, each a slice of it; a thread holds the same values of
// every stream, so the write and the reads need no other thread until the norms' sums, which add in a fixed order (the
// blocks' through each other's shared memory): a row's bits do not depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/pdl.hpp"
#include "q8_1_put.cuh"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;
namespace cg = cooperative_groups;

constexpr int kSplit = 8;      // blocks a row: a cluster, their norms' sums through each other's shared memory
constexpr int kThreads = 128;
constexpr int kStepRowsFrom = 256;   // rows from which stream_step runs a block a row
constexpr int kPer = 6;        // values a thread at most: rows of up to kSplit * kThreads * kPer = 6,144 (Flash 5,632)

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

struct StepArgs {
    float* streams;
    const float *update, *update2, *write, *retain;
    float max_forget, eps;
    int width, reads;
    StreamRead read[2];
};

#if BASALT_CUDA_CC >= 90
// Row blockIdx.y, its slice blockIdx.x of width / kSplit values (thread t its values t + kThreads k).
__global__ void __cluster_dims__(kSplit, 1, 1) __launch_bounds__(kThreads) step_kernel(const StepArgs a) {
    __shared__ float2 part[kThreads / 32];
    __shared__ float2 slice_sum;
    const int r = blockIdx.y, W = a.width, n = W / kSplit, base = blockIdx.x * n;
    // the sublayers' gates and norms are weights: in registers before the wait, during the previous kernel's tail
    float wr[kStreams], ret[kStreams];
    if (a.write) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            wr[s] = 2.0f * sigmoidf(a.write[s]);
            ret[s] = 1.0f - a.max_forget * sigmoidf(-a.retain[s]);
        }
    }
    float f[2][kStreams], nrm[2][kPer];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) f[j][s] = j < a.reads ? sigmoidf(a.read[j].logit[s]) : 0.f;
#pragma unroll
        for (int k = 0; k < kPer; ++k)
            nrm[j][k] = j < a.reads && threadIdx.x + k * kThreads < n ? a.read[j].norm[base + threadIdx.x + k * kThreads] : 0.f;
    }
    bk::pdl_wait();
    float* x = a.streams + (size_t) r * kStreams * W;
    float v[kStreams][kPer];
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const int i = base + threadIdx.x + k * kThreads;
        if (threadIdx.x + k * kThreads >= n) break;
        float u = 0.f;
        if (a.write) {
            u = a.update[(size_t) r * W + i];
            if (a.update2) u += a.update2[(size_t) r * W + i];
        }
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float xs = x[(size_t) s * W + i];
            if (a.write) {
                xs = xs * ret[s] + u * wr[s];
                x[(size_t) s * W + i] = xs;
            }
            v[s][k] = xs;
        }
    }
    bk::pdl_launch_dependents();
    if (a.reads == 0) return;   // every block of the cluster returns here: no cluster barrier below is waited for
    float o[2][kPer], ss[2] = {0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const bool in = threadIdx.x + k * kThreads < n;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float t = 0.f;
            if (in)
#pragma unroll
                for (int s = 0; s < kStreams; ++s) t += f[j][s] * v[s][k];
            o[j][k] = t;
            ss[j] += t * t;
        }
    }
    // the row's sums: each block's in warp order, then the cluster's in block order
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o2);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o2);
    }
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = make_float2(ss[0], ss[1]);
    __syncthreads();
    if (threadIdx.x == 0) {
        float2 t = make_float2(0.f, 0.f);
        for (int w = 0; w < kThreads / 32; ++w) t.x += part[w].x, t.y += part[w].y;
        slice_sum = t;
    }
    cg::cluster_group cl = cg::this_cluster();
    cl.sync();
    float2 tot = make_float2(0.f, 0.f);
    for (int b = 0; b < kSplit; ++b) {
        const float2 t = *cl.map_shared_rank(&slice_sum, b);
        tot.x += t.x, tot.y += t.y;
    }
    cl.sync();   // no block leaves while another reads its sum
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            if (threadIdx.x + k * kThreads >= n) break;
            const int i = base + threadIdx.x + k * kThreads;
            const float y = o[j][k] * inv[j] * nrm[j][k];
            rd.out[(size_t) r * W + i] = y;
            if (rd.out_q) q8_1_put(y, static_cast<Q81*>(rd.out_q) + (size_t) r * (W / 32), i);
        }
    }
}

#endif

// step_kernel for many rows: a row a block of kSplit * kThreads threads (no cluster), slice b of it threads b * kThreads ..
// and the sums in the same order (a slice's warps in order, then the slices in order), so the same bits.
__global__ void __launch_bounds__(kSplit * kThreads) step_rows_kernel(const StepArgs a) {
    __shared__ float2 part[kSplit][kThreads / 32];
    __shared__ float2 slice_sum[kSplit];
    bk::pdl_wait();
    const int r = blockIdx.x, W = a.width, n = W / kSplit, sl = threadIdx.x / kThreads, tt = threadIdx.x % kThreads;
    const int base = sl * n;
    float* x = a.streams + (size_t) r * kStreams * W;
    float v[kStreams][kPer];
    float wr[kStreams], ret[kStreams];
    if (a.write) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            wr[s] = 2.0f * sigmoidf(a.write[s]);
            ret[s] = 1.0f - a.max_forget * sigmoidf(-a.retain[s]);
        }
    }
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const int i = base + tt + k * kThreads;
        if (tt + k * kThreads >= n) break;
        float u = 0.f;
        if (a.write) {
            u = a.update[(size_t) r * W + i];
            if (a.update2) u += a.update2[(size_t) r * W + i];
        }
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float xs = x[(size_t) s * W + i];
            if (a.write) {
                xs = xs * ret[s] + u * wr[s];
                x[(size_t) s * W + i] = xs;
            }
            v[s][k] = xs;
        }
    }
    bk::pdl_launch_dependents();
    if (a.reads == 0) return;
    float f[2][kStreams];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int s = 0; s < kStreams; ++s) f[j][s] = j < a.reads ? sigmoidf(a.read[j].logit[s]) : 0.f;
    float o[2][kPer], ss[2] = {0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const bool in = tt + k * kThreads < n;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float t = 0.f;
            if (in)
#pragma unroll
                for (int s = 0; s < kStreams; ++s) t += f[j][s] * v[s][k];
            o[j][k] = t;
            ss[j] += t * t;
        }
    }
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o2);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o2);
    }
    if ((tt & 31) == 0) part[sl][tt >> 5] = make_float2(ss[0], ss[1]);
    __syncthreads();
    if (tt == 0) {
        float2 t = make_float2(0.f, 0.f);
        for (int w = 0; w < kThreads / 32; ++w) t.x += part[sl][w].x, t.y += part[sl][w].y;
        slice_sum[sl] = t;
    }
    __syncthreads();
    float2 tot = make_float2(0.f, 0.f);
    for (int b = 0; b < kSplit; ++b) tot.x += slice_sum[b].x, tot.y += slice_sum[b].y;
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            if (tt + k * kThreads >= n) break;
            const int i = base + tt + k * kThreads;
            const float y = o[j][k] * inv[j] * rd.norm[i];
            rd.out[(size_t) r * W + i] = y;
            if (rd.out_q) q8_1_put(y, static_cast<Q81*>(rd.out_q) + (size_t) r * (W / 32), i);
        }
    }
}

// Vectorized 4-wide block-per-row step (256 threads = 8 warps = 1 warp/slice) for W in {3072, 4096} without q8_1.
// Bit-exact against step_rows_kernel while using float4 coalesced memory ops, hoisted gate sigmoids, and a single CTA barrier.
template <int Per>
__global__ void __launch_bounds__(kSplit * 32) step_rows_v4_kernel(const StepArgs a) {
    constexpr int W = kSplit * 128 * Per;
    constexpr int kSliceVecs = 32 * Per;
    __shared__ float s_wr[kStreams];
    __shared__ float s_ret[kStreams];
    __shared__ float s_f[2][kStreams];
    __shared__ float2 slice_sum[kSplit];
    const int tid = threadIdx.x;
    if (tid < kStreams) {
        if (a.write) {
            s_wr[tid] = 2.0f * sigmoidf(a.write[tid]);
            s_ret[tid] = 1.0f - a.max_forget * sigmoidf(-a.retain[tid]);
        }
        if (a.reads > 0) s_f[0][tid] = sigmoidf(a.read[0].logit[tid]);
        if (a.reads > 1) s_f[1][tid] = sigmoidf(a.read[1].logit[tid]);
    }
    __syncthreads();
    bk::pdl_wait();
    const int r = (int) blockIdx.x;
    const int sl = tid >> 5;
    const int lane = tid & 31;
    const int base_v = sl * kSliceVecs;
    float* x = a.streams + (size_t) r * kStreams * W;
    const bool has_w = a.write != nullptr;
    const bool has_u2 = a.update2 != nullptr;
    const bool r0_live = a.reads > 0;
    const bool r1_live = a.reads > 1;
    float4 o[2][Per];
    float4 ss = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < Per; ++k) {
        const int iv = base_v + k * 32 + lane;
        float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
        if (has_w) {
            u = reinterpret_cast<const float4*>(a.update + (size_t) r * W)[iv];
            if (has_u2) {
                const float4 u2 = reinterpret_cast<const float4*>(a.update2 + (size_t) r * W)[iv];
                u.x += u2.x; u.y += u2.y; u.z += u2.z; u.w += u2.w;
            }
        }
        float4 t0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 t1 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float4* xp = reinterpret_cast<float4*>(x + (size_t) s * W) + iv;
            float4 xs = *xp;
            if (has_w) {
                const float rs = s_ret[s], ws = s_wr[s];
                xs.x = xs.x * rs + u.x * ws;
                xs.y = xs.y * rs + u.y * ws;
                xs.z = xs.z * rs + u.z * ws;
                xs.w = xs.w * rs + u.w * ws;
                *xp = xs;
            }
            if (r0_live) {
                const float f0 = s_f[0][s];
                t0.x += f0 * xs.x; t0.y += f0 * xs.y; t0.z += f0 * xs.z; t0.w += f0 * xs.w;
            }
            if (r1_live) {
                const float f1 = s_f[1][s];
                t1.x += f1 * xs.x; t1.y += f1 * xs.y; t1.z += f1 * xs.z; t1.w += f1 * xs.w;
            }
        }
        if (r0_live) {
            o[0][k] = t0;
            ss.x += t0.x * t0.x; ss.y += t0.y * t0.y; ss.z += t0.z * t0.z; ss.w += t0.w * t0.w;
        }
        if (r1_live) o[1][k] = t1;
    }
    bk::pdl_launch_dependents();
    if (!r0_live) return;
    auto reduce_slice = [](float4 s) -> float {
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            s.x += __shfl_xor_sync(0xffffffffu, s.x, off);
            s.y += __shfl_xor_sync(0xffffffffu, s.y, off);
            s.z += __shfl_xor_sync(0xffffffffu, s.z, off);
            s.w += __shfl_xor_sync(0xffffffffu, s.w, off);
        }
        const float wsum = (s.x + s.z) + (s.y + s.w);
        const float p0 = wsum;
        const float p1 = __shfl_sync(0xffffffffu, wsum, 8);
        const float p2 = __shfl_sync(0xffffffffu, wsum, 16);
        const float p3 = __shfl_sync(0xffffffffu, wsum, 24);
        float t = 0.f;
        t += p0; t += p1; t += p2; t += p3;
        return t;
    };
    const float st0 = reduce_slice(ss);
    float st1 = 0.f;
    if (r1_live) {
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int k = 0; k < Per; ++k) {
            const float4 t1 = o[1][k];
            s.x += t1.x * t1.x; s.y += t1.y * t1.y; s.z += t1.z * t1.z; s.w += t1.w * t1.w;
        }
        st1 = reduce_slice(s);
    }
    if (lane == 0) slice_sum[sl] = make_float2(st0, st1);
    __syncthreads();
    float2 tot = make_float2(0.f, 0.f);
#pragma unroll
    for (int b = 0; b < kSplit; ++b) tot.x += slice_sum[b].x, tot.y += slice_sum[b].y;
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
        const float4* nrm4 = reinterpret_cast<const float4*>(rd.norm);
#pragma unroll
        for (int k = 0; k < Per; ++k) {
            const int iv = base_v + k * 32 + lane;
            const float4 nrm = nrm4[iv];
            const float4 y = make_float4(o[j][k].x * inv[j] * nrm.x, o[j][k].y * inv[j] * nrm.y,
                                         o[j][k].z * inv[j] * nrm.z, o[j][k].w * inv[j] * nrm.w);
            reinterpret_cast<float4*>(rd.out + (size_t) r * W)[iv] = y;
        }
    }
}

// y = relu(cap tanh(x / cap))^2 and its q8_1 codes: a warp a block of 32 values
__global__ void relu2_q8_1_kernel(const float* __restrict__ x, float* __restrict__ y, Q81* __restrict__ yq, int64_t n,
                                  float cap) {
    bk::pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;   // n is a multiple of 32: only whole warps return
    const float v = fmaxf(cap * tanhf(x[i] / cap), 0.0f), r = v * v;
    y[i] = r;
    q8_1_put(r, yq, i);
}

}  // namespace

void relu2_q8_1(const float* x, float* y, void* yq, int64_t n, float cap, void* stream) {
    if (n <= 0) return;
    if (n % 32 != 0) throw std::runtime_error("mistral5 relu2_q8_1: a multiple of 32 values");
    bk::launch_pdl(relu2_q8_1_kernel, dim3((unsigned) ((n + 255) / 256)), dim3(256), 0, (cudaStream_t) stream, x, y,
                   static_cast<Q81*>(yq), n, cap);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 relu2_q8_1: ") + cudaGetErrorString(e));
}

void stream_step(float* streams, const float* update, const float* update2, const float* write, const float* retain,
                 float max_forget, const StreamRead* reads, int n_reads, float eps, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width % (kSplit * 32) != 0 || width > kSplit * kThreads * kPer || n_reads < 0 || n_reads > 2 ||
        (write && !update))
        throw std::runtime_error("mistral5 stream_step: width, reads or update");
    StepArgs a{streams, update, update2, write, retain, max_forget, eps, width, n_reads, {}};
    bool any_q = false;
    bool aligned_v4 = (width == 3072 || width == 4096) &&
                      ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u) &&
                      (!write || ((reinterpret_cast<uintptr_t>(update) & 15u) == 0u &&
                                  (!update2 || (reinterpret_cast<uintptr_t>(update2) & 15u) == 0u)));
    for (int j = 0; j < n_reads; ++j) {
        a.read[j] = reads[j];
        any_q = any_q || (reads[j].out_q != nullptr);
        aligned_v4 = aligned_v4 && ((reinterpret_cast<uintptr_t>(reads[j].norm) & 15u) == 0u) &&
                     (!reads[j].out || (reinterpret_cast<uintptr_t>(reads[j].out) & 15u) == 0u);
    }
    if (aligned_v4 && !any_q) {
        if (width == 3072)
            bk::launch_pdl(step_rows_v4_kernel<3>, dim3((unsigned) rows), dim3(kSplit * 32), 0, (cudaStream_t) stream, a);
        else
            bk::launch_pdl(step_rows_v4_kernel<4>, dim3((unsigned) rows), dim3(kSplit * 32), 0, (cudaStream_t) stream, a);
    } else
#if BASALT_CUDA_CC >= 90
    if (rows < kStepRowsFrom)
        bk::launch_pdl(step_kernel, dim3(kSplit, (unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, a);
    else
#endif
        bk::launch_pdl(step_rows_kernel, dim3((unsigned) rows), dim3(kSplit * kThreads), 0, (cudaStream_t) stream, a);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 stream_step: ") + cudaGetErrorString(e));
}

namespace {

__global__ void __launch_bounds__(256) copy_rows_to_ptrs_kernel(const float* __restrict__ src,
                                                                float* const* __restrict__ dsts, int width) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const float* s = src + (size_t) r * width;
    float* d = dsts[r];
    if ((width & 3) == 0 && (((uintptr_t) s | (uintptr_t) d) & 15u) == 0u) {
        const int w4 = width >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(s);
        float4* d4 = reinterpret_cast<float4*>(d);
        for (int i = threadIdx.x; i < w4; i += blockDim.x) d4[i] = s4[i];
    } else {
        for (int i = threadIdx.x; i < width; i += blockDim.x) d[i] = s[i];
    }
}

}  // namespace

void copy_rows_to_ptrs(const float* src, float* const* dsts, int rows, int width, void* stream) {
    if (rows <= 0 || width <= 0) return;
    bk::launch_pdl(copy_rows_to_ptrs_kernel, dim3((unsigned) rows), dim3(256), 0, (cudaStream_t) stream, src, dsts, width);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 copy_rows_to_ptrs: ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::mistral5
