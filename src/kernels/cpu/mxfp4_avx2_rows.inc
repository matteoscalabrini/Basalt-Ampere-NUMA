// src/kernels/cpu/mxfp4_avx2_rows.inc - Exact MXFP4 multi-token expert rows in 256-bit AVX2 / AVX-VNNI.
// Included by mxfp4_avx2.cpp (BASALT_MXFP4_VNNI 0) and mxfp4_avx2_vnni.cpp (BASALT_MXFP4_VNNI 1: vpdpbusd).
//
// Each pair of block_mxfp4 (64 values = 2 Q8_0 blocks) is decoded once for all NT tokens using unsigned weights
// shifted by +12 (kvalues_mxfp4 + 12 in [0..24]) paired with a precomputed -12 * sum(y) four-wise seed per token block,
// preserving the exact two-accumulator FMA order of ggml_vec_dot_mxfp4_q8_0 bit-for-bit.

namespace basalt::kernels::cpu {
namespace {

struct E8M0HalfLut {
    float v[256];
    constexpr E8M0HalfLut() : v{} {
        for (uint32_t x = 0; x < 256; ++x) {
            const uint32_t bits = x < 2 ? (0x00200000u << x) : ((x - 1u) << 23);
            v[x] = std::bit_cast<float>(bits);
        }
    }
};
constexpr E8M0HalfLut kE8m0Lut{};

// kvalues_mxfp4 + 12 in [0..24], duplicated across both 128-bit lanes for 256-bit vpshufb.
// For any y in [-128, 127], 2 * 24 * 128 = 6144 <= 32767 so vpmaddubsw never saturates.
alignas(32) constexpr uint8_t kValuesU8[32] = {
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
};

// Low 128-bit lane extracts low nibbles (shift 0), high 128-bit lane extracts high nibbles (shift 4).
alignas(32) constexpr int32_t kNibbleShift[8] = {0, 0, 0, 0, 4, 4, 4, 4};

constexpr int kMaxN = 16384;
constexpr int kMaxT = 8;
constexpr int kMaxHalfBlks = kMaxT * kMaxN / (2 * QK_MXFP4);
constexpr int kMaxFused2RowT = BASALT_MXFP4_VNNI ? 3 : 2;

// Software prefetch lead distance (in bytes) when streaming weight rows from DRAM.
constexpr int kPrefetchAhead = 2048;
inline void row_ahead(const block_mxfp4* p) { _mm_prefetch((const char*) p + kPrefetchAhead, _MM_HINT_T0); }

struct alignas(32) TokBlk {
    __m256i y;
    __m256i seed;
};

struct alignas(32) TokBuf {
    TokBlk even[kMaxHalfBlks];
    TokBlk odd[kMaxHalfBlks];
    float d_even[kMaxHalfBlks];
    float d_odd[kMaxHalfBlks];
};

TokBuf* tok_buf() {
    alignas(32) static thread_local TokBuf buf;
    return &buf;
}

#if defined(__GNUC__) || defined(__clang__)
#define BASALT_FORCE_INLINE __attribute__((always_inline)) inline
#define BASALT_NOINLINE __attribute__((noinline))
#else
#define BASALT_FORCE_INLINE inline
#define BASALT_NOINLINE
#endif

BASALT_FORCE_INLINE float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

BASALT_FORCE_INLINE float hsum8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

BASALT_FORCE_INLINE __m256i decode_blk(const block_mxfp4* x, const __m256i values, const __m256i m4b, const __m256i nibble) {
    const __m256i bits = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) x->qs));
    return _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srlv_epi32(bits, nibble), m4b));
}

BASALT_FORCE_INLINE __m256i dot32_u8s8(__m256i wu, __m256i y, __m256i aux) {
#if BASALT_MXFP4_VNNI
    return _mm256_dpbusd_avx_epi32(aux, wu, y);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(wu, y), aux);
#endif
}

// Layout-matched CPU view of GPU-produced block_q8_1 (36 bytes: fp16 d, fp16 s, 32 int8 qs).
struct CpuQ81Blk {
    uint16_t d;
    uint16_t s;
    int8_t qs[32];
};
static_assert(sizeof(CpuQ81Blk) == sizeof(block_q8_1), "CpuQ81Blk size mismatch");

template <int NT, typename BlkT>
inline void prep_tokens(const BlkT* const* y, int npairs, TokBuf* tb) {
    const __m256i bias = _mm256_set1_epi8(12);
#if BASALT_MXFP4_VNNI
    const __m256i zero = _mm256_setzero_si256();
#else
    const __m256i neg_ones = _mm256_set1_epi16(-1);
#endif
    for (int ip = 0; ip < npairs; ++ip) {
        TokBlk* de = tb->even + (size_t) ip * NT;
        TokBlk* dod = tb->odd + (size_t) ip * NT;
        float* fe = tb->d_even + (size_t) ip * NT;
        float* fo = tb->d_odd + (size_t) ip * NT;
        for (int t = 0; t < NT; ++t) {
            const __m256i q0 = _mm256_loadu_si256((const __m256i*) y[t][2 * ip + 0].qs);
            const __m256i q1 = _mm256_loadu_si256((const __m256i*) y[t][2 * ip + 1].qs);
            de[t].y = q0;
            dod[t].y = q1;
#if BASALT_MXFP4_VNNI
            de[t].seed = _mm256_sub_epi32(zero, _mm256_dpbusd_avx_epi32(zero, bias, q0));
            dod[t].seed = _mm256_sub_epi32(zero, _mm256_dpbusd_avx_epi32(zero, bias, q1));
#else
            de[t].seed = _mm256_madd_epi16(_mm256_maddubs_epi16(bias, q0), neg_ones);
            dod[t].seed = _mm256_madd_epi16(_mm256_maddubs_epi16(bias, q1), neg_ones);
#endif
            fe[t] = h2f(y[t][2 * ip + 0].d);
            fo[t] = h2f(y[t][2 * ip + 1].d);
        }
    }
}

// Single-token exact dot (R = 1, 2, or 4): scalar locals prevent GCC -fstack-protector-strong dead stack stores.
template <int R>
inline void rows_dot_1tok(const block_mxfp4* const* w, int npairs, const TokBuf* tb, float (*res)[kMaxT]) {
    static_assert(R == 1 || R == 2 || R == 4);
    const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if !BASALT_MXFP4_VNNI
    const __m256i ones = _mm256_set1_epi16(1);
#endif
    const block_mxfp4* wp0 = w[0];
    const block_mxfp4* wp1 = R >= 2 ? w[1] : nullptr;
    const block_mxfp4* wp2 = R >= 4 ? w[2] : nullptr;
    const block_mxfp4* wp3 = R >= 4 ? w[3] : nullptr;
    __m256 a1_0 = _mm256_setzero_ps(), a2_0 = _mm256_setzero_ps();
    __m256 a1_1 = _mm256_setzero_ps(), a2_1 = _mm256_setzero_ps();
    __m256 a1_2 = _mm256_setzero_ps(), a2_2 = _mm256_setzero_ps();
    __m256 a1_3 = _mm256_setzero_ps(), a2_3 = _mm256_setzero_ps();

    const TokBlk* tke = tb->even;
    const TokBlk* tko = tb->odd;
    const float* tde = tb->d_even;
    const float* tdo = tb->d_odd;

    auto step = [&](const block_mxfp4* p, __m256i y, __m256i seed, __m256 dv, __m256& acc) {
        const __m256i wu = decode_blk(p, values, m4b, nibble);
        const __m256 sv = _mm256_broadcast_ss(&kE8m0Lut.v[p->e]);
#if BASALT_MXFP4_VNNI
        const __m256i q = _mm256_dpbusd_avx_epi32(seed, wu, y);
#else
        const __m256i q = _mm256_add_epi32(seed, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, y), ones));
#endif
        acc = _mm256_fmadd_ps(_mm256_mul_ps(dv, sv), _mm256_cvtepi32_ps(q), acc);
    };

    for (int ip = 0; ip < npairs; ++ip) {
        // Explicit unrolled prefetches ensure every active row emits its own prefetcht0.
        row_ahead(wp0);
        if constexpr (R >= 2) row_ahead(wp1);
        if constexpr (R >= 4) {
            row_ahead(wp2);
            row_ahead(wp3);
        }
        const __m256i y0 = tke[ip].y;
        const __m256i seed0 = tke[ip].seed;
        const __m256 dv0 = _mm256_broadcast_ss(tde + ip);
        step(wp0, y0, seed0, dv0, a1_0);
        if constexpr (R >= 2) step(wp1, y0, seed0, dv0, a1_1);
        if constexpr (R >= 4) {
            step(wp2, y0, seed0, dv0, a1_2);
            step(wp3, y0, seed0, dv0, a1_3);
        }

        const __m256i y1 = tko[ip].y;
        const __m256i seed1 = tko[ip].seed;
        const __m256 dv1 = _mm256_broadcast_ss(tdo + ip);
        step(wp0 + 1, y1, seed1, dv1, a2_0);
        wp0 += 2;
        if constexpr (R >= 2) {
            step(wp1 + 1, y1, seed1, dv1, a2_1);
            wp1 += 2;
        }
        if constexpr (R >= 4) {
            step(wp2 + 1, y1, seed1, dv1, a2_2);
            step(wp3 + 1, y1, seed1, dv1, a2_3);
            wp2 += 2;
            wp3 += 2;
        }
    }
    res[0][0] = hsum8(_mm256_add_ps(a1_0, a2_0));
    if constexpr (R >= 2) res[1][0] = hsum8(_mm256_add_ps(a1_1, a2_1));
    if constexpr (R >= 4) {
        res[2][0] = hsum8(_mm256_add_ps(a1_2, a2_2));
        res[3][0] = hsum8(_mm256_add_ps(a1_3, a2_3));
    }
}

template <int NT>
inline void dot_half_1row(const block_mxfp4* p0, int npairs, const TokBlk* tk, const float* td, __m256* acc_out) {
    const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if !BASALT_MXFP4_VNNI
    const __m256i ones = _mm256_set1_epi16(1);
#endif
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps(), a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();

    auto step_t = [&](int t, __m256i wu, __m256 sv, __m256& acc) {
        const __m256 dv = _mm256_broadcast_ss(td + t);
#if BASALT_MXFP4_VNNI
        const __m256i q = _mm256_dpbusd_avx_epi32(tk[t].seed, wu, tk[t].y);
#else
        const __m256i q = _mm256_add_epi32(tk[t].seed, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, tk[t].y), ones));
#endif
        acc = _mm256_fmadd_ps(_mm256_mul_ps(dv, sv), _mm256_cvtepi32_ps(q), acc);
    };

    for (int ip = 0; ip < npairs; ++ip) {
        row_ahead(p0);
        const __m256i wu = decode_blk(p0, values, m4b, nibble);
        const __m256 sv = _mm256_broadcast_ss(&kE8m0Lut.v[p0->e]);
        step_t(0, wu, sv, a0);
        if constexpr (NT > 1) step_t(1, wu, sv, a1);
        if constexpr (NT > 2) step_t(2, wu, sv, a2);
        if constexpr (NT > 3) step_t(3, wu, sv, a3);
        if constexpr (NT > 4) step_t(4, wu, sv, a4);
        if constexpr (NT > 5) step_t(5, wu, sv, a5);
        if constexpr (NT > 6) step_t(6, wu, sv, a6);
        if constexpr (NT > 7) step_t(7, wu, sv, a7);
        p0 += 2;
        tk += NT;
        td += NT;
    }
    acc_out[0] = a0;
    if constexpr (NT > 1) acc_out[1] = a1;
    if constexpr (NT > 2) acc_out[2] = a2;
    if constexpr (NT > 3) acc_out[3] = a3;
    if constexpr (NT > 4) acc_out[4] = a4;
    if constexpr (NT > 5) acc_out[5] = a5;
    if constexpr (NT > 6) acc_out[6] = a6;
    if constexpr (NT > 7) acc_out[7] = a7;
}

template <int NT>
inline void dot_half_2row(const block_mxfp4* p0, const block_mxfp4* p1, int npairs, const TokBlk* tk, const float* td,
                          __m256 (*acc_out)[NT]) {
    static_assert(NT >= 2 && NT <= 3);
    const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if !BASALT_MXFP4_VNNI
    const __m256i ones = _mm256_set1_epi16(1);
#endif
    __m256 a0_0 = _mm256_setzero_ps(), a0_1 = _mm256_setzero_ps(), a0_2 = _mm256_setzero_ps();
    __m256 a1_0 = _mm256_setzero_ps(), a1_1 = _mm256_setzero_ps(), a1_2 = _mm256_setzero_ps();

    auto step_t = [&](int t, __m256i wu0, __m256i wu1, __m256 sv0, __m256 sv1, __m256& r0, __m256& r1) {
        const __m256i y = tk[t].y;
        const __m256i seed = tk[t].seed;
        const __m256 dv = _mm256_broadcast_ss(td + t);
#if BASALT_MXFP4_VNNI
        const __m256i q0 = _mm256_dpbusd_avx_epi32(seed, wu0, y);
        const __m256i q1 = _mm256_dpbusd_avx_epi32(seed, wu1, y);
#else
        const __m256i q0 = _mm256_add_epi32(seed, _mm256_madd_epi16(_mm256_maddubs_epi16(wu0, y), ones));
        const __m256i q1 = _mm256_add_epi32(seed, _mm256_madd_epi16(_mm256_maddubs_epi16(wu1, y), ones));
#endif
        r0 = _mm256_fmadd_ps(_mm256_mul_ps(dv, sv0), _mm256_cvtepi32_ps(q0), r0);
        r1 = _mm256_fmadd_ps(_mm256_mul_ps(dv, sv1), _mm256_cvtepi32_ps(q1), r1);
    };

    for (int ip = 0; ip < npairs; ++ip) {
        row_ahead(p0);
        row_ahead(p1);
        const __m256i wu0 = decode_blk(p0, values, m4b, nibble);
        const __m256i wu1 = decode_blk(p1, values, m4b, nibble);
        const __m256 sv0 = _mm256_broadcast_ss(&kE8m0Lut.v[p0->e]);
        const __m256 sv1 = _mm256_broadcast_ss(&kE8m0Lut.v[p1->e]);
        step_t(0, wu0, wu1, sv0, sv1, a0_0, a1_0);
        step_t(1, wu0, wu1, sv0, sv1, a0_1, a1_1);
        if constexpr (NT > 2) step_t(2, wu0, wu1, sv0, sv1, a0_2, a1_2);
        p0 += 2;
        p1 += 2;
        tk += NT;
        td += NT;
    }
    acc_out[0][0] = a0_0; acc_out[1][0] = a1_0;
    acc_out[0][1] = a0_1; acc_out[1][1] = a1_1;
    if constexpr (NT > 2) { acc_out[0][2] = a0_2; acc_out[1][2] = a1_2; }
}

template <int NT>
inline void rows_dot_2(const block_mxfp4* w0, const block_mxfp4* w1, int npairs, const TokBuf* tb,
                       float (*res)[kMaxT]) {
    if constexpr (NT == 1) {
        const block_mxfp4* w[2] = {w0, w1};
        rows_dot_1tok<2>(w, npairs, tb, res);
    } else if constexpr (NT <= kMaxFused2RowT) {
        alignas(32) __m256 acc1[2][NT], acc2[2][NT];
        dot_half_2row<NT>(w0, w1, npairs, tb->even, tb->d_even, acc1);
        dot_half_2row<NT>(w0 + 1, w1 + 1, npairs, tb->odd, tb->d_odd, acc2);
        for (int k = 0; k < 2; ++k)
            for (int t = 0; t < NT; ++t) res[k][t] = hsum8(_mm256_add_ps(acc1[k][t], acc2[k][t]));
    } else {
        alignas(32) __m256 acc1[2][NT], acc2[2][NT];
        dot_half_1row<NT>(w0, npairs, tb->even, tb->d_even, acc1[0]);
        dot_half_1row<NT>(w1, npairs, tb->even, tb->d_even, acc1[1]);
        dot_half_1row<NT>(w0 + 1, npairs, tb->odd, tb->d_odd, acc2[0]);
        dot_half_1row<NT>(w1 + 1, npairs, tb->odd, tb->d_odd, acc2[1]);
        for (int k = 0; k < 2; ++k)
            for (int t = 0; t < NT; ++t) res[k][t] = hsum8(_mm256_add_ps(acc1[k][t], acc2[k][t]));
    }
}

template <int NT>
inline void rows_dot_1(const block_mxfp4* w0, int npairs, const TokBuf* tb, float (*res)[kMaxT]) {
    if constexpr (NT == 1) {
        const block_mxfp4* w[1] = {w0};
        rows_dot_1tok<1>(w, npairs, tb, res);
    } else {
        alignas(32) __m256 acc1[NT], acc2[NT];
        dot_half_1row<NT>(w0, npairs, tb->even, tb->d_even, acc1);
        dot_half_1row<NT>(w0 + 1, npairs, tb->odd, tb->d_odd, acc2);
        for (int t = 0; t < NT; ++t) res[0][t] = hsum8(_mm256_add_ps(acc1[t], acc2[t]));
    }
}

template <int NT>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu, const void* const* act,
             float* const* ff, int r0, int r1, bool act_q8_1) {
    const int npairs = n / (2 * QK_MXFP4);
    TokBuf* tb = tok_buf();
    if (act_q8_1) {
        const CpuQ81Blk* y[NT];
        for (int t = 0; t < NT; ++t) y[t] = (const CpuQ81Blk*) act[t];
        prep_tokens<NT>(y, npairs, tb);
    } else {
        const block_q8_0* y[NT];
        for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
        prep_tokens<NT>(y, npairs, tb);
    }
    int r = r0;
    if constexpr (NT == 1) {
        float res4[4][kMaxT];
        for (; r + 2 <= r1; r += 2) {
            const block_mxfp4* w4[4] = {
                (const block_mxfp4*) (blob + (size_t) r * gu_row),
                (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row),
                (const block_mxfp4*) (blob + (size_t) (r + 1) * gu_row),
                (const block_mxfp4*) (blob + up_off + (size_t) (r + 1) * gu_row),
            };
            rows_dot_1tok<4>(w4, npairs, tb, res4);
            ff[0][r] = swiglu(glu, res4[0][0], res4[1][0]);
            ff[0][r + 1] = swiglu(glu, res4[2][0], res4[3][0]);
        }
    }
    float res[2][kMaxT];
    for (; r < r1; ++r) {
        const block_mxfp4* wg = (const block_mxfp4*) (blob + (size_t) r * gu_row);
        const block_mxfp4* wu = (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row);
        rows_dot_2<NT>(wg, wu, npairs, tb, res);
        for (int t = 0; t < NT; ++t) ff[t][r] = swiglu(glu, res[0][t], res[1][t]);
    }
}

template <int NT>
void down_rows(const uint8_t* w0, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1,
               bool act_q8_1) {
    const int npairs = n / (2 * QK_MXFP4);
    TokBuf* tb = tok_buf();
    if (act_q8_1) {
        const CpuQ81Blk* y[NT];
        for (int t = 0; t < NT; ++t) y[t] = (const CpuQ81Blk*) act[t];
        prep_tokens<NT>(y, npairs, tb);
    } else {
        const block_q8_0* y[NT];
        for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
        prep_tokens<NT>(y, npairs, tb);
    }
    int r = r0;
    if constexpr (NT == 1) {
        float res4[4][kMaxT];
        for (; r + 4 <= r1; r += 4) {
            const block_mxfp4* w4[4] = {
                (const block_mxfp4*) (w0 + (size_t) r * row_bytes),
                (const block_mxfp4*) (w0 + (size_t) (r + 1) * row_bytes),
                (const block_mxfp4*) (w0 + (size_t) (r + 2) * row_bytes),
                (const block_mxfp4*) (w0 + (size_t) (r + 3) * row_bytes),
            };
            rows_dot_1tok<4>(w4, npairs, tb, res4);
            for (int k = 0; k < 4; ++k) out[0][r + k] = res4[k][0];
        }
    }
    float res[2][kMaxT];
    for (; r + 2 <= r1; r += 2) {
        const block_mxfp4* rA = (const block_mxfp4*) (w0 + (size_t) r * row_bytes);
        const block_mxfp4* rB = (const block_mxfp4*) (w0 + (size_t) (r + 1) * row_bytes);
        rows_dot_2<NT>(rA, rB, npairs, tb, res);
        for (int t = 0; t < NT; ++t) {
            out[t][r] = res[0][t];
            out[t][r + 1] = res[1][t];
        }
    }
    if (r < r1) {
        const block_mxfp4* rA = (const block_mxfp4*) (w0 + (size_t) r * row_bytes);
        rows_dot_1<NT>(rA, npairs, tb, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[0][t];
    }
}

}  // namespace

void BASALT_MXFP4_EXPORT(mxfp4_256_gu_rows)(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                                            const void* const* act, int nt, float* const* ff, int r0, int r1,
                                            bool act_q8_1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = ff + t0;
        switch (k) {
            case 1: gu_rows<1>(blob, gu_row, up_off, n, glu, a, o, r0, r1, act_q8_1); break;
            case 2: gu_rows<2>(blob, gu_row, up_off, n, glu, a, o, r0, r1, act_q8_1); break;
            case 3: gu_rows<3>(blob, gu_row, up_off, n, glu, a, o, r0, r1, act_q8_1); break;
            case 4: gu_rows<4>(blob, gu_row, up_off, n, glu, a, o, r0, r1, act_q8_1); break;
            case 5: gu_rows<5>(blob, gu_row, up_off, n, glu, a, o, r0, r1, act_q8_1); break;
            case 6: gu_rows<6>(blob, gu_row, up_off, n, glu, a, o, r0, r1, act_q8_1); break;
            case 7: gu_rows<7>(blob, gu_row, up_off, n, glu, a, o, r0, r1, act_q8_1); break;
            case 8: gu_rows<8>(blob, gu_row, up_off, n, glu, a, o, r0, r1, act_q8_1); break;
        }
    }
}

void BASALT_MXFP4_EXPORT(mxfp4_256_down_rows)(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                                              float* const* out, int r0, int r1, bool act_q8_1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        switch (k) {
            case 1: down_rows<1>(w, row_bytes, n, a, o, r0, r1, act_q8_1); break;
            case 2: down_rows<2>(w, row_bytes, n, a, o, r0, r1, act_q8_1); break;
            case 3: down_rows<3>(w, row_bytes, n, a, o, r0, r1, act_q8_1); break;
            case 4: down_rows<4>(w, row_bytes, n, a, o, r0, r1, act_q8_1); break;
            case 5: down_rows<5>(w, row_bytes, n, a, o, r0, r1, act_q8_1); break;
            case 6: down_rows<6>(w, row_bytes, n, a, o, r0, r1, act_q8_1); break;
            case 7: down_rows<7>(w, row_bytes, n, a, o, r0, r1, act_q8_1); break;
            case 8: down_rows<8>(w, row_bytes, n, a, o, r0, r1, act_q8_1); break;
        }
    }
}

}  // namespace basalt::kernels::cpu
