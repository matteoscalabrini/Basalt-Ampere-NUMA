// src/kernels/cpu/mxfp4_avx2_fast.inc - Packed int32-reduced single-pass AVX2 / AVX-VNNI MXFP4 fast kernels.
// Included by mxfp4_avx2.cpp (BASALT_MXFP4_VNNI 0) and mxfp4_avx2_vnni.cpp (BASALT_MXFP4_VNNI 1: vpdpbusd)
// immediately after mxfp4_avx2_rows.inc.
//
// Each 32-element block dot product + (-12 * sum(y)) is reduced exactly in int32 across packed tokens/rows before
// a single FP32 FMA per block, keeping 100% bitwise invariance across nt=1..32 and all row splits while cutting
// CVT/MUL/FMA ops up to 8x and fitting 4 simultaneous weight rows (or 2..4 8-token panels) with zero spills.

namespace basalt::kernels::cpu {
namespace {

constexpr int kMaxBlks = kMaxN / QK_MXFP4;
constexpr int kTokPrepCacheMax = 64;
constexpr int kWidePanels = 4;
constexpr int kWideMaxT = kWidePanels * kMaxT;  // 32 tokens per single weight stream

struct alignas(64) TokBufFast {
    __m256i y[kMaxT * kMaxBlks];
    Mxfp4FastBlkMeta meta[kMaxBlks];
    uint64_t tag = 0;
    int nt = 0;
    int nb = 0;
    bool act_q8_1 = false;
    const void* ptrs[kMaxT] = {};
};

struct TokPrepCache {
    uint64_t tag = 0;
    int nb = 0;
    bool act_q8_1 = false;
    int count = 0;
    const void* ptr[kTokPrepCacheMax] = {};
    float d[kTokPrepCacheMax][kMaxBlks];
    int32_t seed[kTokPrepCacheMax][kMaxBlks];
};

TokBufFast* tok_buf_fast_panel(int p) {
    alignas(64) static thread_local TokBufFast bufs[kWidePanels];
    return &bufs[p];
}

TokBufFast* tok_buf_fast() { return tok_buf_fast_panel(0); }

TokPrepCache* tok_prep_cache() {
    alignas(32) static thread_local TokPrepCache cache;
    return &cache;
}

inline bool fast_wide_t_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_MXFP4_WIDE_T");
        return !e || e[0] != '0';
    }();
    return on;
}

inline int fast_pf_mode() {
    static const int mode = [] {
        const char* e = std::getenv("BASALT_MXFP4_PF_MODE");
        if (!e || !e[0]) return 1;
        if (std::strcmp(e, "off") == 0 || std::strcmp(e, "0") == 0) return 0;
        if (std::strcmp(e, "nta") == 0 || std::strcmp(e, "2") == 0) return 2;
        if (std::strcmp(e, "t1") == 0 || std::strcmp(e, "3") == 0) return 3;
        return 1;
    }();
    return mode;
}

inline int fast_pf_ahead() {
    static const int ahead = [] {
        const char* e = std::getenv("BASALT_MXFP4_PF_AHEAD");
        if (!e || !e[0]) return kPrefetchAhead;
        const int v = std::atoi(e);
        if (v < 0) return 0;
        return v > 8192 ? 8192 : v;
    }();
    return ahead;
}

template <int PfMode>
BASALT_FORCE_INLINE void pf_fast_line(const void* p) {
    if constexpr (PfMode == 1) _mm_prefetch((const char*) p, _MM_HINT_T0);
    else if constexpr (PfMode == 2) _mm_prefetch((const char*) p, _MM_HINT_NTA);
    else if constexpr (PfMode == 3) _mm_prefetch((const char*) p, _MM_HINT_T1);
}

template <int NT, typename BlkT>
inline void prep_tokens_fast(const BlkT* const* y, int nb, TokBufFast* tb, uint64_t prep_tag, bool act_q8_1) {
    if (prep_tag != 0 && tb->tag == prep_tag && tb->nt == NT && tb->nb == nb && tb->act_q8_1 == act_q8_1) {
        bool same = true;
        for (int t = 0; t < NT; ++t) {
            if (tb->ptrs[t] != (const void*) y[t]) { same = false; break; }
        }
        if (same) return;
    }

    const bool use_tok_cache = (prep_tag != 0) && ((prep_tag & 1ull) == 0ull);
    int cslot[NT];
    bool chit[NT];
    TokPrepCache* pc = nullptr;
    if (use_tok_cache) {
        pc = tok_prep_cache();
        if (pc->tag != prep_tag || pc->nb != nb || pc->act_q8_1 != act_q8_1) {
            pc->tag = prep_tag;
            pc->nb = nb;
            pc->act_q8_1 = act_q8_1;
            pc->count = 0;
        }
        for (int t = 0; t < NT; ++t) {
            const void* p = (const void*) y[t];
            int found = -1;
            for (int c = 0; c < pc->count; ++c) {
                if (pc->ptr[c] == p) { found = c; break; }
            }
            if (found >= 0) {
                chit[t] = true;
                cslot[t] = found;
            } else {
                chit[t] = false;
                if (pc->count < kTokPrepCacheMax) {
                    const int s = pc->count++;
                    pc->ptr[s] = p;
                    cslot[t] = s;
                } else {
                    cslot[t] = -1;
                }
            }
        }
    } else {
        for (int t = 0; t < NT; ++t) { chit[t] = false; cslot[t] = -1; }
    }

    const __m256i bias12 = _mm256_set1_epi8(12);
#if BASALT_MXFP4_VNNI
    const __m256i zero = _mm256_setzero_si256();
#else
    const __m256i neg_ones = _mm256_set1_epi16(-1);
#endif
    for (int b = 0; b < nb; ++b) {
        __m256i* dy = tb->y + (size_t) b * NT;
        Mxfp4FastBlkMeta& m = tb->meta[b];
        for (int t = 0; t < NT; ++t) {
            const __m256i q = _mm256_loadu_si256((const __m256i*) y[t][b].qs);
            dy[t] = q;
            if (chit[t]) {
                const int s = cslot[t];
                m.d[t] = pc->d[s][b];
                m.seed[t] = pc->seed[s][b];
                continue;
            }
            const float dv = h2f(y[t][b].d);
            m.d[t] = dv;
#if BASALT_MXFP4_VNNI
            const __m256i s8 = _mm256_sub_epi32(zero, _mm256_dpbusd_avx_epi32(zero, bias12, q));
#else
            const __m256i s8 = _mm256_madd_epi16(_mm256_maddubs_epi16(bias12, q), neg_ones);
#endif
            const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s8), _mm256_extracti128_si256(s8, 1));
            const __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
            const __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(0, 1, 0, 1)));
            const int32_t sv = _mm_cvtsi128_si32(s1);
            m.seed[t] = sv;
            if (cslot[t] >= 0) {
                const int s = cslot[t];
                pc->d[s][b] = dv;
                pc->seed[s][b] = sv;
            }
        }
        for (int t = NT; t < 8; ++t) {
            m.d[t] = 0.0f;
            m.seed[t] = 0;
        }
    }

    tb->tag = prep_tag;
    tb->nt = NT;
    tb->nb = nb;
    tb->act_q8_1 = act_q8_1;
    for (int t = 0; t < NT; ++t) tb->ptrs[t] = (const void*) y[t];
}

BASALT_FORCE_INLINE __m256i hsum4_split(__m256i p0, __m256i p1, __m256i p2, __m256i p3) {
    const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
    const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3));
    return _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
}

BASALT_FORCE_INLINE __m128i hsum4_finish(__m256i q) {
    return _mm_add_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
}

BASALT_FORCE_INLINE __m256i hsum8_merge(__m256i q0, __m256i q1) {
    const __m256i lo = _mm256_permute2x128_si256(q0, q1, 0x20);
    const __m256i hi = _mm256_permute2x128_si256(q0, q1, 0x31);
    return _mm256_add_epi32(lo, hi);
}

template <int K>
BASALT_FORCE_INLINE __m256i dot_quad_split(__m256i wu, const __m256i* ty, __m256i aux) {
    static_assert(K >= 1 && K <= 4);
    const __m256i p0 = dot32_u8s8(wu, ty[0], aux);
    if constexpr (K == 1) {
        const __m256i t = _mm256_add_epi32(p0, _mm256_shuffle_epi32(p0, _MM_SHUFFLE(1, 0, 3, 2)));
        return _mm256_add_epi32(t, _mm256_shuffle_epi32(t, _MM_SHUFFLE(2, 3, 0, 1)));
    } else if constexpr (K == 2) {
        const __m256i p1 = dot32_u8s8(wu, ty[1], aux);
        const __m256i z = _mm256_setzero_si256();
        const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
        return _mm256_add_epi32(_mm256_unpacklo_epi64(s01, z), _mm256_unpackhi_epi64(s01, z));
    } else if constexpr (K == 3) {
        const __m256i p1 = dot32_u8s8(wu, ty[1], aux);
        const __m256i p2 = dot32_u8s8(wu, ty[2], aux);
        return hsum4_split(p0, p1, p2, _mm256_setzero_si256());
    } else {
        const __m256i p1 = dot32_u8s8(wu, ty[1], aux);
        const __m256i p2 = dot32_u8s8(wu, ty[2], aux);
        const __m256i p3 = dot32_u8s8(wu, ty[3], aux);
        return hsum4_split(p0, p1, p2, p3);
    }
}

template <int NT>
BASALT_FORCE_INLINE __m256i dot_oct_i32(__m256i wu, const __m256i* ty, __m256i aux) {
    static_assert(NT >= 5 && NT <= 8);
    return hsum8_merge(dot_quad_split<4>(wu, ty, aux), dot_quad_split<NT - 4>(wu, ty + 4, aux));
}

template <int R, int PfMode>
BASALT_NOINLINE void fast_dot_1tok_pf(const block_mxfp4* const* w, int nb, const __m256i* ty, const Mxfp4FastBlkMeta* tm,
                             float (*res)[kMaxT], int ahead) {
    static_assert(R == 1 || R == 2 || R == 4);
    const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if BASALT_MXFP4_VNNI
    const __m256i aux = _mm256_setzero_si256();
#else
    const __m256i aux = _mm256_set1_epi16(1);
#endif
    const block_mxfp4* wp0 = w[0];
    const block_mxfp4* wp1 = R >= 2 ? w[1] : nullptr;
    const block_mxfp4* wp2 = R >= 4 ? w[2] : nullptr;
    const block_mxfp4* wp3 = R >= 4 ? w[3] : nullptr;
    __m128 acc4 = _mm_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        if constexpr (PfMode != 0) {
            if ((b & 3) == 0) {
                pf_fast_line<PfMode>((const char*) wp0 + ahead);
                if constexpr (R >= 2) pf_fast_line<PfMode>((const char*) wp1 + ahead);
                if constexpr (R >= 4) {
                    pf_fast_line<PfMode>((const char*) wp2 + ahead);
                    pf_fast_line<PfMode>((const char*) wp3 + ahead);
                }
            }
        }
        const __m256i y = ty[b];
        const __m256i z = _mm256_setzero_si256();
        const __m256i p0 = dot32_u8s8(decode_blk(wp0, values, m4b, nibble), y, aux);
        const __m256i p1 = R >= 2 ? dot32_u8s8(decode_blk(wp1, values, m4b, nibble), y, aux) : z;
        const __m256i p2 = R >= 4 ? dot32_u8s8(decode_blk(wp2, values, m4b, nibble), y, aux) : z;
        const __m256i p3 = R >= 4 ? dot32_u8s8(decode_blk(wp3, values, m4b, nibble), y, aux) : z;
        const __m128i dots4 = _mm_add_epi32(hsum4_finish(hsum4_split(p0, p1, p2, p3)), _mm_set1_epi32(tm[b].seed[0]));
        const float s0 = kE8m0Lut.v[wp0->e];
        const float s1 = R >= 2 ? kE8m0Lut.v[wp1->e] : 0.0f;
        const float s2 = R >= 4 ? kE8m0Lut.v[wp2->e] : 0.0f;
        const float s3 = R >= 4 ? kE8m0Lut.v[wp3->e] : 0.0f;
        const __m128 sv4 = _mm_set_ps(s3, s2, s1, s0);
        const __m128 dv4 = _mm_broadcast_ss(&tm[b].d[0]);
        acc4 = _mm_fmadd_ps(_mm_mul_ps(dv4, sv4), _mm_cvtepi32_ps(dots4), acc4);
        ++wp0;
        if constexpr (R >= 2) ++wp1;
        if constexpr (R >= 4) { ++wp2; ++wp3; }
    }
    res[0][0] = _mm_cvtss_f32(acc4);
    if constexpr (R >= 2) res[1][0] = _mm_cvtss_f32(_mm_movehdup_ps(acc4));
    if constexpr (R >= 4) {
        const __m128 hi = _mm_movehl_ps(acc4, acc4);
        res[2][0] = _mm_cvtss_f32(hi);
        res[3][0] = _mm_cvtss_f32(_mm_movehdup_ps(hi));
    }
}

template <int R, int PfMode>
BASALT_NOINLINE void fast_dot_2tok_pf(const block_mxfp4* const* w, int nb, const __m256i* ty, const Mxfp4FastBlkMeta* tm,
                             float (*res)[kMaxT], int ahead) {
    static_assert(R == 1 || R == 2 || R == 4);
    const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if BASALT_MXFP4_VNNI
    const __m256i aux = _mm256_setzero_si256();
#else
    const __m256i aux = _mm256_set1_epi16(1);
#endif
    const block_mxfp4* wp0 = w[0];
    const block_mxfp4* wp1 = R >= 2 ? w[1] : nullptr;
    const block_mxfp4* wp2 = R >= 4 ? w[2] : nullptr;
    const block_mxfp4* wp3 = R >= 4 ? w[3] : nullptr;
    __m128 acc01 = _mm_setzero_ps(), acc23 = _mm_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        if constexpr (PfMode != 0) {
            if ((b & 3) == 0) {
                pf_fast_line<PfMode>((const char*) wp0 + ahead);
                if constexpr (R >= 2) pf_fast_line<PfMode>((const char*) wp1 + ahead);
                if constexpr (R >= 4) {
                    pf_fast_line<PfMode>((const char*) wp2 + ahead);
                    pf_fast_line<PfMode>((const char*) wp3 + ahead);
                }
            }
        }
        const __m256i y0 = ty[0], y1 = ty[1];
        const __m128 d01 = _mm_castpd_ps(_mm_movedup_pd(_mm_load_sd((const double*) tm[b].d)));
        const __m128i sd01 = _mm_castpd_si128(_mm_movedup_pd(_mm_load_sd((const double*) tm[b].seed)));
        {
            const __m256i wu0 = decode_blk(wp0, values, m4b, nibble);
            const __m256i p00 = dot32_u8s8(wu0, y0, aux), p01 = dot32_u8s8(wu0, y1, aux);
            if constexpr (R >= 2) {
                const __m256i wu1 = decode_blk(wp1, values, m4b, nibble);
                const __m256i p10 = dot32_u8s8(wu1, y0, aux), p11 = dot32_u8s8(wu1, y1, aux);
                const __m128i d4 = _mm_add_epi32(hsum4_finish(hsum4_split(p00, p01, p10, p11)), sd01);
                const __m128 sv01 = _mm_movelh_ps(_mm_broadcast_ss(&kE8m0Lut.v[wp0->e]),
                                                  _mm_broadcast_ss(&kE8m0Lut.v[wp1->e]));
                acc01 = _mm_fmadd_ps(_mm_mul_ps(d01, sv01), _mm_cvtepi32_ps(d4), acc01);
            } else {
                const __m256i z = _mm256_setzero_si256();
                const __m128i d4 = _mm_add_epi32(hsum4_finish(hsum4_split(p00, p01, z, z)), sd01);
                acc01 = _mm_fmadd_ps(_mm_mul_ps(d01, _mm_broadcast_ss(&kE8m0Lut.v[wp0->e])),
                                     _mm_cvtepi32_ps(d4), acc01);
            }
        }
        if constexpr (R >= 4) {
            const __m256i wu2 = decode_blk(wp2, values, m4b, nibble);
            const __m256i p20 = dot32_u8s8(wu2, y0, aux), p21 = dot32_u8s8(wu2, y1, aux);
            const __m256i wu3 = decode_blk(wp3, values, m4b, nibble);
            const __m256i p30 = dot32_u8s8(wu3, y0, aux), p31 = dot32_u8s8(wu3, y1, aux);
            const __m128i d4 = _mm_add_epi32(hsum4_finish(hsum4_split(p20, p21, p30, p31)), sd01);
            const __m128 sv23 = _mm_movelh_ps(_mm_broadcast_ss(&kE8m0Lut.v[wp2->e]),
                                              _mm_broadcast_ss(&kE8m0Lut.v[wp3->e]));
            acc23 = _mm_fmadd_ps(_mm_mul_ps(d01, sv23), _mm_cvtepi32_ps(d4), acc23);
        }
        ++wp0;
        if constexpr (R >= 2) ++wp1;
        if constexpr (R >= 4) { ++wp2; ++wp3; }
        ty += 2;
    }
    _mm_storel_pi((__m64*) res[0], acc01);
    if constexpr (R >= 2) _mm_storeh_pi((__m64*) res[1], acc01);
    if constexpr (R >= 4) {
        _mm_storel_pi((__m64*) res[2], acc23);
        _mm_storeh_pi((__m64*) res[3], acc23);
    }
}

template <int R, int NT, int PfMode>
BASALT_NOINLINE void fast_dot_3_4tok_pf(const block_mxfp4* const* w, int nb, const __m256i* ty, const Mxfp4FastBlkMeta* tm,
                               float (*res)[kMaxT], int ahead) {
    static_assert((R == 1 || R == 2 || R == 4) && (NT == 3 || NT == 4));
    const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if BASALT_MXFP4_VNNI
    const __m256i aux = _mm256_setzero_si256();
#else
    const __m256i aux = _mm256_set1_epi16(1);
#endif
    const block_mxfp4* wp0 = w[0];
    const block_mxfp4* wp1 = R >= 2 ? w[1] : nullptr;
    const block_mxfp4* wp2 = R >= 4 ? w[2] : nullptr;
    const block_mxfp4* wp3 = R >= 4 ? w[3] : nullptr;
    __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps(), a2 = _mm_setzero_ps(), a3 = _mm_setzero_ps();

    auto step_row = [&](const block_mxfp4* p, __m128 d4, __m128i sd4, __m128& acc) __attribute__((always_inline)) {
        const __m256i wu = decode_blk(p, values, m4b, nibble);
        const __m128i dots = _mm_add_epi32(hsum4_finish(dot_quad_split<NT>(wu, ty, aux)), sd4);
        const __m128 sv = _mm_broadcast_ss(&kE8m0Lut.v[p->e]);
        acc = _mm_fmadd_ps(_mm_mul_ps(d4, sv), _mm_cvtepi32_ps(dots), acc);
    };

    for (int b = 0; b < nb; ++b) {
        if constexpr (PfMode != 0) {
            if ((b & 3) == 0) {
                pf_fast_line<PfMode>((const char*) wp0 + ahead);
                if constexpr (R >= 2) pf_fast_line<PfMode>((const char*) wp1 + ahead);
                if constexpr (R >= 4) {
                    pf_fast_line<PfMode>((const char*) wp2 + ahead);
                    pf_fast_line<PfMode>((const char*) wp3 + ahead);
                }
            }
        }
        const __m128 d4 = _mm_load_ps(tm[b].d);
        const __m128i sd4 = _mm_load_si128((const __m128i*) tm[b].seed);
        step_row(wp0, d4, sd4, a0); ++wp0;
        if constexpr (R >= 2) { step_row(wp1, d4, sd4, a1); ++wp1; }
        if constexpr (R >= 4) {
            step_row(wp2, d4, sd4, a2); ++wp2;
            step_row(wp3, d4, sd4, a3); ++wp3;
        }
        ty += NT;
    }
    _mm_storeu_ps(res[0], a0);
    if constexpr (R >= 2) _mm_storeu_ps(res[1], a1);
    if constexpr (R >= 4) { _mm_storeu_ps(res[2], a2); _mm_storeu_ps(res[3], a3); }
}

template <int R, int NT, int PfMode>
BASALT_NOINLINE void fast_dot_5_8tok_pf(const block_mxfp4* const* w, int nb, const __m256i* ty, const Mxfp4FastBlkMeta* tm,
                               float (*res)[kMaxT], int ahead) {
    static_assert((R == 1 || R == 2 || R == 4) && (NT >= 5 && NT <= 8));
    const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if BASALT_MXFP4_VNNI
    const __m256i aux = _mm256_setzero_si256();
#else
    const __m256i aux = _mm256_set1_epi16(1);
#endif
    const block_mxfp4* wp0 = w[0];
    const block_mxfp4* wp1 = R >= 2 ? w[1] : nullptr;
    const block_mxfp4* wp2 = R >= 4 ? w[2] : nullptr;
    const block_mxfp4* wp3 = R >= 4 ? w[3] : nullptr;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();

    auto step_row = [&](const block_mxfp4* p, const Mxfp4FastBlkMeta& m, __m256& acc) __attribute__((always_inline)) {
        const __m256i wu = decode_blk(p, values, m4b, nibble);
        const __m256i dots = _mm256_add_epi32(dot_oct_i32<NT>(wu, ty, aux), _mm256_load_si256((const __m256i*) m.seed));
        const __m256 sv = _mm256_broadcast_ss(&kE8m0Lut.v[p->e]);
        acc = _mm256_fmadd_ps(_mm256_mul_ps(sv, _mm256_load_ps(m.d)), _mm256_cvtepi32_ps(dots), acc);
    };

    for (int b = 0; b < nb; ++b) {
        if constexpr (PfMode != 0) {
            if ((b & 3) == 0) {
                pf_fast_line<PfMode>((const char*) wp0 + ahead);
                if constexpr (R >= 2) pf_fast_line<PfMode>((const char*) wp1 + ahead);
                if constexpr (R >= 4) {
                    pf_fast_line<PfMode>((const char*) wp2 + ahead);
                    pf_fast_line<PfMode>((const char*) wp3 + ahead);
                }
            }
        }
        const Mxfp4FastBlkMeta& m = tm[b];
        step_row(wp0, m, a0); ++wp0;
        if constexpr (R >= 2) { step_row(wp1, m, a1); ++wp1; }
        if constexpr (R >= 4) {
            step_row(wp2, m, a2); ++wp2;
            step_row(wp3, m, a3); ++wp3;
        }
        ty += NT;
    }
    _mm256_storeu_ps(res[0], a0);
    if constexpr (R >= 2) _mm256_storeu_ps(res[1], a1);
    if constexpr (R >= 4) { _mm256_storeu_ps(res[2], a2); _mm256_storeu_ps(res[3], a3); }
}

template <int R, int NT, int PfMode>
inline void fast_dot_rows_pf(const block_mxfp4* const* w, int nb, const __m256i* ty, const Mxfp4FastBlkMeta* tm,
                             float (*res)[kMaxT], int ahead) {
    if constexpr (NT == 1) fast_dot_1tok_pf<R, PfMode>(w, nb, ty, tm, res, ahead);
    else if constexpr (NT == 2) fast_dot_2tok_pf<R, PfMode>(w, nb, ty, tm, res, ahead);
    else if constexpr (NT <= 4) fast_dot_3_4tok_pf<R, NT, PfMode>(w, nb, ty, tm, res, ahead);
    else fast_dot_5_8tok_pf<R, NT, PfMode>(w, nb, ty, tm, res, ahead);
}

template <int R, int NT>
inline void fast_dot_rows(const block_mxfp4* const* w, int nb, const __m256i* ty, const Mxfp4FastBlkMeta* tm,
                          float (*res)[kMaxT], int pf_mode, int ahead) {
    if (pf_mode == 1) [[likely]] fast_dot_rows_pf<R, NT, 1>(w, nb, ty, tm, res, ahead);
    else if (pf_mode == 0) fast_dot_rows_pf<R, NT, 0>(w, nb, ty, tm, res, 0);
    else if (pf_mode == 2) fast_dot_rows_pf<R, NT, 2>(w, nb, ty, tm, res, ahead);
    else fast_dot_rows_pf<R, NT, 3>(w, nb, ty, tm, res, ahead);
}

template <int NP, int LastK, int PfMode>
BASALT_NOINLINE void fast_dot_1row_wide_impl(const block_mxfp4* wp, int nb, const Mxfp4FastPanelView* panels, float* out,
                                    int ahead) {
    static_assert(NP >= 2 && NP <= 4 && LastK >= 1 && LastK <= 8);
    const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if BASALT_MXFP4_VNNI
    const __m256i aux = _mm256_setzero_si256();
#else
    const __m256i aux = _mm256_set1_epi16(1);
#endif
    const __m256i* ty0 = (const __m256i*) panels[0].y;
    const __m256i* ty1 = (const __m256i*) panels[1].y;
    const __m256i* ty2 = NP >= 3 ? (const __m256i*) panels[2].y : nullptr;
    const __m256i* ty3 = NP >= 4 ? (const __m256i*) panels[3].y : nullptr;
    const Mxfp4FastBlkMeta* tm0 = panels[0].meta;
    const Mxfp4FastBlkMeta* tm1 = panels[1].meta;
    const Mxfp4FastBlkMeta* tm2 = NP >= 3 ? panels[2].meta : nullptr;
    const Mxfp4FastBlkMeta* tm3 = NP >= 4 ? panels[3].meta : nullptr;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();

    auto step_full = [&](__m256i wu, __m256 sv, const __m256i* ty, const Mxfp4FastBlkMeta& m, __m256& acc) __attribute__((always_inline)) {
        const __m256i dots = _mm256_add_epi32(dot_oct_i32<8>(wu, ty, aux), _mm256_load_si256((const __m256i*) m.seed));
        acc = _mm256_fmadd_ps(_mm256_mul_ps(sv, _mm256_load_ps(m.d)), _mm256_cvtepi32_ps(dots), acc);
    };
    auto step_tail = [&](__m256i wu, __m256 sv, const __m256i* ty, const Mxfp4FastBlkMeta& m, __m256& acc) __attribute__((always_inline)) {
        if constexpr (LastK >= 5) {
            const __m256i dots =
                _mm256_add_epi32(dot_oct_i32<LastK>(wu, ty, aux), _mm256_load_si256((const __m256i*) m.seed));
            acc = _mm256_fmadd_ps(_mm256_mul_ps(sv, _mm256_load_ps(m.d)), _mm256_cvtepi32_ps(dots), acc);
        } else {
            const __m128i d4 = _mm_add_epi32(hsum4_finish(dot_quad_split<LastK>(wu, ty, aux)),
                                             _mm_load_si128((const __m128i*) m.seed));
            const __m128 lo = _mm_fmadd_ps(_mm_mul_ps(_mm256_castps256_ps128(sv), _mm_load_ps(m.d)),
                                           _mm_cvtepi32_ps(d4), _mm256_castps256_ps128(acc));
            acc = _mm256_castps128_ps256(lo);
        }
    };

    for (int b = 0; b < nb; ++b) {
        if constexpr (PfMode != 0) {
            if ((b & 3) == 0) pf_fast_line<PfMode>((const char*) wp + ahead);
        }
        const __m256i wu = decode_blk(wp, values, m4b, nibble);
        const __m256 sv = _mm256_broadcast_ss(&kE8m0Lut.v[wp->e]);
        ++wp;
        step_full(wu, sv, ty0, tm0[b], a0); ty0 += 8;
        if constexpr (NP == 2) {
            step_tail(wu, sv, ty1, tm1[b], a1); ty1 += LastK;
        } else if constexpr (NP == 3) {
            step_full(wu, sv, ty1, tm1[b], a1); ty1 += 8;
            step_tail(wu, sv, ty2, tm2[b], a2); ty2 += LastK;
        } else {
            step_full(wu, sv, ty1, tm1[b], a1); ty1 += 8;
            step_full(wu, sv, ty2, tm2[b], a2); ty2 += 8;
            step_tail(wu, sv, ty3, tm3[b], a3); ty3 += LastK;
        }
    }
    _mm256_storeu_ps(out, a0);
    if constexpr (NP == 2) {
        _mm256_storeu_ps(out + 8, a1);
    } else if constexpr (NP == 3) {
        _mm256_storeu_ps(out + 8, a1);
        _mm256_storeu_ps(out + 16, a2);
    } else {
        _mm256_storeu_ps(out + 8, a1);
        _mm256_storeu_ps(out + 16, a2);
        _mm256_storeu_ps(out + 24, a3);
    }
}

template <int LastK, int PfMode>
BASALT_NOINLINE void fast_dot_2row_wide2_impl(const block_mxfp4* wp0, const block_mxfp4* wp1, int nb,
                                     const Mxfp4FastPanelView* panels, float (*out)[kWideMaxT], int ahead) {
    static_assert(LastK >= 1 && LastK <= 8);
    const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if BASALT_MXFP4_VNNI
    const __m256i aux = _mm256_setzero_si256();
#else
    const __m256i aux = _mm256_set1_epi16(1);
#endif
    const __m256i* ty0 = (const __m256i*) panels[0].y;
    const __m256i* ty1 = (const __m256i*) panels[1].y;
    const Mxfp4FastBlkMeta* tm0 = panels[0].meta;
    const Mxfp4FastBlkMeta* tm1 = panels[1].meta;
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();

    auto step_pair = [&](const block_mxfp4* wp, const Mxfp4FastBlkMeta& m0, const Mxfp4FastBlkMeta& m1,
                         __m256& p0, __m256& p1) __attribute__((always_inline)) {
        const __m256i wu = decode_blk(wp, values, m4b, nibble);
        const __m256 sv = _mm256_broadcast_ss(&kE8m0Lut.v[wp->e]);
        const __m256i d0 = _mm256_add_epi32(dot_oct_i32<8>(wu, ty0, aux), _mm256_load_si256((const __m256i*) m0.seed));
        p0 = _mm256_fmadd_ps(_mm256_mul_ps(sv, _mm256_load_ps(m0.d)), _mm256_cvtepi32_ps(d0), p0);
        if constexpr (LastK >= 5) {
            const __m256i d1 =
                _mm256_add_epi32(dot_oct_i32<LastK>(wu, ty1, aux), _mm256_load_si256((const __m256i*) m1.seed));
            p1 = _mm256_fmadd_ps(_mm256_mul_ps(sv, _mm256_load_ps(m1.d)), _mm256_cvtepi32_ps(d1), p1);
        } else {
            const __m128i d4 = _mm_add_epi32(hsum4_finish(dot_quad_split<LastK>(wu, ty1, aux)),
                                             _mm_load_si128((const __m128i*) m1.seed));
            const __m128 lo = _mm_fmadd_ps(_mm_mul_ps(_mm256_castps256_ps128(sv), _mm_load_ps(m1.d)),
                                           _mm_cvtepi32_ps(d4), _mm256_castps256_ps128(p1));
            p1 = _mm256_castps128_ps256(lo);
        }
    };

    for (int b = 0; b < nb; ++b) {
        if constexpr (PfMode != 0) {
            if ((b & 3) == 0) {
                pf_fast_line<PfMode>((const char*) wp0 + ahead);
                pf_fast_line<PfMode>((const char*) wp1 + ahead);
            }
        }
        const Mxfp4FastBlkMeta& m0 = tm0[b];
        const Mxfp4FastBlkMeta& m1 = tm1[b];
        step_pair(wp0, m0, m1, a00, a01); ++wp0;
        step_pair(wp1, m0, m1, a10, a11); ++wp1;
        ty0 += 8; ty1 += LastK;
    }
    _mm256_storeu_ps(out[0], a00);
    _mm256_storeu_ps(out[0] + 8, a01);
    _mm256_storeu_ps(out[1], a10);
    _mm256_storeu_ps(out[1] + 8, a11);
}

template <int NP, int PfMode>
inline void fast_dot_1row_wide_np(const block_mxfp4* wp, int nb, int last_k, const Mxfp4FastPanelView* panels,
                                  float* out, int ahead) {
    switch (last_k) {
        case 1: fast_dot_1row_wide_impl<NP, 1, PfMode>(wp, nb, panels, out, ahead); break;
        case 2: fast_dot_1row_wide_impl<NP, 2, PfMode>(wp, nb, panels, out, ahead); break;
        case 3: fast_dot_1row_wide_impl<NP, 3, PfMode>(wp, nb, panels, out, ahead); break;
        case 4: fast_dot_1row_wide_impl<NP, 4, PfMode>(wp, nb, panels, out, ahead); break;
        case 5: fast_dot_1row_wide_impl<NP, 5, PfMode>(wp, nb, panels, out, ahead); break;
        case 6: fast_dot_1row_wide_impl<NP, 6, PfMode>(wp, nb, panels, out, ahead); break;
        case 7: fast_dot_1row_wide_impl<NP, 7, PfMode>(wp, nb, panels, out, ahead); break;
        default: fast_dot_1row_wide_impl<NP, 8, PfMode>(wp, nb, panels, out, ahead); break;
    }
}

template <int PfMode>
inline void fast_dot_rows_wide_pf(const block_mxfp4* const* w, int R, int nb, int np, int last_k,
                                  const Mxfp4FastPanelView* panels, float (*res)[kWideMaxT], int ahead) {
    if (np == 2 && (R == 2 || R == 4)) {
        for (int k = 0; k < R; k += 2) {
            switch (last_k) {
                case 1: fast_dot_2row_wide2_impl<1, PfMode>(w[k], w[k + 1], nb, panels, res + k, ahead); break;
                case 2: fast_dot_2row_wide2_impl<2, PfMode>(w[k], w[k + 1], nb, panels, res + k, ahead); break;
                case 3: fast_dot_2row_wide2_impl<3, PfMode>(w[k], w[k + 1], nb, panels, res + k, ahead); break;
                case 4: fast_dot_2row_wide2_impl<4, PfMode>(w[k], w[k + 1], nb, panels, res + k, ahead); break;
                case 5: fast_dot_2row_wide2_impl<5, PfMode>(w[k], w[k + 1], nb, panels, res + k, ahead); break;
                case 6: fast_dot_2row_wide2_impl<6, PfMode>(w[k], w[k + 1], nb, panels, res + k, ahead); break;
                case 7: fast_dot_2row_wide2_impl<7, PfMode>(w[k], w[k + 1], nb, panels, res + k, ahead); break;
                default: fast_dot_2row_wide2_impl<8, PfMode>(w[k], w[k + 1], nb, panels, res + k, ahead); break;
            }
        }
        return;
    }
    for (int k = 0; k < R; ++k) {
        if (np == 2) fast_dot_1row_wide_np<2, PfMode>(w[k], nb, last_k, panels, res[k], ahead);
        else if (np == 3) fast_dot_1row_wide_np<3, PfMode>(w[k], nb, last_k, panels, res[k], ahead);
        else fast_dot_1row_wide_np<4, PfMode>(w[k], nb, last_k, panels, res[k], ahead);
    }
}

inline void fast_dot_rows_wide(const block_mxfp4* const* w, int R, int nb, int nt, const Mxfp4FastPanelView* panels,
                               float (*res)[kWideMaxT], int pf_mode, int ahead) {
    const int np = (nt + kMaxT - 1) / kMaxT;
    const int last_k = nt - (np - 1) * kMaxT;
    if (pf_mode == 1) [[likely]] fast_dot_rows_wide_pf<1>(w, R, nb, np, last_k, panels, res, ahead);
    else if (pf_mode == 0) fast_dot_rows_wide_pf<0>(w, R, nb, np, last_k, panels, res, 0);
    else if (pf_mode == 2) fast_dot_rows_wide_pf<2>(w, R, nb, np, last_k, panels, res, ahead);
    else fast_dot_rows_wide_pf<3>(w, R, nb, np, last_k, panels, res, ahead);
}

inline void prep_panel_dyn(int kp, const void* const* act, int nb, TokBufFast* tb, uint64_t prep_tag, bool act_q8_1) {
    auto go = [&](auto tag_type) {
        using BlkT = decltype(tag_type);
        const BlkT* y[kMaxT];
        for (int t = 0; t < kp; ++t) y[t] = (const BlkT*) act[t];
        switch (kp) {
            case 1: prep_tokens_fast<1>(y, nb, tb, prep_tag, act_q8_1); break;
            case 2: prep_tokens_fast<2>(y, nb, tb, prep_tag, act_q8_1); break;
            case 3: prep_tokens_fast<3>(y, nb, tb, prep_tag, act_q8_1); break;
            case 4: prep_tokens_fast<4>(y, nb, tb, prep_tag, act_q8_1); break;
            case 5: prep_tokens_fast<5>(y, nb, tb, prep_tag, act_q8_1); break;
            case 6: prep_tokens_fast<6>(y, nb, tb, prep_tag, act_q8_1); break;
            case 7: prep_tokens_fast<7>(y, nb, tb, prep_tag, act_q8_1); break;
            default: prep_tokens_fast<8>(y, nb, tb, prep_tag, act_q8_1); break;
        }
    };
    if (act_q8_1) go(CpuQ81Blk{});
    else go(block_q8_0{});
}

void gu_rows_fast_wide(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1, bool act_q8_1,
                       uint64_t prep_tag) {
    const int nb = n / QK_MXFP4;
    const int np = (nt + kMaxT - 1) / kMaxT;
    Mxfp4FastPanelView panels[kWidePanels];
    for (int p = 0; p < np; ++p) {
        const int t0 = p * kMaxT;
        const int kp = (nt - t0 < kMaxT) ? (nt - t0) : kMaxT;
        TokBufFast* tb = tok_buf_fast_panel(p);
        prep_panel_dyn(kp, act + t0, nb, tb, prep_tag, act_q8_1);
        panels[p] = {tb->y, tb->meta, kp};
    }
    const int pf_mode = fast_pf_mode(), ahead = fast_pf_ahead();
    int r = r0;
    float res4[4][kWideMaxT];
    for (; r + 2 <= r1; r += 2) {
        const block_mxfp4* w4[4] = {
            (const block_mxfp4*) (blob + (size_t) r * gu_row),
            (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row),
            (const block_mxfp4*) (blob + (size_t) (r + 1) * gu_row),
            (const block_mxfp4*) (blob + up_off + (size_t) (r + 1) * gu_row),
        };
        fast_dot_rows_wide(w4, 4, nb, nt, panels, res4, pf_mode, ahead);
        for (int t = 0; t < nt; ++t) {
            ff[t][r] = swiglu(glu, res4[0][t], res4[1][t]);
            ff[t][r + 1] = swiglu(glu, res4[2][t], res4[3][t]);
        }
    }
    if (r < r1) {
        float res2[2][kWideMaxT];
        const block_mxfp4* w2[2] = {
            (const block_mxfp4*) (blob + (size_t) r * gu_row),
            (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row),
        };
        fast_dot_rows_wide(w2, 2, nb, nt, panels, res2, pf_mode, ahead);
        for (int t = 0; t < nt; ++t) ff[t][r] = swiglu(glu, res2[0][t], res2[1][t]);
    }
}

template <int NT>
void down_rows_fast_view(const uint8_t* w0, size_t row_bytes, int nb, const __m256i* ty, const Mxfp4FastBlkMeta* tm,
                         float* const* out, int r0, int r1, int pf_mode, int ahead) {
    int r = r0;
    float res4[4][kMaxT];
    for (; r + 4 <= r1; r += 4) {
        const block_mxfp4* w4[4] = {
            (const block_mxfp4*) (w0 + (size_t) r * row_bytes),
            (const block_mxfp4*) (w0 + (size_t) (r + 1) * row_bytes),
            (const block_mxfp4*) (w0 + (size_t) (r + 2) * row_bytes),
            (const block_mxfp4*) (w0 + (size_t) (r + 3) * row_bytes),
        };
        fast_dot_rows<4, NT>(w4, nb, ty, tm, res4, pf_mode, ahead);
        for (int t = 0; t < NT; ++t) {
            out[t][r] = res4[0][t]; out[t][r + 1] = res4[1][t];
            out[t][r + 2] = res4[2][t]; out[t][r + 3] = res4[3][t];
        }
    }
    if (r + 2 <= r1) {
        float res2[2][kMaxT];
        const block_mxfp4* w2[2] = {
            (const block_mxfp4*) (w0 + (size_t) r * row_bytes),
            (const block_mxfp4*) (w0 + (size_t) (r + 1) * row_bytes),
        };
        fast_dot_rows<2, NT>(w2, nb, ty, tm, res2, pf_mode, ahead);
        for (int t = 0; t < NT; ++t) { out[t][r] = res2[0][t]; out[t][r + 1] = res2[1][t]; }
        r += 2;
    }
    if (r < r1) {
        float res1[1][kMaxT];
        const block_mxfp4* w1[1] = {(const block_mxfp4*) (w0 + (size_t) r * row_bytes)};
        fast_dot_rows<1, NT>(w1, nb, ty, tm, res1, pf_mode, ahead);
        for (int t = 0; t < NT; ++t) out[t][r] = res1[0][t];
    }
}

void down_rows_fast_wide_view(const uint8_t* w0, size_t row_bytes, int nb, const Mxfp4FastPanelView* panels, int nt,
                              float* const* out, int r0, int r1, int pf_mode, int ahead) {
    int r = r0;
    float res4[4][kWideMaxT];
    for (; r + 4 <= r1; r += 4) {
        const block_mxfp4* w4[4] = {
            (const block_mxfp4*) (w0 + (size_t) r * row_bytes),
            (const block_mxfp4*) (w0 + (size_t) (r + 1) * row_bytes),
            (const block_mxfp4*) (w0 + (size_t) (r + 2) * row_bytes),
            (const block_mxfp4*) (w0 + (size_t) (r + 3) * row_bytes),
        };
        fast_dot_rows_wide(w4, 4, nb, nt, panels, res4, pf_mode, ahead);
        for (int t = 0; t < nt; ++t) {
            out[t][r] = res4[0][t]; out[t][r + 1] = res4[1][t];
            out[t][r + 2] = res4[2][t]; out[t][r + 3] = res4[3][t];
        }
    }
    if (r + 2 <= r1) {
        float res2[2][kWideMaxT];
        const block_mxfp4* w2[2] = {
            (const block_mxfp4*) (w0 + (size_t) r * row_bytes),
            (const block_mxfp4*) (w0 + (size_t) (r + 1) * row_bytes),
        };
        fast_dot_rows_wide(w2, 2, nb, nt, panels, res2, pf_mode, ahead);
        for (int t = 0; t < nt; ++t) { out[t][r] = res2[0][t]; out[t][r + 1] = res2[1][t]; }
        r += 2;
    }
    if (r < r1) {
        float res1[1][kWideMaxT];
        const block_mxfp4* w1[1] = {(const block_mxfp4*) (w0 + (size_t) r * row_bytes)};
        fast_dot_rows_wide(w1, 1, nb, nt, panels, res1, pf_mode, ahead);
        for (int t = 0; t < nt; ++t) out[t][r] = res1[0][t];
    }
}

void down_rows_fast_wide(const uint8_t* w0, size_t row_bytes, int n, const void* const* act, int nt,
                         float* const* out, int r0, int r1, bool act_q8_1, uint64_t prep_tag) {
    const int nb = n / QK_MXFP4;
    const int np = (nt + kMaxT - 1) / kMaxT;
    Mxfp4FastPanelView panels[kWidePanels];
    for (int p = 0; p < np; ++p) {
        const int t0 = p * kMaxT;
        const int kp = (nt - t0 < kMaxT) ? (nt - t0) : kMaxT;
        TokBufFast* tb = tok_buf_fast_panel(p);
        prep_panel_dyn(kp, act + t0, nb, tb, prep_tag, act_q8_1);
        panels[p] = {tb->y, tb->meta, kp};
    }
    down_rows_fast_wide_view(w0, row_bytes, nb, panels, nt, out, r0, r1, fast_pf_mode(), fast_pf_ahead());
}

template <int NT>
void gu_rows_fast(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu, const void* const* act,
                  float* const* ff, int r0, int r1, bool act_q8_1, uint64_t prep_tag) {
    const int nb = n / QK_MXFP4;
    TokBufFast* tb = tok_buf_fast();
    if (act_q8_1) {
        const CpuQ81Blk* y[NT];
        for (int t = 0; t < NT; ++t) y[t] = (const CpuQ81Blk*) act[t];
        prep_tokens_fast<NT>(y, nb, tb, prep_tag, true);
    } else {
        const block_q8_0* y[NT];
        for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
        prep_tokens_fast<NT>(y, nb, tb, prep_tag, false);
    }
    const int pf_mode = fast_pf_mode(), ahead = fast_pf_ahead();
    int r = r0;
    float res4[4][kMaxT];
    for (; r + 2 <= r1; r += 2) {
        const block_mxfp4* w4[4] = {
            (const block_mxfp4*) (blob + (size_t) r * gu_row),
            (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row),
            (const block_mxfp4*) (blob + (size_t) (r + 1) * gu_row),
            (const block_mxfp4*) (blob + up_off + (size_t) (r + 1) * gu_row),
        };
        fast_dot_rows<4, NT>(w4, nb, tb->y, tb->meta, res4, pf_mode, ahead);
        for (int t = 0; t < NT; ++t) {
            ff[t][r] = swiglu(glu, res4[0][t], res4[1][t]);
            ff[t][r + 1] = swiglu(glu, res4[2][t], res4[3][t]);
        }
    }
    if (r < r1) {
        float res2[2][kMaxT];
        const block_mxfp4* w2[2] = {
            (const block_mxfp4*) (blob + (size_t) r * gu_row),
            (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row),
        };
        fast_dot_rows<2, NT>(w2, nb, tb->y, tb->meta, res2, pf_mode, ahead);
        for (int t = 0; t < NT; ++t) ff[t][r] = swiglu(glu, res2[0][t], res2[1][t]);
    }
}

template <int NT>
void down_rows_fast(const uint8_t* w0, size_t row_bytes, int n, const void* const* act, float* const* out, int r0,
                    int r1, bool act_q8_1, uint64_t prep_tag) {
    const int nb = n / QK_MXFP4;
    TokBufFast* tb = tok_buf_fast();
    if (act_q8_1) {
        const CpuQ81Blk* y[NT];
        for (int t = 0; t < NT; ++t) y[t] = (const CpuQ81Blk*) act[t];
        prep_tokens_fast<NT>(y, nb, tb, prep_tag, true);
    } else {
        const block_q8_0* y[NT];
        for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
        prep_tokens_fast<NT>(y, nb, tb, prep_tag, false);
    }
    down_rows_fast_view<NT>(w0, row_bytes, nb, tb->y, tb->meta, out, r0, r1, fast_pf_mode(), fast_pf_ahead());
}

}  // namespace

void BASALT_MXFP4_EXPORT(mxfp4_256_gu_rows_fast)(const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                                                 const SwiGlu& glu, const void* const* act, int nt, float* const* ff,
                                                 int r0, int r1, bool act_q8_1, uint64_t prep_tag) {
    if (nt <= 0 || r0 >= r1) return;
    if (nt > kMaxT && fast_wide_t_enabled()) {
        for (int t0 = 0; t0 < nt; t0 += kWideMaxT) {
            const int k = nt - t0 < kWideMaxT ? nt - t0 : kWideMaxT;
            if (k > kMaxT) {
                gu_rows_fast_wide(blob, gu_row, up_off, n, glu, act + t0, k, ff + t0, r0, r1, act_q8_1, prep_tag);
            } else {
                const void* const* a = act + t0;
                float* const* o = ff + t0;
                switch (k) {
                    case 1: gu_rows_fast<1>(blob, gu_row, up_off, n, glu, a, o, r0, r1, act_q8_1, prep_tag); break;
                    case 2: gu_rows_fast<2>(blob, gu_row, up_off, n, glu, a, o, r0, r1, act_q8_1, prep_tag); break;
                    case 3: gu_rows_fast<3>(blob, gu_row, up_off, n, glu, a, o, r0, r1, act_q8_1, prep_tag); break;
                    case 4: gu_rows_fast<4>(blob, gu_row, up_off, n, glu, a, o, r0, r1, act_q8_1, prep_tag); break;
                    case 5: gu_rows_fast<5>(blob, gu_row, up_off, n, glu, a, o, r0, r1, act_q8_1, prep_tag); break;
                    case 6: gu_rows_fast<6>(blob, gu_row, up_off, n, glu, a, o, r0, r1, act_q8_1, prep_tag); break;
                    case 7: gu_rows_fast<7>(blob, gu_row, up_off, n, glu, a, o, r0, r1, act_q8_1, prep_tag); break;
                    case 8: gu_rows_fast<8>(blob, gu_row, up_off, n, glu, a, o, r0, r1, act_q8_1, prep_tag); break;
                }
            }
        }
        return;
    }
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = ff + t0;
        switch (k) {
            case 1: gu_rows_fast<1>(blob, gu_row, up_off, n, glu, a, o, r0, r1, act_q8_1, prep_tag); break;
            case 2: gu_rows_fast<2>(blob, gu_row, up_off, n, glu, a, o, r0, r1, act_q8_1, prep_tag); break;
            case 3: gu_rows_fast<3>(blob, gu_row, up_off, n, glu, a, o, r0, r1, act_q8_1, prep_tag); break;
            case 4: gu_rows_fast<4>(blob, gu_row, up_off, n, glu, a, o, r0, r1, act_q8_1, prep_tag); break;
            case 5: gu_rows_fast<5>(blob, gu_row, up_off, n, glu, a, o, r0, r1, act_q8_1, prep_tag); break;
            case 6: gu_rows_fast<6>(blob, gu_row, up_off, n, glu, a, o, r0, r1, act_q8_1, prep_tag); break;
            case 7: gu_rows_fast<7>(blob, gu_row, up_off, n, glu, a, o, r0, r1, act_q8_1, prep_tag); break;
            case 8: gu_rows_fast<8>(blob, gu_row, up_off, n, glu, a, o, r0, r1, act_q8_1, prep_tag); break;
        }
    }
}

void BASALT_MXFP4_EXPORT(mxfp4_256_down_rows_fast)(const uint8_t* w, size_t row_bytes, int n, const void* const* act,
                                                   int nt, float* const* out, int r0, int r1, bool act_q8_1,
                                                   uint64_t prep_tag) {
    if (nt <= 0 || r0 >= r1) return;
    if (nt > kMaxT && fast_wide_t_enabled()) {
        for (int t0 = 0; t0 < nt; t0 += kWideMaxT) {
            const int k = nt - t0 < kWideMaxT ? nt - t0 : kWideMaxT;
            if (k > kMaxT) {
                down_rows_fast_wide(w, row_bytes, n, act + t0, k, out + t0, r0, r1, act_q8_1, prep_tag);
            } else {
                const void* const* a = act + t0;
                float* const* o = out + t0;
                switch (k) {
                    case 1: down_rows_fast<1>(w, row_bytes, n, a, o, r0, r1, act_q8_1, prep_tag); break;
                    case 2: down_rows_fast<2>(w, row_bytes, n, a, o, r0, r1, act_q8_1, prep_tag); break;
                    case 3: down_rows_fast<3>(w, row_bytes, n, a, o, r0, r1, act_q8_1, prep_tag); break;
                    case 4: down_rows_fast<4>(w, row_bytes, n, a, o, r0, r1, act_q8_1, prep_tag); break;
                    case 5: down_rows_fast<5>(w, row_bytes, n, a, o, r0, r1, act_q8_1, prep_tag); break;
                    case 6: down_rows_fast<6>(w, row_bytes, n, a, o, r0, r1, act_q8_1, prep_tag); break;
                    case 7: down_rows_fast<7>(w, row_bytes, n, a, o, r0, r1, act_q8_1, prep_tag); break;
                    case 8: down_rows_fast<8>(w, row_bytes, n, a, o, r0, r1, act_q8_1, prep_tag); break;
                }
            }
        }
        return;
    }
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        switch (k) {
            case 1: down_rows_fast<1>(w, row_bytes, n, a, o, r0, r1, act_q8_1, prep_tag); break;
            case 2: down_rows_fast<2>(w, row_bytes, n, a, o, r0, r1, act_q8_1, prep_tag); break;
            case 3: down_rows_fast<3>(w, row_bytes, n, a, o, r0, r1, act_q8_1, prep_tag); break;
            case 4: down_rows_fast<4>(w, row_bytes, n, a, o, r0, r1, act_q8_1, prep_tag); break;
            case 5: down_rows_fast<5>(w, row_bytes, n, a, o, r0, r1, act_q8_1, prep_tag); break;
            case 6: down_rows_fast<6>(w, row_bytes, n, a, o, r0, r1, act_q8_1, prep_tag); break;
            case 7: down_rows_fast<7>(w, row_bytes, n, a, o, r0, r1, act_q8_1, prep_tag); break;
            case 8: down_rows_fast<8>(w, row_bytes, n, a, o, r0, r1, act_q8_1, prep_tag); break;
        }
    }
}

void BASALT_MXFP4_EXPORT(mxfp4_256_down_rows_fast_prepped)(const uint8_t* w, size_t row_bytes, int n,
                                                           const Mxfp4FastPanelView* panels, int n_panels, int total_nt,
                                                           float* const* out, int r0, int r1) {
    if (total_nt <= 0 || n_panels <= 0 || r0 >= r1) return;
    const int nb = n / QK_MXFP4;
    const int pf_mode = fast_pf_mode(), ahead = fast_pf_ahead();
    if (n_panels == 1) {
        const __m256i* ty = (const __m256i*) panels[0].y;
        const Mxfp4FastBlkMeta* tm = panels[0].meta;
        switch (panels[0].nt) {
            case 1: down_rows_fast_view<1>(w, row_bytes, nb, ty, tm, out, r0, r1, pf_mode, ahead); break;
            case 2: down_rows_fast_view<2>(w, row_bytes, nb, ty, tm, out, r0, r1, pf_mode, ahead); break;
            case 3: down_rows_fast_view<3>(w, row_bytes, nb, ty, tm, out, r0, r1, pf_mode, ahead); break;
            case 4: down_rows_fast_view<4>(w, row_bytes, nb, ty, tm, out, r0, r1, pf_mode, ahead); break;
            case 5: down_rows_fast_view<5>(w, row_bytes, nb, ty, tm, out, r0, r1, pf_mode, ahead); break;
            case 6: down_rows_fast_view<6>(w, row_bytes, nb, ty, tm, out, r0, r1, pf_mode, ahead); break;
            case 7: down_rows_fast_view<7>(w, row_bytes, nb, ty, tm, out, r0, r1, pf_mode, ahead); break;
            default: down_rows_fast_view<8>(w, row_bytes, nb, ty, tm, out, r0, r1, pf_mode, ahead); break;
        }
        return;
    }
    down_rows_fast_wide_view(w, row_bytes, nb, panels, total_nt, out, r0, r1, pf_mode, ahead);
}

}  // namespace basalt::kernels::cpu
