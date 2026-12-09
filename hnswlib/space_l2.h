#pragma once
#include "hnswlib.h"

namespace hnswlib {

static float
L2Sqr(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
    float *pVect1 = (float *) pVect1v;
    float *pVect2 = (float *) pVect2v;
    size_t qty = *((size_t *) qty_ptr);

    float res = 0;
    for (size_t i = 0; i < qty; i++) {
        float t = *pVect1 - *pVect2;
        pVect1++;
        pVect2++;
        res += t * t;
    }
    return (res);
}

#if defined(HNSWLIB_AVX512_FUNCS)

// Favor using AVX512 if available.
HNSWLIB_TARGET_AVX512
static float
L2SqrSIMD16ExtAVX512(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
    float *pVect1 = (float *) pVect1v;
    float *pVect2 = (float *) pVect2v;
    size_t qty = *((size_t *) qty_ptr);
    float PORTABLE_ALIGN64 TmpRes[16];
    size_t qty16 = qty >> 4;

    const float *pEnd1 = pVect1 + (qty16 << 4);

    __m512 diff, v1, v2;
    __m512 sum = _mm512_set1_ps(0);

    while (pVect1 < pEnd1) {
        v1 = _mm512_loadu_ps(pVect1);
        pVect1 += 16;
        v2 = _mm512_loadu_ps(pVect2);
        pVect2 += 16;
        diff = _mm512_sub_ps(v1, v2);
        // sum = _mm512_fmadd_ps(diff, diff, sum);
        sum = _mm512_add_ps(sum, _mm512_mul_ps(diff, diff));
    }

    _mm512_store_ps(TmpRes, sum);
    float res = TmpRes[0] + TmpRes[1] + TmpRes[2] + TmpRes[3] + TmpRes[4] + TmpRes[5] + TmpRes[6] +
            TmpRes[7] + TmpRes[8] + TmpRes[9] + TmpRes[10] + TmpRes[11] + TmpRes[12] +
            TmpRes[13] + TmpRes[14] + TmpRes[15];

    return (res);
}
#endif

#if defined(HNSWLIB_AVX_FUNCS)

// sum + d * d; fused when the build targets FMA (MSVC implies it with /arch:AVX2).
#if defined(__FMA__) || (defined(_MSC_VER) && defined(__AVX2__))
#define HNSWLIB_L2_ACC256(sum, d) _mm256_fmadd_ps(d, d, sum)
#else
#define HNSWLIB_L2_ACC256(sum, d) _mm256_add_ps(sum, _mm256_mul_ps(d, d))
#endif

// Squared differences over the first qty16 * 16 floats, as eight partial sums.
// Four independent accumulators so each add does not wait on the previous one.
// Advances both pointers past the processed part.
HNSWLIB_TARGET_AVX
static inline __m256
L2SqrAVXBody(const float *&pVect1, const float *&pVect2, size_t qty16) {
    const float *pEnd32 = pVect1 + (qty16 >> 1 << 5);
    const float *pEnd16 = pVect1 + (qty16 << 4);

    __m256 diff;
    __m256 sum0 = _mm256_set1_ps(0);
    __m256 sum1 = _mm256_set1_ps(0);
    __m256 sum2 = _mm256_set1_ps(0);
    __m256 sum3 = _mm256_set1_ps(0);

    while (pVect1 < pEnd32) {
        diff = _mm256_sub_ps(_mm256_loadu_ps(pVect1), _mm256_loadu_ps(pVect2));
        sum0 = HNSWLIB_L2_ACC256(sum0, diff);
        diff = _mm256_sub_ps(_mm256_loadu_ps(pVect1 + 8), _mm256_loadu_ps(pVect2 + 8));
        sum1 = HNSWLIB_L2_ACC256(sum1, diff);
        diff = _mm256_sub_ps(_mm256_loadu_ps(pVect1 + 16), _mm256_loadu_ps(pVect2 + 16));
        sum2 = HNSWLIB_L2_ACC256(sum2, diff);
        diff = _mm256_sub_ps(_mm256_loadu_ps(pVect1 + 24), _mm256_loadu_ps(pVect2 + 24));
        sum3 = HNSWLIB_L2_ACC256(sum3, diff);
        pVect1 += 32;
        pVect2 += 32;
    }
    if (pVect1 < pEnd16) {
        diff = _mm256_sub_ps(_mm256_loadu_ps(pVect1), _mm256_loadu_ps(pVect2));
        sum0 = HNSWLIB_L2_ACC256(sum0, diff);
        diff = _mm256_sub_ps(_mm256_loadu_ps(pVect1 + 8), _mm256_loadu_ps(pVect2 + 8));
        sum1 = HNSWLIB_L2_ACC256(sum1, diff);
        pVect1 += 16;
        pVect2 += 16;
    }
    return _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
}

// Favor using AVX if available.
HNSWLIB_TARGET_AVX
static float
L2SqrSIMD16ExtAVX(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
    const float *pVect1 = (const float *) pVect1v;
    const float *pVect2 = (const float *) pVect2v;
    size_t qty = *((size_t *) qty_ptr);
    float PORTABLE_ALIGN32 TmpRes[8];

    __m256 sum = L2SqrAVXBody(pVect1, pVect2, qty >> 4);
    _mm256_store_ps(TmpRes, sum);
    return TmpRes[0] + TmpRes[1] + TmpRes[2] + TmpRes[3] + TmpRes[4] + TmpRes[5] + TmpRes[6] + TmpRes[7];
}

#endif

#if defined(USE_SSE)

static float
L2SqrSIMD16ExtSSE(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
    float *pVect1 = (float *) pVect1v;
    float *pVect2 = (float *) pVect2v;
    size_t qty = *((size_t *) qty_ptr);
    float PORTABLE_ALIGN32 TmpRes[8];
    size_t qty16 = qty >> 4;

    const float *pEnd1 = pVect1 + (qty16 << 4);

    // Four independent accumulators so each add does not wait on the previous one.
    __m128 sum0 = _mm_setzero_ps();
    __m128 sum1 = _mm_setzero_ps();
    __m128 sum2 = _mm_setzero_ps();
    __m128 sum3 = _mm_setzero_ps();

    while (pVect1 < pEnd1) {
        __m128 d0 = _mm_sub_ps(_mm_loadu_ps(pVect1), _mm_loadu_ps(pVect2));
        __m128 d1 = _mm_sub_ps(_mm_loadu_ps(pVect1 + 4), _mm_loadu_ps(pVect2 + 4));
        __m128 d2 = _mm_sub_ps(_mm_loadu_ps(pVect1 + 8), _mm_loadu_ps(pVect2 + 8));
        __m128 d3 = _mm_sub_ps(_mm_loadu_ps(pVect1 + 12), _mm_loadu_ps(pVect2 + 12));
        sum0 = _mm_add_ps(sum0, _mm_mul_ps(d0, d0));
        sum1 = _mm_add_ps(sum1, _mm_mul_ps(d1, d1));
        sum2 = _mm_add_ps(sum2, _mm_mul_ps(d2, d2));
        sum3 = _mm_add_ps(sum3, _mm_mul_ps(d3, d3));
        pVect1 += 16;
        pVect2 += 16;
    }

    __m128 sum = _mm_add_ps(_mm_add_ps(sum0, sum1), _mm_add_ps(sum2, sum3));
    _mm_store_ps(TmpRes, sum);
    return TmpRes[0] + TmpRes[1] + TmpRes[2] + TmpRes[3];
}
#endif

#if defined(USE_SSE) || defined(USE_AVX) || defined(USE_AVX512)
static DISTFUNC<float> L2SqrSIMD16Ext = L2SqrSIMD16ExtSSE;

static float
L2SqrSIMD16ExtResiduals(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
    size_t qty = *((size_t *) qty_ptr);
    size_t qty16 = qty >> 4 << 4;
    float res = L2SqrSIMD16Ext(pVect1v, pVect2v, &qty16);
    float *pVect1 = (float *) pVect1v + qty16;
    float *pVect2 = (float *) pVect2v + qty16;

    size_t qty_left = qty - qty16;
    float res_tail = L2Sqr(pVect1, pVect2, &qty_left);
    return (res + res_tail);
}
#endif


#if defined(USE_SSE)
static float
L2SqrSIMD4Ext(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
    float PORTABLE_ALIGN32 TmpRes[8];
    float *pVect1 = (float *) pVect1v;
    float *pVect2 = (float *) pVect2v;
    size_t qty = *((size_t *) qty_ptr);


    size_t qty4 = qty >> 2;

    const float *pEnd1 = pVect1 + (qty4 << 2);

    const float *pEnd2 = pVect1 + (qty4 >> 1 << 3);

    // Two independent accumulators over 8 floats, then one 4-float step if left.
    __m128 sum0 = _mm_setzero_ps();
    __m128 sum1 = _mm_setzero_ps();

    while (pVect1 < pEnd2) {
        __m128 d0 = _mm_sub_ps(_mm_loadu_ps(pVect1), _mm_loadu_ps(pVect2));
        __m128 d1 = _mm_sub_ps(_mm_loadu_ps(pVect1 + 4), _mm_loadu_ps(pVect2 + 4));
        sum0 = _mm_add_ps(sum0, _mm_mul_ps(d0, d0));
        sum1 = _mm_add_ps(sum1, _mm_mul_ps(d1, d1));
        pVect1 += 8;
        pVect2 += 8;
    }
    if (pVect1 < pEnd1) {
        __m128 d0 = _mm_sub_ps(_mm_loadu_ps(pVect1), _mm_loadu_ps(pVect2));
        sum0 = _mm_add_ps(sum0, _mm_mul_ps(d0, d0));
    }

    __m128 sum = _mm_add_ps(sum0, sum1);
    _mm_store_ps(TmpRes, sum);
    return TmpRes[0] + TmpRes[1] + TmpRes[2] + TmpRes[3];
}

#if defined(HNSWLIB_AVX_FUNCS)
// For dim % 4 == 0 but not % 16 (e.g. 200): 256-bit body, 128-bit remainder.
HNSWLIB_TARGET_AVX
static float
L2SqrSIMD4ExtAVX(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
    float PORTABLE_ALIGN32 TmpRes[8];
    const float *pVect1 = (const float *) pVect1v;
    const float *pVect2 = (const float *) pVect2v;
    size_t qty = *((size_t *) qty_ptr);

    const float *pEnd4 = pVect1 + (qty >> 2 << 2);

    __m256 sum8 = L2SqrAVXBody(pVect1, pVect2, qty >> 4);
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(sum8), _mm256_extractf128_ps(sum8, 1));

    while (pVect1 < pEnd4) {
        __m128 a = _mm_loadu_ps(pVect1);
        pVect1 += 4;
        __m128 b = _mm_loadu_ps(pVect2);
        pVect2 += 4;
        __m128 d = _mm_sub_ps(a, b);
        sum = _mm_add_ps(sum, _mm_mul_ps(d, d));
    }
    _mm_store_ps(TmpRes, sum);
    return TmpRes[0] + TmpRes[1] + TmpRes[2] + TmpRes[3];
}
#endif

static DISTFUNC<float> L2SqrSIMD4ExtWide = L2SqrSIMD4Ext;

static float
L2SqrSIMD4ExtResiduals(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
    size_t qty = *((size_t *) qty_ptr);
    size_t qty4 = qty >> 2 << 2;

    float res = L2SqrSIMD4ExtWide(pVect1v, pVect2v, &qty4);
    size_t qty_left = qty - qty4;

    float *pVect1 = (float *) pVect1v + qty4;
    float *pVect2 = (float *) pVect2v + qty4;
    float res_tail = L2Sqr(pVect1, pVect2, &qty_left);

    return (res + res_tail);
}
#endif

inline void select_l2_wide_kernel() {
#if defined(USE_SSE)
    const SimdKind kind = simd_kind();
#if defined(HNSWLIB_AVX_FUNCS)
    L2SqrSIMD4ExtWide = (kind == SIMD_AVX || kind == SIMD_AVX512) ? L2SqrSIMD4ExtAVX : L2SqrSIMD4Ext;
#endif
#if defined(HNSWLIB_AVX512_FUNCS)
    if (kind == SIMD_AVX512) {
        L2SqrSIMD16Ext = L2SqrSIMD16ExtAVX512;
        return;
    }
#endif
#if defined(HNSWLIB_AVX_FUNCS)
    if (kind == SIMD_AVX) {
        L2SqrSIMD16Ext = L2SqrSIMD16ExtAVX;
        return;
    }
#endif
    L2SqrSIMD16Ext = L2SqrSIMD16ExtSSE;
#endif
}

class L2Space : public SpaceInterface<float> {
    DISTFUNC<float> fstdistfunc_;
    size_t data_size_;
    size_t dim_;

 public:
    L2Space(size_t dim) {
        fstdistfunc_ = L2Sqr;
#if defined(USE_SSE) || defined(USE_AVX) || defined(USE_AVX512)
        select_l2_wide_kernel();
        if (dim % 16 == 0)
            fstdistfunc_ = L2SqrSIMD16Ext;
        else if (dim % 4 == 0)
            fstdistfunc_ = L2SqrSIMD4ExtWide;
        else if (dim > 16)
            fstdistfunc_ = L2SqrSIMD16ExtResiduals;
        else if (dim > 4)
            fstdistfunc_ = L2SqrSIMD4ExtResiduals;
#endif
        dim_ = dim;
        data_size_ = dim * sizeof(float);
    }

    size_t get_data_size() {
        return data_size_;
    }

    DISTFUNC<float> get_dist_func() {
        return fstdistfunc_;
    }

    void *get_dist_func_param() {
        return &dim_;
    }

    ~L2Space() {}
};

static int
L2SqrI4x(const void *__restrict pVect1, const void *__restrict pVect2, const void *__restrict qty_ptr) {
    size_t qty = *((size_t *) qty_ptr);
    int res = 0;
    unsigned char *a = (unsigned char *) pVect1;
    unsigned char *b = (unsigned char *) pVect2;

    qty = qty >> 2;
    for (size_t i = 0; i < qty; i++) {
        res += ((*a) - (*b)) * ((*a) - (*b));
        a++;
        b++;
        res += ((*a) - (*b)) * ((*a) - (*b));
        a++;
        b++;
        res += ((*a) - (*b)) * ((*a) - (*b));
        a++;
        b++;
        res += ((*a) - (*b)) * ((*a) - (*b));
        a++;
        b++;
    }
    return (res);
}

static int L2SqrI(const void* __restrict pVect1, const void* __restrict pVect2, const void* __restrict qty_ptr) {
    size_t qty = *((size_t*)qty_ptr);
    int res = 0;
    unsigned char* a = (unsigned char*)pVect1;
    unsigned char* b = (unsigned char*)pVect2;

    for (size_t i = 0; i < qty; i++) {
        res += ((*a) - (*b)) * ((*a) - (*b));
        a++;
        b++;
    }
    return (res);
}

#if defined(USE_SSE) && !defined(__AVX2__)
// Byte vectors, 16 per step with 16-bit multiply-adds. AVX2 builds keep the
// scalar loops above, which the compiler already vectorizes with 256-bit ones.
static int
L2SqrISSE(const void *__restrict pVect1, const void *__restrict pVect2, const void *__restrict qty_ptr) {
    size_t qty = *((size_t *) qty_ptr);
    const unsigned char *a = (const unsigned char *) pVect1;
    const unsigned char *b = (const unsigned char *) pVect2;
    const unsigned char *pEnd16 = a + (qty >> 4 << 4);

    const __m128i zero = _mm_setzero_si128();
    __m128i sum0 = _mm_setzero_si128();
    __m128i sum1 = _mm_setzero_si128();
    while (a < pEnd16) {
        __m128i va = _mm_loadu_si128((const __m128i *) a);
        __m128i vb = _mm_loadu_si128((const __m128i *) b);
        __m128i dlo = _mm_sub_epi16(_mm_unpacklo_epi8(va, zero), _mm_unpacklo_epi8(vb, zero));
        __m128i dhi = _mm_sub_epi16(_mm_unpackhi_epi8(va, zero), _mm_unpackhi_epi8(vb, zero));
        sum0 = _mm_add_epi32(sum0, _mm_madd_epi16(dlo, dlo));
        sum1 = _mm_add_epi32(sum1, _mm_madd_epi16(dhi, dhi));
        a += 16;
        b += 16;
    }

    __m128i sum = _mm_add_epi32(sum0, sum1);
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2)));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1)));
    size_t qty_left = qty & 15;
    return _mm_cvtsi128_si32(sum) + L2SqrI(a, b, &qty_left);
}
#endif

class L2SpaceI : public SpaceInterface<int> {
    DISTFUNC<int> fstdistfunc_;
    size_t data_size_;
    size_t dim_;

 public:
    L2SpaceI(size_t dim) {
        if (dim % 4 == 0) {
            fstdistfunc_ = L2SqrI4x;
        } else {
            fstdistfunc_ = L2SqrI;
        }
#if defined(USE_SSE) && !defined(__AVX2__)
        if (dim >= 16)
            fstdistfunc_ = L2SqrISSE;
#endif
        dim_ = dim;
        data_size_ = dim * sizeof(unsigned char);
    }

    size_t get_data_size() {
        return data_size_;
    }

    DISTFUNC<int> get_dist_func() {
        return fstdistfunc_;
    }

    void *get_dist_func_param() {
        return &dim_;
    }

    ~L2SpaceI() {}
};
}  // namespace hnswlib
