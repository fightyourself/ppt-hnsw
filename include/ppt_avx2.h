#pragma once

#include <cstddef>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace ppt {

inline float l2_distance_avx2(const float* a, const float* b, size_t dim) {
#if defined(__AVX2__)
    __m256 sum = _mm256_setzero_ps();
    size_t i = 0;

    for (; i + 8 <= dim; i += 8) {
        const __m256 va = _mm256_loadu_ps(a + i);
        const __m256 vb = _mm256_loadu_ps(b + i);
        const __m256 diff = _mm256_sub_ps(va, vb);
        sum = _mm256_fmadd_ps(diff, diff, sum);
    }

    float tail_sum = 0.0f;
    for (; i < dim; ++i) {
        const float d = a[i] - b[i];
        tail_sum += d * d;
    }

    const __m128 lo = _mm256_castps256_ps128(sum);
    const __m128 hi = _mm256_extractf128_ps(sum, 1);
    __m128 sum128 = _mm_add_ps(lo, hi);
    sum128 = _mm_hadd_ps(sum128, sum128);
    sum128 = _mm_hadd_ps(sum128, sum128);
    return _mm_cvtss_f32(sum128) + tail_sum;
#else
    float out = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        const float d = a[i] - b[i];
        out += d * d;
    }
    return out;
#endif
}

}  // namespace ppt
