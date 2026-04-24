#pragma once

#include <cstddef>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace ppt {

inline float l2_distance_sq_avx2(const float* a, const float* b, size_t dim) {
#if defined(__AVX2__)
    size_t i = 0;
    __m256 sum = _mm256_setzero_ps();
    for (; i + 8 <= dim; i += 8) {
        const __m256 va = _mm256_loadu_ps(a + i);
        const __m256 vb = _mm256_loadu_ps(b + i);
        const __m256 diff = _mm256_sub_ps(va, vb);
        sum = _mm256_fmadd_ps(diff, diff, sum);
    }

    alignas(32) float acc8[8];
    _mm256_store_ps(acc8, sum);
    float acc = acc8[0] + acc8[1] + acc8[2] + acc8[3] + acc8[4] + acc8[5] + acc8[6] + acc8[7];
    for (; i < dim; ++i) {
        const float d = a[i] - b[i];
        acc += d * d;
    }
    return acc;
#else
    float acc = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        const float d = a[i] - b[i];
        acc += d * d;
    }
    return acc;
#endif
}

}  // namespace ppt
