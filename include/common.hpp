#pragma once

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace ppt {

struct SearchResult {
    int id = -1;
    float distance = std::numeric_limits<float>::infinity();
};

inline std::vector<std::string> split(const std::string& text, char sep) {
    std::vector<std::string> out;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, sep)) {
        out.push_back(item);
    }
    return out;
}

inline std::string trim(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) {
        ++b;
    }
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) {
        --e;
    }
    return s.substr(b, e - b);
}

inline std::vector<std::string> read_csv_row(const std::string& line) {
    std::vector<std::string> row;
    std::string cur;
    bool in_quotes = false;
    for (char c : line) {
        if (c == '"') {
            in_quotes = !in_quotes;
            continue;
        }
        if (c == ',' && !in_quotes) {
            row.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    row.push_back(cur);
    return row;
}

inline float l2_distance_sq(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) {
        throw std::runtime_error("vector dimension mismatch");
    }

#if defined(__AVX512F__)
    const float* pa = a.data();
    const float* pb = b.data();
    const size_t n = a.size();
    size_t i = 0;
    __m512 sum = _mm512_setzero_ps();

    for (; i + 16 <= n; i += 16) {
        const __m512 va = _mm512_loadu_ps(pa + i);
        const __m512 vb = _mm512_loadu_ps(pb + i);
        const __m512 diff = _mm512_sub_ps(va, vb);
        sum = _mm512_fmadd_ps(diff, diff, sum);
    }

    alignas(64) float lane[16];
    _mm512_store_ps(lane, sum);
    float acc = 0.0f;
    for (float v : lane) {
        acc += v;
    }
    for (; i < n; ++i) {
        const float d = pa[i] - pb[i];
        acc += d * d;
    }
    return acc;
#elif defined(__AVX2__)
    const float* pa = a.data();
    const float* pb = b.data();
    const size_t n = a.size();
    size_t i = 0;
    __m256 sum = _mm256_setzero_ps();

    for (; i + 8 <= n; i += 8) {
        const __m256 va = _mm256_loadu_ps(pa + i);
        const __m256 vb = _mm256_loadu_ps(pb + i);
        const __m256 diff = _mm256_sub_ps(va, vb);
        sum = _mm256_fmadd_ps(diff, diff, sum);
    }

    alignas(32) float lane[8];
    _mm256_store_ps(lane, sum);
    float acc = 0.0f;
    for (float v : lane) {
        acc += v;
    }
    for (; i < n; ++i) {
        const float d = pa[i] - pb[i];
        acc += d * d;
    }
    return acc;
#else
    float acc = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = a[i] - b[i];
        acc += d * d;
    }
    return acc;
#endif
}

}  // namespace ppt
