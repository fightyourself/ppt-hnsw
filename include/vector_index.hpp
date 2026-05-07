#pragma once

#include "common.hpp"

namespace ppt {
class Bitmap;
}

#ifdef USE_FAISS
namespace faiss {
class IndexHNSWFlat;
}
#endif

namespace ppt {

struct BridgingSearchParams {
    int ef_search = 64;
    int bridge_budget = 100;
    float bridge_budget_alpha = 0.6f;

    float low_pass_ratio = 0.15f;
    int stagnation_limit = 8;
    int min_good_frontier = 8;
    float low_selectivity_threshold = 0.1f;

    int bridge_batch_size = 2;
    int bridge_top_p0 = 8;
    float bridge_expand_pass_ratio = 0.2f;
    int bad_sample_size = 16;
    int per_bad_expand_max = 2;

    float bad_beta = 0.6f;
    float bad_gamma = 0.3f;
    float bad_theta = 0.4f;
    float bridge_pass_ratio = 0.2f;

    int extra_entry_probe = 0;
    int extra_entry_count = 3;
    float upper_level_pass_bias = 0.7f;
    int max_bad_heap_size = 0;

    int good_two_hop_top = 4;
    int good_two_hop_cap = 64;

    int adaptive_depth_stall = 6;
    int adaptive_depth_max = 6;
    int adaptive_hop_width = 4;

    int reseed_stall_threshold = 12;
    int reseed_sample_size = 32;
    int reseed_max_rounds = 4;
};

struct BridgingSearchStats {
    int bridge_expansions = 0;
    int bridge_discovered_pass = 0;
};

class IVectorIndex {
public:
    virtual ~IVectorIndex() = default;
    virtual void build(const std::vector<std::vector<float>>& vectors) = 0;
    virtual std::vector<SearchResult> search(const std::vector<float>& query, int k) const = 0;
    virtual std::vector<SearchResult> overfetch_search(const std::vector<float>& query, int overfetch_k) const = 0;
    virtual bool supports_bridging_search() const { return false; }
    virtual std::vector<SearchResult> bridging_search(
        const std::vector<float>& query,
        int k,
        const BridgingSearchParams& params,
        const Bitmap& candidate_bitmap,
        BridgingSearchStats* stats = nullptr) const;
    virtual bool supports_persistence() const { return false; }
    virtual void save(const std::string& path) const;
    virtual void load(const std::string& path);
};

class BruteForceIndex final : public IVectorIndex {
public:
    void build(const std::vector<std::vector<float>>& vectors) override;
    std::vector<SearchResult> search(const std::vector<float>& query, int k) const override;
    std::vector<SearchResult> overfetch_search(const std::vector<float>& query, int overfetch_k) const override;

private:
    std::vector<std::vector<float>> vectors_;
};

class HnswlibBSIndex final : public IVectorIndex {
public:
    HnswlibBSIndex(int M = 32, int ef_construction = 200, int ef_search = 64);
    ~HnswlibBSIndex() override;

    void build(const std::vector<std::vector<float>>& vectors) override;
    std::vector<SearchResult> search(const std::vector<float>& query, int k) const override;
    std::vector<SearchResult> overfetch_search(const std::vector<float>& query, int overfetch_k) const override;

    std::vector<SearchResult> bridging_search(
        const std::vector<float>& query,
        int k,
        const BridgingSearchParams& params,
        const Bitmap& candidate_bitmap,
        BridgingSearchStats* stats = nullptr) const override;
    bool supports_bridging_search() const override { return true; }
    bool supports_persistence() const override { return true; }
    void save(const std::string& path) const override;
    void load(const std::string& path) override;

private:
    int M_;
    int ef_construction_;
    int ef_search_;
    int dim_;
    std::vector<std::vector<float>> vectors_;
    std::shared_ptr<void> space_;
    std::shared_ptr<void> index_;
};

#ifdef USE_FAISS
class FaissHnswIndex final : public IVectorIndex {
public:
    explicit FaissHnswIndex(int M = 32, int ef_construction = 200, int ef_search = 64);
    ~FaissHnswIndex() override;
    void build(const std::vector<std::vector<float>>& vectors) override;
    std::vector<SearchResult> search(const std::vector<float>& query, int k) const override;
    std::vector<SearchResult> overfetch_search(const std::vector<float>& query, int overfetch_k) const override;
    bool supports_persistence() const override { return true; }
    void save(const std::string& path) const override;
    void load(const std::string& path) override;

private:
    int M_;
    int ef_construction_;
    int ef_search_;
    int dim_;
    std::vector<std::vector<float>> vectors_;
    std::unique_ptr<::faiss::IndexHNSWFlat> index_;
};
#endif

std::unique_ptr<IVectorIndex> build_vector_index(const std::unordered_map<std::string, std::string>& args);

}  // namespace ppt
