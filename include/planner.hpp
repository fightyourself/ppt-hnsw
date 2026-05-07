#pragma once

#include "common.hpp"
#include "vector_index.hpp"

namespace ppt {

enum class ExecutorMode {
    kPre,
    kPost,
    kBS,
};

class Planner {
public:
    struct Config {
        float recall_weight = 0.8f;
        float latency_weight = 0.2f;

        float probe_scale = 4.0f;
        int probe_min = 64;
        int probe_max = 512;

        float pass_floor_selectivity_scale = 0.25f;
        float pass_floor_inv_sqrt_scale = 0.1f;
        float selectivity_min = 1e-4f;

        float post_target_pass_multiplier = 2.0f;
        float post_overfetch_min_scale = 2.0f;
        float post_overfetch_max_scale = 6.0f;
        float post_gamma_min = 2.0f;
        float post_gamma_max = 4.0f;
        float post_gamma_selectivity_scale = 20.0f;
        float post_fill_threshold_min = 1.2f;
        float post_fill_threshold_max = 2.0f;
        float post_fill_selectivity_center = 0.03f;
        float post_fill_selectivity_scale = 8.0f;

        float bs_ef_scale = 18.0f;
        int bs_ef_min = 64;
        int bs_ef_max = 384;
        float bs_bridge_budget_scale = 1.2f;
        int bs_bridge_budget_min = 64;
        int bs_bridge_budget_max = 512;

        float post_fill_threshold = 1.5f;
        bool fallback_to_bs_on_shortfall = true;
        bool fallback_to_pre_on_shortfall = true;
        int pre_candidate_threshold = 5000;
        float pre_candidate_threshold_ratio = 0.02f;
        int pre_candidate_threshold_min = 5000;
        int pre_candidate_threshold_max = 40000;

        // If probe pass rate is far below selectivity, ANN is likely on a wrong manifold.
        // Route directly to pre-filter to avoid BS + pre double cost.
        float pre_probe_pass_rate_threshold = 0.01f;
        float pre_probe_selectivity_ratio_threshold = 0.25f;

        BridgingSearchParams bs_template;
    };

    struct QueryFeatures {
        size_t dataset_size = 0;
        int topk = 10;
        float selectivity = 0.0f;
        float probe_pass_rate = 0.0f;
    };

    struct Decision {
        ExecutorMode mode = ExecutorMode::kBS;
        int overfetch_probe = 0;
        int overfetch_k = 0;
        BridgingSearchParams bs_params;
        bool fallback_to_bs = true;
        bool fallback_to_pre = true;
        float confidence = 0.0f;
    };

    explicit Planner(Config config) : config_(std::move(config)) {}

    int compute_probe_k(int topk, size_t dataset_size) const;
    int estimate_overfetch_k(int topk, size_t dataset_size, float selectivity) const;
    bool should_route_pre_without_probe(size_t dataset_size, float selectivity) const;
    Decision decide(const QueryFeatures& features) const;

private:
    Config config_;
};

ExecutorMode parse_executor_mode(const std::string& mode);
std::string to_string(ExecutorMode mode);

}  // namespace ppt
