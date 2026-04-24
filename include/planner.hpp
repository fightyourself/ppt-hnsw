#pragma once

#include "common.hpp"
#include "vector_index.hpp"

namespace ppt {

enum class ExecutorMode {
    kPre,
    kPost,
    kJoint,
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

        float joint_ef_scale = 18.0f;
        int joint_ef_min = 64;
        int joint_ef_max = 384;
        float joint_bridge_budget_scale = 1.2f;
        int joint_bridge_budget_min = 64;
        int joint_bridge_budget_max = 512;

        float post_fill_threshold = 1.5f;
        bool fallback_to_joint_on_shortfall = true;
        bool fallback_to_pre_on_shortfall = true;

        // If probe pass rate is far below selectivity, ANN is likely on a wrong manifold.
        // Route directly to pre-filter to avoid joint + pre double cost.
        float pre_probe_pass_rate_threshold = 0.01f;
        float pre_probe_selectivity_ratio_threshold = 0.25f;

        JointSearchParams joint_template;
    };

    struct QueryFeatures {
        size_t dataset_size = 0;
        int topk = 10;
        float selectivity = 0.0f;
        float probe_pass_rate = 0.0f;
    };

    struct Decision {
        ExecutorMode mode = ExecutorMode::kJoint;
        int overfetch_probe = 0;
        int overfetch_k = 0;
        JointSearchParams joint_params;
        bool fallback_to_joint = true;
        bool fallback_to_pre = true;
        float confidence = 0.0f;
    };

    explicit Planner(Config config) : config_(std::move(config)) {}

    int compute_probe_k(int topk, size_t dataset_size) const;
    Decision decide(const QueryFeatures& features) const;

private:
    Config config_;
};

ExecutorMode parse_executor_mode(const std::string& mode);
std::string to_string(ExecutorMode mode);

}  // namespace ppt
