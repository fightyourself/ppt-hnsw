#include "planner.hpp"

#include <cmath>

namespace ppt {

ExecutorMode parse_executor_mode(const std::string& mode) {
    if (mode == "pre" || mode == "pre_filter") {
        return ExecutorMode::kPre;
    }
    if (mode == "post" || mode == "post_filter") {
        return ExecutorMode::kPost;
    }
    if (mode == "joint" || mode == "joint_filter") {
        return ExecutorMode::kJoint;
    }
    throw std::runtime_error("unknown executor mode: " + mode);
}

std::string to_string(ExecutorMode mode) {
    if (mode == ExecutorMode::kPre) {
        return "pre_filter";
    }
    if (mode == ExecutorMode::kPost) {
        return "post_filter";
    }
    return "joint_filter";
}

int Planner::compute_probe_k(int topk, size_t dataset_size) const {
    const int safe_topk = std::max(1, topk);
    const double n = static_cast<double>(std::max<size_t>(dataset_size, 2));
    const double raw = static_cast<double>(config_.probe_scale) * static_cast<double>(safe_topk) * std::log2(n);
    const int probe = static_cast<int>(std::ceil(raw));
    return std::max(config_.probe_min, std::min(config_.probe_max, probe));
}

Planner::Decision Planner::decide(const QueryFeatures& features) const {
    Decision out;
    out.joint_params = config_.joint_template;
    out.fallback_to_joint = config_.fallback_to_joint_on_shortfall;
    out.fallback_to_pre = config_.fallback_to_pre_on_shortfall;

    const int topk = std::max(1, features.topk);
    const double n = static_cast<double>(std::max<size_t>(features.dataset_size, 2));
    const float s = std::max(features.selectivity, config_.selectivity_min);

    out.overfetch_probe = compute_probe_k(topk, features.dataset_size);

    const float pass_floor = std::max(
        config_.pass_floor_selectivity_scale * s,
        config_.pass_floor_inv_sqrt_scale / static_cast<float>(std::sqrt(n)));
    const float probe_pass = std::max(0.0f, features.probe_pass_rate);
    const float p_eff = std::max(features.probe_pass_rate, pass_floor);

    const bool probe_too_low_for_ann = (
        probe_pass <= config_.pre_probe_pass_rate_threshold
        && probe_pass <= config_.pre_probe_selectivity_ratio_threshold * s);
    if (probe_too_low_for_ann) {
        out.mode = ExecutorMode::kPre;
        out.confidence = 1.0f;
        return out;
    }

    const float target_pass = config_.post_target_pass_multiplier * static_cast<float>(topk);
    const int overfetch_raw = static_cast<int>(std::ceil(target_pass / std::max(p_eff, 1e-6f)));

    const int overfetch_min = static_cast<int>(std::ceil(
        config_.post_overfetch_min_scale * static_cast<float>(topk) * static_cast<float>(std::log2(n))));
    const int overfetch_max = static_cast<int>(std::ceil(
        config_.post_overfetch_max_scale * static_cast<float>(topk) / std::max(s, config_.selectivity_min)));
    out.overfetch_k = std::max(overfetch_min, std::min(overfetch_max, overfetch_raw));

    const int ef_raw = static_cast<int>(std::ceil(
        config_.joint_ef_scale * static_cast<float>(std::log2(n)) / std::max(s, config_.selectivity_min)));
    out.joint_params.ef_search = std::max(config_.joint_ef_min, std::min(config_.joint_ef_max, ef_raw));

    const int bridge_raw = static_cast<int>(std::ceil(config_.joint_bridge_budget_scale * out.joint_params.ef_search));
    out.joint_params.bridge_budget =
        std::max(config_.joint_bridge_budget_min, std::min(config_.joint_bridge_budget_max, bridge_raw));

    const float fill_ratio =
        (static_cast<float>(out.overfetch_k) * p_eff) / static_cast<float>(std::max(1, topk));
    const float recall_post_est = std::min(1.0f, fill_ratio / std::max(1e-6f, config_.post_fill_threshold));
    const float correlation_gap = std::max(0.0f, s - features.probe_pass_rate);
    const float scarcity = std::max(0.0f, 1.0f - fill_ratio);
    const float joint_gain = (1.0f - recall_post_est) * std::max(0.0f, 0.45f - 1.5f * correlation_gap);
    const float recall_joint_est = std::max(0.0f, std::min(1.0f, recall_post_est + joint_gain - 0.25f * scarcity));

    const float latency_post_est = static_cast<float>(out.overfetch_k) / std::max(1.0f, static_cast<float>(topk));
    const float latency_joint_est = static_cast<float>(out.joint_params.ef_search + out.joint_params.bridge_budget)
        / std::max(1.0f, static_cast<float>(topk));

    const float post_score = config_.recall_weight * recall_post_est - config_.latency_weight * latency_post_est;
    const float joint_score = config_.recall_weight * recall_joint_est - config_.latency_weight * latency_joint_est;

    if (features.probe_pass_rate >= 0.8f * s && fill_ratio >= 1.0f) {
        out.mode = ExecutorMode::kPost;
        out.confidence = std::min(1.0f, fill_ratio / (config_.post_fill_threshold + 0.5f));
        return out;
    }

    if (fill_ratio >= config_.post_fill_threshold && post_score >= joint_score) {
        out.mode = ExecutorMode::kPost;
        out.confidence = std::min(1.0f, fill_ratio / (config_.post_fill_threshold * 2.0f));
    } else {
        out.mode = ExecutorMode::kJoint;
        out.confidence = std::min(1.0f, std::max(0.0f, joint_score - post_score + 0.5f));
    }

    return out;
}

}  // namespace ppt
