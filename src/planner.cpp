#include "planner.hpp"

#include <cmath>

namespace ppt {

namespace {

float clampf(float x, float lo, float hi) {
    return std::max(lo, std::min(hi, x));
}

int dynamic_pre_candidate_threshold(const Planner::Config& cfg, size_t dataset_size) {
    const double n = static_cast<double>(std::max<size_t>(dataset_size, 1));
    const int by_ratio = static_cast<int>(std::llround(static_cast<double>(cfg.pre_candidate_threshold_ratio) * n));
    const int merged = std::max(cfg.pre_candidate_threshold, by_ratio);
    return std::max(cfg.pre_candidate_threshold_min, std::min(cfg.pre_candidate_threshold_max, merged));
}

float dynamic_post_gamma(const Planner::Config& cfg, float selectivity) {
    const float s = std::max(selectivity, cfg.selectivity_min);
    const float gamma = cfg.post_target_pass_multiplier + cfg.post_gamma_selectivity_scale * (s - 0.02f);
    return clampf(gamma, cfg.post_gamma_min, cfg.post_gamma_max);
}

float dynamic_post_fill_threshold(const Planner::Config& cfg, float selectivity) {
    const float s = std::max(selectivity, cfg.selectivity_min);
    const float delta = cfg.post_fill_selectivity_scale * (s - cfg.post_fill_selectivity_center);
    const float thr = cfg.post_fill_threshold + delta;
    return clampf(thr, cfg.post_fill_threshold_min, cfg.post_fill_threshold_max);
}

}  // namespace

ExecutorMode parse_executor_mode(const std::string& mode) {
    if (mode == "pre" || mode == "pre_filter") {
        return ExecutorMode::kPre;
    }
    if (mode == "post" || mode == "post_filter") {
        return ExecutorMode::kPost;
    }
    if (mode == "bs") {
        return ExecutorMode::kBS;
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
    return "bs";
}

int Planner::compute_probe_k(int topk, size_t dataset_size) const {
    const int safe_topk = std::max(1, topk);
    const double n = static_cast<double>(std::max<size_t>(dataset_size, 2));
    const double raw = static_cast<double>(config_.probe_scale) * static_cast<double>(safe_topk) * std::log2(n);
    const int probe = static_cast<int>(std::ceil(raw));
    return std::max(config_.probe_min, std::min(config_.probe_max, probe));
}

int Planner::estimate_overfetch_k(int topk, size_t dataset_size, float selectivity) const {
    const int safe_topk = std::max(1, topk);
    const double n = static_cast<double>(std::max<size_t>(dataset_size, 2));
    const float s = std::max(selectivity, config_.selectivity_min);

    const float gamma = dynamic_post_gamma(config_, s);
    const float target_pass = gamma * static_cast<float>(safe_topk);
    const int overfetch_raw = static_cast<int>(std::ceil(target_pass / std::max(s, 1e-6f)));

    const int overfetch_min = static_cast<int>(std::ceil(
        config_.post_overfetch_min_scale * static_cast<float>(safe_topk) * static_cast<float>(std::log2(n))));
    const int overfetch_max = static_cast<int>(std::ceil(
        config_.post_overfetch_max_scale * static_cast<float>(safe_topk) / std::max(s, config_.selectivity_min)));

    return std::max(overfetch_min, std::min(overfetch_max, overfetch_raw));
}

bool Planner::should_route_pre_without_probe(size_t dataset_size, float selectivity) const {
    const double n = static_cast<double>(std::max<size_t>(dataset_size, 1));
    const double s = static_cast<double>(std::max(selectivity, 0.0f));
    const double estimated_candidates = n * s;
    const int threshold = dynamic_pre_candidate_threshold(config_, dataset_size);
    return estimated_candidates <= static_cast<double>(std::max(0, threshold));
}

Planner::Decision Planner::decide(const QueryFeatures& features) const {
    Decision out;
    out.bs_params = config_.bs_template;
    out.fallback_to_bs = config_.fallback_to_bs_on_shortfall;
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

    const float post_gamma = dynamic_post_gamma(config_, s);
    const float post_fill_threshold = dynamic_post_fill_threshold(config_, s);

    const float target_pass = post_gamma * static_cast<float>(topk);
    const int overfetch_raw = static_cast<int>(std::ceil(target_pass / std::max(p_eff, 1e-6f)));

    const int overfetch_min = static_cast<int>(std::ceil(
        config_.post_overfetch_min_scale * static_cast<float>(topk) * static_cast<float>(std::log2(n))));
    const int overfetch_max = static_cast<int>(std::ceil(
        config_.post_overfetch_max_scale * static_cast<float>(topk) / std::max(s, config_.selectivity_min)));
    out.overfetch_k = std::max(overfetch_min, std::min(overfetch_max, overfetch_raw));

    const int ef_raw = static_cast<int>(std::ceil(
        config_.bs_ef_scale * static_cast<float>(std::log2(n)) / std::max(s, config_.selectivity_min)));
    out.bs_params.ef_search = std::max(config_.bs_ef_min, std::min(config_.bs_ef_max, ef_raw));

    const int bridge_raw = static_cast<int>(std::ceil(config_.bs_bridge_budget_scale * out.bs_params.ef_search));
    out.bs_params.bridge_budget =
        std::max(config_.bs_bridge_budget_min, std::min(config_.bs_bridge_budget_max, bridge_raw));

    const float fill_ratio =
        (static_cast<float>(out.overfetch_k) * p_eff) / static_cast<float>(std::max(1, topk));
    const float recall_post_est = std::min(1.0f, fill_ratio / std::max(1e-6f, post_fill_threshold));
    const float correlation_gap = std::max(0.0f, s - features.probe_pass_rate);
    const float scarcity = std::max(0.0f, 1.0f - fill_ratio);
    const float bs_gain = (1.0f - recall_post_est) * std::max(0.0f, 0.45f - 1.5f * correlation_gap);
    const float recall_bs_est = std::max(0.0f, std::min(1.0f, recall_post_est + bs_gain - 0.25f * scarcity));

    const float latency_post_est = static_cast<float>(out.overfetch_k) / std::max(1.0f, static_cast<float>(topk));
    const float latency_bs_est = static_cast<float>(out.bs_params.ef_search + out.bs_params.bridge_budget)
        / std::max(1.0f, static_cast<float>(topk));

    const float post_score = config_.recall_weight * recall_post_est - config_.latency_weight * latency_post_est;
    const float bs_score = config_.recall_weight * recall_bs_est - config_.latency_weight * latency_bs_est;

    if (features.probe_pass_rate >= 0.8f * s && fill_ratio >= 1.0f) {
        out.mode = ExecutorMode::kPost;
        out.confidence = std::min(1.0f, fill_ratio / (post_fill_threshold + 0.5f));
        return out;
    }

    if (fill_ratio >= post_fill_threshold && post_score >= bs_score) {
        out.mode = ExecutorMode::kPost;
        out.confidence = std::min(1.0f, fill_ratio / (post_fill_threshold * 2.0f));
    } else {
        out.mode = ExecutorMode::kBS;
        out.confidence = std::min(1.0f, std::max(0.0f, bs_score - post_score + 0.5f));
    }

    return out;
}

}  // namespace ppt
