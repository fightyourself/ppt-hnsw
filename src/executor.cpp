#include "executor.hpp"

#include "planner.hpp"

#include <algorithm>
#include <filesystem>
#include <numeric>
#include <random>

namespace ppt {

namespace {

int arg_int_or(const std::unordered_map<std::string, std::string>& args, const std::string& key, int def) {
    const auto it = args.find(key);
    return it == args.end() ? def : std::stoi(it->second);
}

float arg_float_or(const std::unordered_map<std::string, std::string>& args, const std::string& key, float def) {
    const auto it = args.find(key);
    return it == args.end() ? def : std::stof(it->second);
}

QueryRunResult run_joint_with_index(
    const std::vector<float>& query,
    const QueryPredicate& pred,
    const MetadataIndex& metadata,
    const IVectorIndex& index,
    const JointSearchParams& params) {
    const auto t0 = std::chrono::steady_clock::now();
    auto sel = metadata.evaluate(pred);
    JointSearchStats stats;
    auto top = index.joint_search(query, pred.topk, params, sel.candidate_bitmap, &stats);
    const auto t1 = std::chrono::steady_clock::now();

    QueryRunResult rr;
    rr.qid = pred.qid;
    rr.selectivity = sel.selectivity;
    rr.topk = std::move(top);
    rr.latency_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rr.bridge_expansions = stats.bridge_expansions;
    rr.bridge_discovered_pass = stats.bridge_discovered_pass;
    return rr;
}

}  // namespace

static std::vector<SearchResult> topk_exact(
    const std::vector<float>& query,
    const std::vector<int>& candidates,
    const std::vector<std::vector<float>>& base,
    int k) {
    std::vector<SearchResult> out;
    out.reserve(candidates.size());
    for (int id : candidates) {
        out.push_back({id, l2_distance_sq(query, base[static_cast<size_t>(id)])});
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.distance < b.distance; });
    if (static_cast<int>(out.size()) > k) {
        out.resize(static_cast<size_t>(k));
    }
    return out;
}

QueryRunResult PreFilterExecutor::run(
    const std::vector<float>& query,
    const QueryPredicate& pred,
    const MetadataIndex& metadata,
    const std::vector<std::vector<float>>& base_vectors) const {
    const auto t0 = std::chrono::steady_clock::now();
    auto sel = metadata.evaluate(pred);
    auto top = topk_exact(query, sel.candidate_ids, base_vectors, pred.topk);
    const auto t1 = std::chrono::steady_clock::now();

    QueryRunResult rr;
    rr.qid = pred.qid;
    rr.selectivity = sel.selectivity;
    rr.topk = std::move(top);
    rr.latency_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return rr;
}

QueryRunResult PostFilterExecutor::run(
    const std::vector<float>& query,
    const QueryPredicate& pred,
    const MetadataIndex& metadata,
    const IVectorIndex& index) const {
    const auto t0 = std::chrono::steady_clock::now();

    const auto ann = index.overfetch_search(query, overfetch_k_);
    auto sel = metadata.evaluate(pred);

    std::vector<SearchResult> filtered;
    filtered.reserve(ann.size());
    for (const auto& r : ann) {
        if (metadata.matches(r.id, pred)) {
            filtered.push_back(r);
            if (static_cast<int>(filtered.size()) >= pred.topk) {
                break;
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    QueryRunResult rr;
    rr.qid = pred.qid;
    rr.selectivity = sel.selectivity;
    rr.topk = std::move(filtered);
    rr.latency_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return rr;
}

QueryRunResult JointFilterExecutor::run(
    const std::vector<float>& query,
    const QueryPredicate& pred,
    const MetadataIndex& metadata,
    const IVectorIndex& index) const {
    const auto t0 = std::chrono::steady_clock::now();

    const int fetch_k = std::max(overfetch_k_, pred.topk + bridge_budget_);
    const auto ann = index.overfetch_search(query, fetch_k);
    auto sel = metadata.evaluate(pred);

    std::vector<SearchResult> good;
    std::vector<SearchResult> bad;
    good.reserve(static_cast<size_t>(pred.topk));
    bad.reserve(static_cast<size_t>(bridge_budget_));

    for (const auto& r : ann) {
        if (metadata.matches(r.id, pred)) {
            good.push_back(r);
            if (static_cast<int>(good.size()) >= pred.topk) {
                break;
            }
            continue;
        }
        if (static_cast<int>(bad.size()) < bridge_budget_) {
            bad.push_back(r);
        }
    }

    if (static_cast<int>(good.size()) < pred.topk && !bad.empty()) {
        for (const auto& r : ann) {
            if (metadata.matches(r.id, pred)) {
                continue;
            }
            if (std::find_if(bad.begin(), bad.end(), [&](const SearchResult& x) { return x.id == r.id; }) != bad.end()) {
                continue;
            }
            if (static_cast<int>(bad.size()) >= bridge_budget_) {
                break;
            }
            bad.push_back(r);
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    QueryRunResult rr;
    rr.qid = pred.qid;
    rr.selectivity = sel.selectivity;
    rr.topk = std::move(good);
    rr.latency_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return rr;
}

std::vector<QueryRunResult> run_ground_truth(
    const std::vector<std::vector<float>>& query_vectors,
    const std::vector<QueryPredicate>& predicates,
    const MetadataIndex& metadata,
    const std::vector<std::vector<float>>& base_vectors) {
    PreFilterExecutor ex;
    std::vector<QueryRunResult> out;
    const size_t n = std::min(query_vectors.size(), predicates.size());
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        out.push_back(ex.run(query_vectors[i], predicates[i], metadata, base_vectors));
    }
    return out;
}

void write_results_csv(const std::string& path, const std::vector<QueryRunResult>& results) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("cannot write results csv: " + path);
    }
    out << "qid,selectivity,latency_ms,ids,distances,bridge_expansions,bridge_discovered_pass\n";
    for (const auto& r : results) {
        out << r.qid << "," << r.selectivity << "," << r.latency_ms << ",\"";
        for (size_t i = 0; i < r.topk.size(); ++i) {
            if (i > 0) {
                out << "|";
            }
            out << r.topk[i].id;
        }
        out << "\",\"";
        for (size_t i = 0; i < r.topk.size(); ++i) {
            if (i > 0) {
                out << "|";
            }
            out << r.topk[i].distance;
        }
        out << "\"," << r.bridge_expansions << "," << r.bridge_discovered_pass << "\n";
    }
}

std::unordered_map<int, std::vector<int>> read_result_ids(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot open result csv: " + path);
    }
    std::unordered_map<int, std::vector<int>> out;
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
        if (trim(line).empty()) {
            continue;
        }
        const auto row = read_csv_row(line);
        if (row.size() < 4) {
            continue;
        }
        const int qid = std::stoi(trim(row[0]));
        std::vector<int> ids;
        for (const auto& s : split(trim(row[3]), '|')) {
            if (!trim(s).empty()) {
                ids.push_back(std::stoi(trim(s)));
            }
        }
        out[qid] = std::move(ids);
    }
    return out;
}

void cmd_run(const std::unordered_map<std::string, std::string>& args) {
    const std::string mode = args.at("mode");
    const std::string base_fvecs = args.at("base_fvecs");
    const std::string query_fvecs = args.at("query_fvecs");
    const std::string pred_csv = args.at("pred_csv");
    const std::string out_csv = args.at("out_csv");

    auto base = read_fvecs(base_fvecs);
    auto queries = read_fvecs(query_fvecs);
    auto preds = read_query_predicates_csv(pred_csv);
    MetadataIndex metadata;
    const auto idx_it = args.find("meta_index");
    if (idx_it != args.end() && !idx_it->second.empty()) {
        metadata = MetadataIndex::load(idx_it->second);
    } else {
        const std::string meta_csv = args.at("meta_csv");
        auto objects = read_object_meta_csv(meta_csv);
        metadata = MetadataIndex(objects);
    }

    const size_t n = std::min(queries.size(), preds.size());
    const int max_queries = arg_int_or(args, "max_queries", 0);
    const int subset_seed = arg_int_or(args, "subset_seed", 0);

    size_t run_n = n;
    if (max_queries > 0 && static_cast<size_t>(max_queries) < n) {
        const size_t take_n = static_cast<size_t>(max_queries);
        std::vector<size_t> indices(n);
        std::iota(indices.begin(), indices.end(), 0);

        if (subset_seed != 0) {
            std::mt19937 rng(static_cast<std::mt19937::result_type>(subset_seed));
            std::shuffle(indices.begin(), indices.end(), rng);
        }

        indices.resize(take_n);

        std::vector<std::vector<float>> sampled_queries;
        sampled_queries.reserve(take_n);
        std::vector<QueryPredicate> sampled_preds;
        sampled_preds.reserve(take_n);
        for (size_t idx : indices) {
            sampled_queries.push_back(queries[idx]);
            sampled_preds.push_back(preds[idx]);
        }

        queries = std::move(sampled_queries);
        preds = std::move(sampled_preds);
        run_n = take_n;

        std::cout << "query subset enabled: n=" << run_n;
        if (subset_seed != 0) {
            std::cout << " (random seed=" << subset_seed << ")";
        } else {
            std::cout << " (first-N)";
        }
        std::cout << "\n";
    }

    std::vector<QueryRunResult> results;
    results.reserve(run_n);

    if (mode == "ground_truth") {
        results = run_ground_truth(queries, preds, metadata, base);
    } else if (mode == "pre_filter") {
        PreFilterExecutor ex;
        for (size_t i = 0; i < run_n; ++i) {
            results.push_back(ex.run(queries[i], preds[i], metadata, base));
        }
    } else if (mode == "post_filter" || mode == "joint_filter" || mode == "auto") {
        auto idx = build_vector_index(args);
        const auto index_path_it = args.find("vector_index_path");
        const bool has_index_path = index_path_it != args.end() && !index_path_it->second.empty();

        if (has_index_path && idx->supports_persistence()) {
            const std::string& index_path = index_path_it->second;
            if (std::filesystem::exists(index_path)) {
                idx->load(index_path);
                std::cout << "vector index loaded: " << index_path << "\n";
            } else {
                idx->build(base);
                idx->save(index_path);
                std::cout << "vector index built and saved: " << index_path << "\n";
            }
        } else {
            idx->build(base);
            if (has_index_path && !idx->supports_persistence()) {
                std::cout << "vector index persistence not supported for this --vector_index mode, ignore --vector_index_path\n";
            }
        }

        const int overfetch_k = arg_int_or(args, "overfetch_k", 200);
        JointSearchParams joint_params;
        joint_params.ef_search = arg_int_or(args, "ef_search", joint_params.ef_search);
        joint_params.bridge_budget = arg_int_or(args, "bridge_budget", joint_params.bridge_budget);
        joint_params.bridge_budget_alpha = arg_float_or(args, "bridge_alpha", joint_params.bridge_budget_alpha);
        joint_params.low_pass_ratio = arg_float_or(args, "bridge_rho", joint_params.low_pass_ratio);
        joint_params.stagnation_limit = arg_int_or(args, "bridge_tau", joint_params.stagnation_limit);
        joint_params.min_good_frontier = arg_int_or(args, "bridge_gmin", joint_params.min_good_frontier);
        joint_params.low_selectivity_threshold = arg_float_or(
            args,
            "low_selectivity_threshold",
            joint_params.low_selectivity_threshold);
        joint_params.bridge_batch_size = arg_int_or(args, "bridge_batch", joint_params.bridge_batch_size);
        joint_params.bridge_top_p0 = arg_int_or(args, "bridge_p0", joint_params.bridge_top_p0);
        joint_params.bridge_beta = arg_float_or(args, "bridge_beta", joint_params.bridge_beta);
        joint_params.bad_sample_size = arg_int_or(args, "bridge_sample", joint_params.bad_sample_size);
        joint_params.per_bad_expand_max = arg_int_or(args, "bridge_cmax", joint_params.per_bad_expand_max);
        joint_params.bad_lambda = arg_float_or(args, "bad_lambda", joint_params.bad_lambda);
        joint_params.bad_mu = arg_float_or(args, "bad_mu", joint_params.bad_mu);
        joint_params.bad_eta = arg_float_or(args, "bad_eta", joint_params.bad_eta);
        joint_params.bridge_pass_ratio = arg_float_or(args, "bridge_pass_ratio", joint_params.bridge_pass_ratio);
        joint_params.extra_entry_probe = arg_int_or(args, "extra_entry_probe", joint_params.extra_entry_probe);
        joint_params.extra_entry_count = arg_int_or(args, "extra_entry_count", joint_params.extra_entry_count);
        joint_params.upper_level_pass_bias = arg_float_or(args, "upper_level_pass_bias", joint_params.upper_level_pass_bias);
        joint_params.max_bad_heap_size = arg_int_or(args, "max_bad_heap_size", joint_params.max_bad_heap_size);
        joint_params.good_two_hop_top = arg_int_or(args, "good_two_hop_top", joint_params.good_two_hop_top);
        joint_params.good_two_hop_cap = arg_int_or(args, "good_two_hop_cap", joint_params.good_two_hop_cap);
        joint_params.adaptive_depth_stall = arg_int_or(args, "bridge_depth_stall", joint_params.adaptive_depth_stall);
        joint_params.adaptive_depth_max = arg_int_or(args, "bridge_depth_max", joint_params.adaptive_depth_max);
        joint_params.adaptive_hop_width = arg_int_or(args, "bridge_hop_width", joint_params.adaptive_hop_width);
        joint_params.reseed_stall_threshold = arg_int_or(args, "bridge_reseed_stall", joint_params.reseed_stall_threshold);
        joint_params.reseed_sample_size = arg_int_or(args, "bridge_reseed_sample", joint_params.reseed_sample_size);
        joint_params.reseed_max_rounds = arg_int_or(args, "bridge_reseed_rounds", joint_params.reseed_max_rounds);

        if (mode == "post_filter") {
            PostFilterExecutor ex(overfetch_k);
            for (size_t i = 0; i < run_n; ++i) {
                results.push_back(ex.run(queries[i], preds[i], metadata, *idx));
            }
        } else if (mode == "joint_filter") {
            if (idx->supports_joint_filter()) {
                for (size_t i = 0; i < run_n; ++i) {
                    results.push_back(run_joint_with_index(queries[i], preds[i], metadata, *idx, joint_params));
                }
            } else {
                const int bridge_budget = joint_params.bridge_budget;
                JointFilterExecutor ex(overfetch_k, bridge_budget);
                for (size_t i = 0; i < run_n; ++i) {
                    results.push_back(ex.run(queries[i], preds[i], metadata, *idx));
                }
            }
        } else {
            Planner::Config planner_cfg;
            planner_cfg.recall_weight = arg_float_or(args, "planner_recall_weight", planner_cfg.recall_weight);
            planner_cfg.latency_weight = arg_float_or(args, "planner_latency_weight", planner_cfg.latency_weight);
            planner_cfg.probe_scale = arg_float_or(args, "planner_probe_scale", planner_cfg.probe_scale);
            planner_cfg.probe_min = arg_int_or(args, "planner_probe_min", planner_cfg.probe_min);
            planner_cfg.probe_max = arg_int_or(args, "planner_probe_max", planner_cfg.probe_max);
            planner_cfg.post_target_pass_multiplier =
                arg_float_or(args, "planner_post_gamma", planner_cfg.post_target_pass_multiplier);
            planner_cfg.post_fill_threshold =
                arg_float_or(args, "planner_post_fill_threshold", planner_cfg.post_fill_threshold);
            planner_cfg.fallback_to_joint_on_shortfall =
                arg_int_or(args, "planner_fallback_joint", planner_cfg.fallback_to_joint_on_shortfall ? 1 : 0) != 0;
            planner_cfg.fallback_to_pre_on_shortfall =
                arg_int_or(args, "planner_fallback_pre", planner_cfg.fallback_to_pre_on_shortfall ? 1 : 0) != 0;
            planner_cfg.joint_template = joint_params;
            Planner planner(planner_cfg);

            const auto forced_it = args.find("force_executor");
            const bool forced = forced_it != args.end() && !forced_it->second.empty();
            const ExecutorMode forced_mode = forced ? parse_executor_mode(forced_it->second) : ExecutorMode::kJoint;

            PreFilterExecutor pre;
            const size_t alive_count = metadata.count_alive();

            for (size_t i = 0; i < run_n; ++i) {
                Planner::Decision decision;
                if (forced) {
                    decision.mode = forced_mode;
                    decision.overfetch_k = overfetch_k;
                    decision.joint_params = joint_params;
                    decision.fallback_to_joint = false;
                } else {
                    const int probe_k = planner.compute_probe_k(preds[i].topk, alive_count);
                    const auto probe_ann = idx->overfetch_search(queries[i], probe_k);
                    int pass_in_probe = 0;
                    for (const auto& r : probe_ann) {
                        if (metadata.matches(r.id, preds[i])) {
                            ++pass_in_probe;
                        }
                    }

                    const auto sel = metadata.evaluate(preds[i]).selectivity;
                    Planner::QueryFeatures f;
                    f.dataset_size = alive_count;
                    f.topk = preds[i].topk;
                    f.selectivity = sel;
                    f.probe_pass_rate =
                        static_cast<float>(pass_in_probe) / static_cast<float>(std::max(1, static_cast<int>(probe_ann.size())));
                    decision = planner.decide(f);
                }

                const ExecutorMode chosen = decision.mode;
                if (chosen == ExecutorMode::kPre) {
                    results.push_back(pre.run(queries[i], preds[i], metadata, base));
                } else if (chosen == ExecutorMode::kPost) {
                    PostFilterExecutor planned_post(std::max(preds[i].topk, decision.overfetch_k));
                    QueryRunResult rr = planned_post.run(queries[i], preds[i], metadata, *idx);
                    if (
                        decision.fallback_to_joint
                        && static_cast<int>(rr.topk.size()) < preds[i].topk) {
                        if (idx->supports_joint_filter()) {
                            QueryRunResult joint_rr =
                                run_joint_with_index(queries[i], preds[i], metadata, *idx, decision.joint_params);
                            joint_rr.latency_ms += rr.latency_ms;
                            rr = std::move(joint_rr);
                        } else {
                            JointFilterExecutor fallback_joint(
                                std::max(preds[i].topk, decision.overfetch_k),
                                decision.joint_params.bridge_budget);
                            QueryRunResult joint_rr = fallback_joint.run(queries[i], preds[i], metadata, *idx);
                            joint_rr.latency_ms += rr.latency_ms;
                            rr = std::move(joint_rr);
                        }
                    }
                    if (decision.fallback_to_pre && static_cast<int>(rr.topk.size()) < preds[i].topk) {
                        QueryRunResult pre_rr = pre.run(queries[i], preds[i], metadata, base);
                        pre_rr.latency_ms += rr.latency_ms;
                        rr = std::move(pre_rr);
                    }
                    results.push_back(std::move(rr));
                } else {
                    if (idx->supports_joint_filter()) {
                        QueryRunResult rr = run_joint_with_index(queries[i], preds[i], metadata, *idx, decision.joint_params);
                        if (decision.fallback_to_pre && static_cast<int>(rr.topk.size()) < preds[i].topk) {
                            QueryRunResult pre_rr = pre.run(queries[i], preds[i], metadata, base);
                            pre_rr.latency_ms += rr.latency_ms;
                            rr = std::move(pre_rr);
                        }
                        results.push_back(std::move(rr));
                    } else {
                        JointFilterExecutor planned_joint(
                            std::max(preds[i].topk, decision.overfetch_k),
                            decision.joint_params.bridge_budget);
                        QueryRunResult rr = planned_joint.run(queries[i], preds[i], metadata, *idx);
                        if (decision.fallback_to_pre && static_cast<int>(rr.topk.size()) < preds[i].topk) {
                            QueryRunResult pre_rr = pre.run(queries[i], preds[i], metadata, base);
                            pre_rr.latency_ms += rr.latency_ms;
                            rr = std::move(pre_rr);
                        }
                        results.push_back(std::move(rr));
                    }
                }
            }
        }
    } else {
        throw std::runtime_error("unknown run mode: " + mode);
    }

    write_results_csv(out_csv, results);
    std::cout << "run done: " << mode << " -> " << out_csv << "\n";
}

}  // namespace ppt
