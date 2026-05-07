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

QueryRunResult run_bs_with_index(
    const std::vector<float>& query,
    const QueryPredicate& pred,
    const MetadataIndex& metadata,
    const IVectorIndex& index,
    const BridgingSearchParams& params) {
    const auto t0 = std::chrono::steady_clock::now();
    auto sel = metadata.evaluate(pred);
    BridgingSearchStats stats;
    auto top = index.bridging_search(query, pred.topk, params, sel.candidate_bitmap, &stats);
    const auto t1 = std::chrono::steady_clock::now();

    QueryRunResult rr;
    rr.qid = pred.qid;
    rr.selectivity = sel.selectivity;
    rr.chosen_mode = "bs";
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
    if (k > 0 && static_cast<int>(out.size()) > k) {
        std::partial_sort(
            out.begin(),
            out.begin() + static_cast<size_t>(k),
            out.end(),
            [](const auto& a, const auto& b) { return a.distance < b.distance; });
        out.resize(static_cast<size_t>(k));
    } else {
        std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.distance < b.distance; });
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
    rr.chosen_mode = "pre_filter";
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
    rr.chosen_mode = "post_filter";
    rr.topk = std::move(filtered);
    rr.latency_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return rr;
}

QueryRunResult BSExecutor::run(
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
    rr.chosen_mode = "bs";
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
    out << "qid,selectivity,latency_ms,ids,distances,bridge_expansions,bridge_discovered_pass,chosen_mode\n";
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
        out << "\"," << r.bridge_expansions << "," << r.bridge_discovered_pass << "," << r.chosen_mode << "\n";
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
    } else if (mode == "post_filter" || mode == "bs" || mode == "auto") {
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

        // Default 0 means dynamic overfetch estimated per query.
        const int overfetch_k = arg_int_or(args, "overfetch_k", 0);
        BridgingSearchParams bs_params;
        bs_params.ef_search = arg_int_or(args, "ef_search", 0);
        bs_params.bridge_budget = arg_int_or(args, "bridge_budget", bs_params.bridge_budget);
        bs_params.bridge_budget_alpha = arg_float_or(args, "bridge_alpha", bs_params.bridge_budget_alpha);
        bs_params.low_pass_ratio = arg_float_or(args, "bridge_rho", bs_params.low_pass_ratio);
        bs_params.stagnation_limit = arg_int_or(args, "bridge_tau", bs_params.stagnation_limit);
        bs_params.min_good_frontier = arg_int_or(args, "bridge_gmin", bs_params.min_good_frontier);
        bs_params.low_selectivity_threshold = arg_float_or(
            args,
            "low_selectivity_threshold",
            bs_params.low_selectivity_threshold);
        bs_params.bridge_batch_size = arg_int_or(args, "bridge_batch", bs_params.bridge_batch_size);
        bs_params.bridge_top_p0 = arg_int_or(args, "bridge_p0", bs_params.bridge_top_p0);
        bs_params.bridge_expand_pass_ratio = arg_float_or(args, "bridge_expand_pass_ratio", bs_params.bridge_expand_pass_ratio);
        bs_params.bad_sample_size = arg_int_or(args, "bridge_sample", bs_params.bad_sample_size);
        bs_params.per_bad_expand_max = arg_int_or(args, "bridge_cmax", bs_params.per_bad_expand_max);
        bs_params.bad_beta = arg_float_or(args, "bad_beta", bs_params.bad_beta);
        bs_params.bad_gamma = arg_float_or(args, "bad_gamma", bs_params.bad_gamma);
        bs_params.bad_theta = arg_float_or(args, "bad_theta", bs_params.bad_theta);
        bs_params.bridge_pass_ratio = arg_float_or(args, "bridge_pass_ratio", bs_params.bridge_pass_ratio);
        bs_params.extra_entry_probe = arg_int_or(args, "extra_entry_probe", bs_params.extra_entry_probe);
        bs_params.extra_entry_count = arg_int_or(args, "extra_entry_count", bs_params.extra_entry_count);
        bs_params.upper_level_pass_bias = arg_float_or(args, "upper_level_pass_bias", bs_params.upper_level_pass_bias);
        bs_params.max_bad_heap_size = arg_int_or(args, "max_bad_heap_size", bs_params.max_bad_heap_size);
        bs_params.good_two_hop_top = arg_int_or(args, "good_two_hop_top", bs_params.good_two_hop_top);
        bs_params.good_two_hop_cap = arg_int_or(args, "good_two_hop_cap", bs_params.good_two_hop_cap);
        bs_params.adaptive_depth_stall = arg_int_or(args, "bridge_depth_stall", bs_params.adaptive_depth_stall);
        bs_params.adaptive_depth_max = arg_int_or(args, "bridge_depth_max", bs_params.adaptive_depth_max);
        bs_params.adaptive_hop_width = arg_int_or(args, "bridge_hop_width", bs_params.adaptive_hop_width);
        bs_params.reseed_stall_threshold = arg_int_or(args, "bridge_reseed_stall", bs_params.reseed_stall_threshold);
        bs_params.reseed_sample_size = arg_int_or(args, "bridge_reseed_sample", bs_params.reseed_sample_size);
        bs_params.reseed_max_rounds = arg_int_or(args, "bridge_reseed_rounds", bs_params.reseed_max_rounds);

        if (mode == "post_filter") {
            Planner planner(Planner::Config{});
            for (size_t i = 0; i < run_n; ++i) {
                int query_overfetch_k = overfetch_k;
                if (query_overfetch_k <= 0) {
                    const auto sel = metadata.evaluate(preds[i]);
                    query_overfetch_k = planner.estimate_overfetch_k(preds[i].topk, base.size(), sel.selectivity);
                }
                PostFilterExecutor ex(std::max(1, query_overfetch_k));
                results.push_back(ex.run(queries[i], preds[i], metadata, *idx));
            }
        } else if (mode == "bs") {
            if (idx->supports_bridging_search()) {
                for (size_t i = 0; i < run_n; ++i) {
                    results.push_back(run_bs_with_index(queries[i], preds[i], metadata, *idx, bs_params));
                }
            } else {
                const int bridge_budget = bs_params.bridge_budget;
                BSExecutor ex(overfetch_k, bridge_budget);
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
            planner_cfg.post_gamma_min = arg_float_or(args, "planner_post_gamma_min", planner_cfg.post_gamma_min);
            planner_cfg.post_gamma_max = arg_float_or(args, "planner_post_gamma_max", planner_cfg.post_gamma_max);
            planner_cfg.post_gamma_selectivity_scale =
                arg_float_or(args, "planner_post_gamma_scale", planner_cfg.post_gamma_selectivity_scale);
            planner_cfg.post_fill_threshold =
                arg_float_or(args, "planner_post_fill_threshold", planner_cfg.post_fill_threshold);
            planner_cfg.post_fill_threshold_min =
                arg_float_or(args, "planner_post_fill_min", planner_cfg.post_fill_threshold_min);
            planner_cfg.post_fill_threshold_max =
                arg_float_or(args, "planner_post_fill_max", planner_cfg.post_fill_threshold_max);
            planner_cfg.post_fill_selectivity_center =
                arg_float_or(args, "planner_post_fill_center", planner_cfg.post_fill_selectivity_center);
            planner_cfg.post_fill_selectivity_scale =
                arg_float_or(args, "planner_post_fill_scale", planner_cfg.post_fill_selectivity_scale);
            planner_cfg.fallback_to_bs_on_shortfall =
                arg_int_or(args, "planner_fallback_bs", planner_cfg.fallback_to_bs_on_shortfall ? 1 : 0) != 0;
            planner_cfg.fallback_to_pre_on_shortfall =
                arg_int_or(args, "planner_fallback_pre", planner_cfg.fallback_to_pre_on_shortfall ? 1 : 0) != 0;
            planner_cfg.pre_candidate_threshold =
                arg_int_or(args, "planner_pre_candidate_threshold", planner_cfg.pre_candidate_threshold);
            planner_cfg.pre_candidate_threshold_ratio =
                arg_float_or(args, "planner_pre_candidate_ratio", planner_cfg.pre_candidate_threshold_ratio);
            planner_cfg.pre_candidate_threshold_min =
                arg_int_or(args, "planner_pre_candidate_min", planner_cfg.pre_candidate_threshold_min);
            planner_cfg.pre_candidate_threshold_max =
                arg_int_or(args, "planner_pre_candidate_max", planner_cfg.pre_candidate_threshold_max);
            planner_cfg.bs_template = bs_params;
            Planner planner(planner_cfg);

            const auto forced_it = args.find("force_executor");
            const bool forced = forced_it != args.end() && !forced_it->second.empty();
            const ExecutorMode forced_mode = forced ? parse_executor_mode(forced_it->second) : ExecutorMode::kBS;
            const size_t alive_count = metadata.count_alive();

            for (size_t i = 0; i < run_n; ++i) {
                const auto eval_t0 = std::chrono::steady_clock::now();
                const auto sel = metadata.evaluate(preds[i]);
                const auto eval_t1 = std::chrono::steady_clock::now();

                Planner::Decision decision;
                std::vector<SearchResult> probe_ann;
                int probe_search_k = 0;
                if (forced) {
                    decision.mode = forced_mode;
                    decision.overfetch_k = overfetch_k;
                    decision.bs_params = bs_params;
                    decision.fallback_to_bs = false;
                    decision.fallback_to_pre = false;
                } else {
                    if (planner.should_route_pre_without_probe(alive_count, sel.selectivity)) {
                        decision.mode = ExecutorMode::kPre;
                        decision.overfetch_k = overfetch_k;
                        decision.bs_params = bs_params;
                        decision.fallback_to_bs = false;
                        decision.fallback_to_pre = false;
                    } else {
                        const int probe_k = planner.compute_probe_k(preds[i].topk, alive_count);
                        const int overfetch_est =
                            planner.estimate_overfetch_k(preds[i].topk, alive_count, sel.selectivity);
                        probe_search_k = std::max(probe_k, overfetch_est);
                        probe_ann = idx->overfetch_search(queries[i], probe_search_k);

                        int pass_in_probe = 0;
                        for (const auto& r : probe_ann) {
                            if (metadata.matches(r.id, preds[i])) {
                                ++pass_in_probe;
                            }
                        }

                        Planner::QueryFeatures f;
                        f.dataset_size = alive_count;
                        f.topk = preds[i].topk;
                        f.selectivity = sel.selectivity;
                        f.probe_pass_rate = static_cast<float>(pass_in_probe)
                            / static_cast<float>(std::max(1, static_cast<int>(probe_ann.size())));
                        decision = planner.decide(f);

                        // Scheme A: do not fallback to BS after post shortfall.
                        decision.fallback_to_bs = false;
                        decision.fallback_to_pre = true;
                    }
                }

                const ExecutorMode chosen = decision.mode;
                QueryRunResult rr;
                rr.qid = preds[i].qid;
                rr.selectivity = sel.selectivity;
                rr.chosen_mode = to_string(chosen);
                const auto exec_t0 = std::chrono::steady_clock::now();

                if (chosen == ExecutorMode::kPre) {
                    rr.topk = topk_exact(queries[i], sel.candidate_ids, base, preds[i].topk);
                } else if (chosen == ExecutorMode::kPost) {
                    const int planned_k = std::max(preds[i].topk, decision.overfetch_k);
                    const std::vector<SearchResult>* ann_ptr = nullptr;
                    std::vector<SearchResult> ann_local;
                    if (!probe_ann.empty() && probe_search_k >= planned_k) {
                        ann_ptr = &probe_ann;
                    } else {
                        ann_local = idx->overfetch_search(queries[i], planned_k);
                        ann_ptr = &ann_local;
                    }

                    rr.topk.reserve(static_cast<size_t>(preds[i].topk));
                    for (const auto& r : *ann_ptr) {
                        if (metadata.matches(r.id, preds[i])) {
                            rr.topk.push_back(r);
                            if (static_cast<int>(rr.topk.size()) >= preds[i].topk) {
                                break;
                            }
                        }
                    }

                    if (
                        decision.fallback_to_bs
                        && static_cast<int>(rr.topk.size()) < preds[i].topk) {
                        if (idx->supports_bridging_search()) {
                            BridgingSearchStats stats;
                            rr.topk = idx->bridging_search(
                                queries[i],
                                preds[i].topk,
                                decision.bs_params,
                                sel.candidate_bitmap,
                                &stats);
                            rr.bridge_expansions = stats.bridge_expansions;
                            rr.bridge_discovered_pass = stats.bridge_discovered_pass;
                        } else {
                            const int fetch_k = std::max(planned_k, preds[i].topk + decision.bs_params.bridge_budget);
                            const auto ann = idx->overfetch_search(queries[i], fetch_k);
                            std::vector<SearchResult> good;
                            good.reserve(static_cast<size_t>(preds[i].topk));
                            std::vector<SearchResult> bad;
                            bad.reserve(static_cast<size_t>(decision.bs_params.bridge_budget));

                            for (const auto& r : ann) {
                                if (metadata.matches(r.id, preds[i])) {
                                    good.push_back(r);
                                    if (static_cast<int>(good.size()) >= preds[i].topk) {
                                        break;
                                    }
                                    continue;
                                }
                                if (static_cast<int>(bad.size()) < decision.bs_params.bridge_budget) {
                                    bad.push_back(r);
                                }
                            }

                            if (static_cast<int>(good.size()) < preds[i].topk && !bad.empty()) {
                                for (const auto& r : ann) {
                                    if (metadata.matches(r.id, preds[i])) {
                                        continue;
                                    }
                                    if (
                                        std::find_if(
                                            bad.begin(),
                                            bad.end(),
                                            [&](const SearchResult& x) { return x.id == r.id; }) != bad.end()) {
                                        continue;
                                    }
                                    if (static_cast<int>(bad.size()) >= decision.bs_params.bridge_budget) {
                                        break;
                                    }
                                    bad.push_back(r);
                                }
                            }

                            rr.topk = std::move(good);
                        }
                    }
                    if (decision.fallback_to_pre && static_cast<int>(rr.topk.size()) < preds[i].topk) {
                        rr.topk = topk_exact(queries[i], sel.candidate_ids, base, preds[i].topk);
                        rr.bridge_expansions = 0;
                        rr.bridge_discovered_pass = 0;
                    }
                } else {
                    if (idx->supports_bridging_search()) {
                        BridgingSearchStats stats;
                        rr.topk = idx->bridging_search(
                            queries[i],
                            preds[i].topk,
                            decision.bs_params,
                            sel.candidate_bitmap,
                            &stats);
                        rr.bridge_expansions = stats.bridge_expansions;
                        rr.bridge_discovered_pass = stats.bridge_discovered_pass;
                        if (decision.fallback_to_pre && static_cast<int>(rr.topk.size()) < preds[i].topk) {
                            rr.topk = topk_exact(queries[i], sel.candidate_ids, base, preds[i].topk);
                            rr.bridge_expansions = 0;
                            rr.bridge_discovered_pass = 0;
                        }
                    } else {
                        const int planned_k = std::max(preds[i].topk, decision.overfetch_k);
                        const int fetch_k = std::max(planned_k, preds[i].topk + decision.bs_params.bridge_budget);
                        const auto ann = idx->overfetch_search(queries[i], fetch_k);

                        std::vector<SearchResult> good;
                        good.reserve(static_cast<size_t>(preds[i].topk));
                        std::vector<SearchResult> bad;
                        bad.reserve(static_cast<size_t>(decision.bs_params.bridge_budget));

                        for (const auto& r : ann) {
                            if (metadata.matches(r.id, preds[i])) {
                                good.push_back(r);
                                if (static_cast<int>(good.size()) >= preds[i].topk) {
                                    break;
                                }
                                continue;
                            }
                            if (static_cast<int>(bad.size()) < decision.bs_params.bridge_budget) {
                                bad.push_back(r);
                            }
                        }

                        if (static_cast<int>(good.size()) < preds[i].topk && !bad.empty()) {
                            for (const auto& r : ann) {
                                if (metadata.matches(r.id, preds[i])) {
                                    continue;
                                }
                                if (
                                    std::find_if(
                                        bad.begin(),
                                        bad.end(),
                                        [&](const SearchResult& x) { return x.id == r.id; }) != bad.end()) {
                                    continue;
                                }
                                if (static_cast<int>(bad.size()) >= decision.bs_params.bridge_budget) {
                                    break;
                                }
                                bad.push_back(r);
                            }
                        }

                        rr.topk = std::move(good);
                        if (decision.fallback_to_pre && static_cast<int>(rr.topk.size()) < preds[i].topk) {
                            rr.topk = topk_exact(queries[i], sel.candidate_ids, base, preds[i].topk);
                            rr.bridge_expansions = 0;
                            rr.bridge_discovered_pass = 0;
                        }
                    }
                }

                const auto exec_t1 = std::chrono::steady_clock::now();
                rr.latency_ms = std::chrono::duration<double, std::milli>(eval_t1 - eval_t0).count()
                    + std::chrono::duration<double, std::milli>(exec_t1 - exec_t0).count();
                results.push_back(std::move(rr));
            }
        }
    } else {
        throw std::runtime_error("unknown run mode: " + mode);
    }

    write_results_csv(out_csv, results);
    std::cout << "run done: " << mode << " -> " << out_csv << "\n";
}

}  // namespace ppt
