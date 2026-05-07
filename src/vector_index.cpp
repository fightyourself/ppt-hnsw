#include "vector_index.hpp"

#include "metadata.hpp"

#include <cstring>
#include <fstream>
#include <random>

#include "hnswlib/hnswalg.h"
#include "hnswlib/space_l2.h"

#ifdef USE_FAISS
#include <faiss/IndexHNSW.h>
#include <faiss/index_io.h>
#endif

namespace ppt {

namespace {

using HnswSpace = hnswlib::L2Space;
using HnswIndex = hnswlib::HierarchicalNSW<float>;

struct MinCandidate {
    float distance;
    hnswlib::tableint id;
};

struct MinCandidateCmp {
    bool operator()(const MinCandidate& a, const MinCandidate& b) const {
        return a.distance > b.distance;
    }
};

struct MaxBridgeCandidate {
    float score;
    float distance;
    hnswlib::tableint id;
};

struct MaxBridgeCandidateCmp {
    bool operator()(const MaxBridgeCandidate& a, const MaxBridgeCandidate& b) const {
        return a.score < b.score;
    }
};

struct NodeStats {
    float pass_rate = 0.0f;
    float novelty = 0.0f;
};

std::string hnsw_meta_path(const std::string& path) {
    return path + ".meta";
}

}  // namespace

static int arg_int_or(const std::unordered_map<std::string, std::string>& args, const std::string& key, int def) {
    const auto it = args.find(key);
    return it == args.end() ? def : std::stoi(it->second);
}

void IVectorIndex::save(const std::string& path) const {
    throw std::runtime_error("current vector index does not support save: " + path);
}

void IVectorIndex::load(const std::string& path) {
    throw std::runtime_error("current vector index does not support load: " + path);
}

std::vector<SearchResult> IVectorIndex::bridging_search(
    const std::vector<float>&,
    int,
    const BridgingSearchParams&,
    const Bitmap&,
    BridgingSearchStats*) const {
    throw std::runtime_error("current vector index does not support bridging_search");
}

void BruteForceIndex::build(const std::vector<std::vector<float>>& vectors) { vectors_ = vectors; }

std::vector<SearchResult> BruteForceIndex::search(const std::vector<float>& query, int k) const {
    return overfetch_search(query, k);
}

std::vector<SearchResult> BruteForceIndex::overfetch_search(const std::vector<float>& query, int overfetch_k) const {
    std::vector<SearchResult> all;
    all.reserve(vectors_.size());
    for (size_t i = 0; i < vectors_.size(); ++i) {
        all.push_back({static_cast<int>(i), l2_distance_sq(query, vectors_[i])});
    }
    std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) { return a.distance < b.distance; });
    if (static_cast<int>(all.size()) > overfetch_k) {
        all.resize(static_cast<size_t>(overfetch_k));
    }
    return all;
}

HnswlibBSIndex::HnswlibBSIndex(int M, int ef_construction, int ef_search)
    : M_(M), ef_construction_(ef_construction), ef_search_(ef_search), dim_(0) {}

HnswlibBSIndex::~HnswlibBSIndex() = default;

void HnswlibBSIndex::build(const std::vector<std::vector<float>>& vectors) {
    if (vectors.empty()) {
        throw std::runtime_error("empty vector dataset");
    }
    vectors_ = vectors;
    dim_ = static_cast<int>(vectors[0].size());
    for (const auto& v : vectors) {
        if (static_cast<int>(v.size()) != dim_) {
            throw std::runtime_error("vector dim mismatch while building hnswlib index");
        }
    }

    auto space = std::make_shared<HnswSpace>(static_cast<size_t>(dim_));
    auto index = std::make_shared<HnswIndex>(
        space.get(),
        vectors_.size(),
        static_cast<size_t>(M_),
        static_cast<size_t>(ef_construction_));
    index->setEf(static_cast<size_t>(ef_search_));

    for (size_t i = 0; i < vectors_.size(); ++i) {
        index->addPoint(vectors_[i].data(), i);
    }

    space_ = std::move(space);
    index_ = std::move(index);
}

std::vector<SearchResult> HnswlibBSIndex::search(const std::vector<float>& query, int k) const {
    return overfetch_search(query, k);
}

std::vector<SearchResult> HnswlibBSIndex::overfetch_search(const std::vector<float>& query, int overfetch_k) const {
    auto* idx = static_cast<HnswIndex*>(index_.get());
    if (!idx) {
        throw std::runtime_error("hnswlib index not built");
    }
    if (static_cast<int>(query.size()) != dim_) {
        throw std::runtime_error("query dim mismatch in hnswlib search");
    }

    auto pq = idx->searchKnn(query.data(), static_cast<size_t>(overfetch_k));
    std::vector<SearchResult> out;
    out.reserve(pq.size());
    while (!pq.empty()) {
        const auto p = pq.top();
        pq.pop();
        out.push_back({static_cast<int>(p.second), p.first});
    }
    std::reverse(out.begin(), out.end());
    return out;
}

std::vector<SearchResult> HnswlibBSIndex::bridging_search(
    const std::vector<float>& query,
    int k,
    const BridgingSearchParams& params,
    const Bitmap& candidate_bitmap,
    BridgingSearchStats* stats) const {
    auto* idx = static_cast<HnswIndex*>(index_.get());
    if (!idx) {
        throw std::runtime_error("hnswlib index not built");
    }
    if (static_cast<int>(query.size()) != dim_) {
        throw std::runtime_error("query dim mismatch in hnswlib bridging search");
    }
    if (idx->cur_element_count == 0) {
        return {};
    }

    const int ef = std::max(k, params.ef_search);
    const int budget_from_alpha = std::max(1, static_cast<int>(params.bridge_budget_alpha * static_cast<float>(ef)));
    const int max_bridge_ops = std::max(0, std::min(params.bridge_budget, budget_from_alpha));
    const int bad_heap_cap = params.max_bad_heap_size > 0 ? params.max_bad_heap_size : ef * 4;

    std::priority_queue<MinCandidate, std::vector<MinCandidate>, MinCandidateCmp> good_frontier;
    std::priority_queue<MaxBridgeCandidate, std::vector<MaxBridgeCandidate>, MaxBridgeCandidateCmp> bad_frontier;
    std::priority_queue<std::pair<float, int>> good_results;

    auto* visited_list = idx->visited_list_pool_->getFreeVisitedList();
    auto* visited = visited_list->mass;
    const auto visit_tag = visited_list->curV;

    if (stats) {
        stats->bridge_expansions = 0;
        stats->bridge_discovered_pass = 0;
    }

    std::unordered_map<hnswlib::tableint, int> bad_expand_count;
    std::unordered_set<int> bridge_found_ids;

    auto list_neighbors = [&](hnswlib::tableint node) {
        auto* links0 = reinterpret_cast<unsigned int*>(idx->get_linklist0(node));
        const int sz0 = idx->getListCount(links0);
        auto* neighbors = reinterpret_cast<hnswlib::tableint*>(links0 + 1);
        std::vector<hnswlib::tableint> out;
        out.reserve(static_cast<size_t>(std::max(0, sz0)));
        for (int i = 0; i < sz0; ++i) {
            out.push_back(neighbors[i]);
        }
        return out;
    };

    auto estimate_stats = [&](hnswlib::tableint node) {
        NodeStats ns;
        const auto neighbors = list_neighbors(node);
        const int sample_n = std::max(1, std::min(static_cast<int>(neighbors.size()), params.bad_sample_size));
        int pass = 0;
        int unseen = 0;
        for (int i = 0; i < sample_n; ++i) {
            const hnswlib::tableint cand = neighbors[static_cast<size_t>(i)];
            const int object_id = static_cast<int>(idx->getExternalLabel(cand));
            if (object_id >= 0 && candidate_bitmap.test(static_cast<size_t>(object_id))) {
                ++pass;
            }
            if (visited[cand] != visit_tag) {
                ++unseen;
            }
        }
        ns.pass_rate = static_cast<float>(pass) / static_cast<float>(sample_n);
        ns.novelty = static_cast<float>(unseen) / static_cast<float>(sample_n);
        return ns;
    };

    auto push_bad_candidate = [&](hnswlib::tableint node, float dist) {
        const int expanded = bad_expand_count[node];
        if (expanded >= params.per_bad_expand_max) {
            return;
        }
        if (static_cast<int>(bad_frontier.size()) >= bad_heap_cap) {
            return;
        }
        const NodeStats ns = estimate_stats(node);
        const float score = -dist + params.bad_beta * ns.pass_rate + params.bad_gamma * ns.novelty
            - params.bad_theta * static_cast<float>(expanded);
        bad_frontier.push({score, dist, node});
    };

    float best_good_distance = std::numeric_limits<float>::max();

    auto try_push_good = [&](hnswlib::tableint node, float dist, bool from_bridge) {
        const int object_id = static_cast<int>(idx->getExternalLabel(node));
        if (object_id < 0 || !candidate_bitmap.test(static_cast<size_t>(object_id))) {
            return false;
        }
        const float current_lower_bound = good_results.empty() ? std::numeric_limits<float>::max() : good_results.top().first;
        if (static_cast<int>(good_results.size()) >= ef && dist >= current_lower_bound) {
            return false;
        }
        good_frontier.push({dist, node});
        good_results.emplace(dist, object_id);
        if (static_cast<int>(good_results.size()) > ef) {
            good_results.pop();
        }
        if (dist < best_good_distance) {
            best_good_distance = dist;
        }
        if (from_bridge && bridge_found_ids.insert(object_id).second && stats) {
            ++stats->bridge_discovered_pass;
        }
        return true;
    };

    auto maybe_push_from_one_hop = [&](hnswlib::tableint cand, bool from_bridge) {
        if (visited[cand] == visit_tag) {
            return;
        }
        visited[cand] = visit_tag;
        const float d = idx->fstdistfunc_(query.data(), idx->getDataByInternalId(cand), idx->dist_func_param_);
        if (try_push_good(cand, d, from_bridge)) {
            return;
        }
        push_bad_candidate(cand, d);
    };

    auto local_pass_ratio = [&](hnswlib::tableint node) {
        return estimate_stats(node).pass_rate;
    };

    hnswlib::tableint curr = idx->enterpoint_node_;
    float curr_dist = idx->fstdistfunc_(query.data(), idx->getDataByInternalId(curr), idx->dist_func_param_);

    for (int level = idx->maxlevel_; level > 0; --level) {
        bool changed = true;
        while (changed) {
            changed = false;
            auto* links = reinterpret_cast<unsigned int*>(idx->get_linklist(curr, level));
            const int sz = idx->getListCount(links);
            auto* neighbors = reinterpret_cast<hnswlib::tableint*>(links + 1);
            for (int i = 0; i < sz; ++i) {
                const hnswlib::tableint cand = neighbors[i];
                const float d = idx->fstdistfunc_(query.data(), idx->getDataByInternalId(cand), idx->dist_func_param_);
                if (d < curr_dist) {
                    curr_dist = d;
                    curr = cand;
                    changed = true;
                }
            }
        }
        if (params.upper_level_pass_bias > 0.0f) {
            float best_pass_dist = std::numeric_limits<float>::max();
            hnswlib::tableint best_pass_id = -1;
            auto* links2 = reinterpret_cast<unsigned int*>(idx->get_linklist(curr, level));
            const int sz2 = idx->getListCount(links2);
            auto* nbrs2 = reinterpret_cast<hnswlib::tableint*>(links2 + 1);
            for (int i = 0; i < sz2; ++i) {
                const hnswlib::tableint cand = nbrs2[i];
                const float d = idx->fstdistfunc_(query.data(), idx->getDataByInternalId(cand), idx->dist_func_param_);
                const int cand_label = static_cast<int>(idx->getExternalLabel(cand));
                if (cand_label >= 0 && static_cast<size_t>(cand_label) < candidate_bitmap.size()
                    && candidate_bitmap.test(static_cast<size_t>(cand_label)) && d < best_pass_dist) {
                    best_pass_dist = d;
                    best_pass_id = cand;
                }
            }
            if (best_pass_id >= 0 && best_pass_id != curr
                && best_pass_dist < curr_dist * (1.0f + params.upper_level_pass_bias)) {
                curr_dist = best_pass_dist;
                curr = best_pass_id;
            }
        }
    }

    const int entry_label = static_cast<int>(idx->getExternalLabel(curr));
    if (entry_label >= 0 && static_cast<size_t>(entry_label) < candidate_bitmap.size()
        && candidate_bitmap.test(static_cast<size_t>(entry_label))) {
        try_push_good(curr, curr_dist, false);
    } else {
        push_bad_candidate(curr, curr_dist);
    }
    visited[curr] = visit_tag;

    if (params.extra_entry_probe > 0 && params.extra_entry_count > 0 && good_frontier.empty()) {
        const int probe_k = std::min(params.extra_entry_probe, static_cast<int>(idx->cur_element_count));
        auto probe_pq = idx->searchKnn(query.data(), static_cast<size_t>(probe_k));
        int entries_added = 0;
        while (!probe_pq.empty() && entries_added < params.extra_entry_count) {
            const auto p = probe_pq.top();
            probe_pq.pop();
            const hnswlib::tableint probe_id = static_cast<hnswlib::tableint>(p.second);
            if (visited[probe_id] == visit_tag) {
                continue;
            }
            visited[probe_id] = visit_tag;
            const float d = static_cast<float>(p.first);
            const int label = static_cast<int>(idx->getExternalLabel(probe_id));
            if (label >= 0 && static_cast<size_t>(label) < candidate_bitmap.size()
                && candidate_bitmap.test(static_cast<size_t>(label))) {
                try_push_good(probe_id, d, false);
                ++entries_added;
            } else {
                push_bad_candidate(probe_id, d);
            }
        }
    }

    const float query_selectivity =
        candidate_bitmap.size() == 0 ? 0.0f : static_cast<float>(candidate_bitmap.count()) / static_cast<float>(candidate_bitmap.size());

    int stagnation_count = 0;
    int bridge_ops = 0;
    int good_empty_rounds = 0;
    int total_iterations = 0;
    const int max_iterations = ef * 4;
    int consecutive_bridge_failures = 0;
    int reseed_rounds = 0;

    uint32_t query_seed = 2166136261u;
    for (float value : query) {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        query_seed ^= bits;
        query_seed *= 16777619u;
    }
    query_seed ^= static_cast<uint32_t>(idx->cur_element_count);
    std::mt19937 rng(query_seed);
    std::uniform_int_distribution<int> id_sampler(0, static_cast<int>(idx->cur_element_count - 1));

    auto deep_bridge_expand = [&](hnswlib::tableint seed, int max_depth) {
        bool found_pass = false;
        std::vector<hnswlib::tableint> frontier{seed};
        const int hop_width = std::max(1, params.adaptive_hop_width);

        for (int depth = 1; depth <= max_depth && !frontier.empty(); ++depth) {
            std::vector<MinCandidate> candidates;
            for (hnswlib::tableint node : frontier) {
                const auto neighbors = list_neighbors(node);
                for (hnswlib::tableint cand : neighbors) {
                    if (visited[cand] == visit_tag) {
                        continue;
                    }
                    const float d = idx->fstdistfunc_(query.data(), idx->getDataByInternalId(cand), idx->dist_func_param_);
                    candidates.push_back({d, cand});
                }
            }

            if (candidates.empty()) {
                break;
            }

            std::sort(candidates.begin(), candidates.end(), [](const MinCandidate& a, const MinCandidate& b) {
                return a.distance < b.distance;
            });
            const int keep = std::min(static_cast<int>(candidates.size()), hop_width);
            candidates.resize(static_cast<size_t>(keep));

            std::vector<hnswlib::tableint> next_frontier;
            next_frontier.reserve(candidates.size());
            for (const auto& cand : candidates) {
                if (visited[cand.id] == visit_tag) {
                    continue;
                }
                visited[cand.id] = visit_tag;
                if (try_push_good(cand.id, cand.distance, true)) {
                    found_pass = true;
                    continue;
                }
                push_bad_candidate(cand.id, cand.distance);
                if (depth < max_depth) {
                    const NodeStats ns = estimate_stats(cand.id);
                    if (query_selectivity <= params.low_selectivity_threshold || ns.pass_rate >= params.bridge_pass_ratio * 0.5f) {
                        next_frontier.push_back(cand.id);
                    }
                }
            }
            frontier = std::move(next_frontier);
        }
        return found_pass;
    };

    auto try_reseed = [&]() {
        if (reseed_rounds >= std::max(0, params.reseed_max_rounds)) {
            return false;
        }
        if (consecutive_bridge_failures < std::max(1, params.reseed_stall_threshold)) {
            return false;
        }

        bool added = false;
        const int samples = std::max(1, params.reseed_sample_size);
        for (int s = 0; s < samples; ++s) {
            const auto cand = static_cast<hnswlib::tableint>(id_sampler(rng));
            if (visited[cand] == visit_tag) {
                continue;
            }
            visited[cand] = visit_tag;
            const float d = idx->fstdistfunc_(query.data(), idx->getDataByInternalId(cand), idx->dist_func_param_);
            if (try_push_good(cand, d, true)) {
                added = true;
            } else {
                push_bad_candidate(cand, d);
                const NodeStats ns = estimate_stats(cand);
                added = added || ns.pass_rate >= params.bridge_pass_ratio;
            }
        }

        ++reseed_rounds;
        if (added) {
            consecutive_bridge_failures = 0;
        }
        return added;
    };

    while (!good_frontier.empty() || !bad_frontier.empty()) {
        if (++total_iterations > max_iterations) {
            break;
        }
        const float lower_bound = good_results.empty() ? std::numeric_limits<float>::max() : good_results.top().first;

        bool trigger_bridge = false;
        if (good_frontier.empty()) {
            trigger_bridge = true;
            ++good_empty_rounds;
        } else {
            good_empty_rounds = 0;
            trigger_bridge = static_cast<int>(good_frontier.size()) < params.min_good_frontier
                || stagnation_count >= params.stagnation_limit
                || query_selectivity <= params.low_selectivity_threshold;
            if (!trigger_bridge && !bad_frontier.empty() && bridge_ops < max_bridge_ops) {
                const MaxBridgeCandidate best_bridge = bad_frontier.top();
                const float bridge_potential = best_bridge.score;
                const float good_best = good_frontier.top().distance;
                if (bridge_potential > -good_best * 0.5f) {
                    trigger_bridge = true;
                }
            }
        }

        if (trigger_bridge && bridge_ops < max_bridge_ops && !bad_frontier.empty()) {
            const float before_bridge_best = best_good_distance;
            const int batch = std::max(1, params.bridge_batch_size);
            bool found_pass_in_bridge = false;
            for (int i = 0; i < batch && bridge_ops < max_bridge_ops && !bad_frontier.empty(); ++i) {
                const MaxBridgeCandidate bridge_node = bad_frontier.top();
                bad_frontier.pop();

                int& expanded = bad_expand_count[bridge_node.id];
                if (expanded >= params.per_bad_expand_max) {
                    continue;
                }
                ++expanded;
                ++bridge_ops;
                if (stats) {
                    ++stats->bridge_expansions;
                }

                const NodeStats bridge_stat = estimate_stats(bridge_node.id);
                const float one_hop_scale = std::max(0.0f, std::min(1.0f, params.bridge_expand_pass_ratio + bridge_stat.pass_rate));
                const int one_hop_take = std::max(1, static_cast<int>(params.bridge_top_p0 * one_hop_scale));

                const auto first_hop = list_neighbors(bridge_node.id);
                std::vector<MinCandidate> ranked_first;
                ranked_first.reserve(first_hop.size());
                for (hnswlib::tableint n1 : first_hop) {
                    const float d1 = idx->fstdistfunc_(query.data(), idx->getDataByInternalId(n1), idx->dist_func_param_);
                    ranked_first.push_back({d1, n1});
                }
                std::sort(ranked_first.begin(), ranked_first.end(), [](const MinCandidate& a, const MinCandidate& b) {
                    return a.distance < b.distance;
                });
                if (static_cast<int>(ranked_first.size()) > one_hop_take) {
                    ranked_first.resize(static_cast<size_t>(one_hop_take));
                }

                const int adaptive_max = std::max(2, params.adaptive_depth_max);
                const int depth_stall = std::max(1, params.adaptive_depth_stall);
                const int depth_bonus = consecutive_bridge_failures / depth_stall;
                const int bridge_depth = std::min(adaptive_max, 2 + depth_bonus);

                for (const auto& first : ranked_first) {
                    const float before = best_good_distance;
                    maybe_push_from_one_hop(first.id, true);
                    if (best_good_distance + 1e-6f < before) {
                        found_pass_in_bridge = true;
                    }
                    if (deep_bridge_expand(first.id, bridge_depth)) {
                        found_pass_in_bridge = true;
                    }
                }
            }
            if (best_good_distance + 1e-6f < before_bridge_best) {
                stagnation_count = 0;
            }
            if (found_pass_in_bridge) {
                consecutive_bridge_failures = 0;
            } else {
                ++consecutive_bridge_failures;
                if (good_frontier.empty()) {
                    try_reseed();
                }
            }
            if (good_frontier.empty() && bridge_ops >= max_bridge_ops) {
                break;
            }
            continue;
        }

        if (good_frontier.empty()) {
            if (bad_frontier.empty()) {
                if (try_reseed()) {
                    continue;
                }
                break;
            }
            if (bridge_ops >= max_bridge_ops) {
                const MaxBridgeCandidate residual = bad_frontier.top();
                bad_frontier.pop();
                int& residual_exp = bad_expand_count[residual.id];
                if (residual_exp < params.per_bad_expand_max * 2) {
                    ++residual_exp;
                    const auto residual_nbrs = list_neighbors(residual.id);
                    for (hnswlib::tableint n1 : residual_nbrs) {
                        if (visited[n1] == visit_tag) {
                            continue;
                        }
                        visited[n1] = visit_tag;
                        const float d1 = idx->fstdistfunc_(query.data(), idx->getDataByInternalId(n1), idx->dist_func_param_);
                        try_push_good(n1, d1, true);
                    }
                }
                if (bad_frontier.empty()) {
                    break;
                }
                continue;
            }
            break;
        }

        const MinCandidate cur = good_frontier.top();
        good_frontier.pop();
        if (static_cast<int>(good_results.size()) >= ef && cur.distance > lower_bound) {
            continue;
        }

        if (local_pass_ratio(cur.id) < params.low_pass_ratio) {
            trigger_bridge = true;
        }

        auto* links0 = reinterpret_cast<unsigned int*>(idx->get_linklist0(cur.id));
        const int sz0 = idx->getListCount(links0);
        auto* neighbors = reinterpret_cast<hnswlib::tableint*>(links0 + 1);
        const float before_good_best = best_good_distance;
        std::vector<MinCandidate> ranked_one_hop;
        ranked_one_hop.reserve(static_cast<size_t>(std::max(0, sz0)));

        for (int i = 0; i < sz0; ++i) {
            const hnswlib::tableint cand = neighbors[i];
            const float d = idx->fstdistfunc_(query.data(), idx->getDataByInternalId(cand), idx->dist_func_param_);
            ranked_one_hop.push_back({d, cand});
            if (visited[cand] != visit_tag) {
                visited[cand] = visit_tag;
                if (!try_push_good(cand, d, false)) {
                    push_bad_candidate(cand, d);
                }
            }
        }

        if (params.good_two_hop_top > 0 && params.good_two_hop_cap > 0 && local_pass_ratio(cur.id) < params.low_pass_ratio) {
            std::sort(ranked_one_hop.begin(), ranked_one_hop.end(), [](const MinCandidate& a, const MinCandidate& b) {
                return a.distance < b.distance;
            });
            if (static_cast<int>(ranked_one_hop.size()) > params.good_two_hop_top) {
                ranked_one_hop.resize(static_cast<size_t>(params.good_two_hop_top));
            }

            int two_hop_used = 0;
            for (const auto& n1 : ranked_one_hop) {
                if (two_hop_used >= params.good_two_hop_cap) {
                    break;
                }
                const auto second_hop = list_neighbors(n1.id);
                for (hnswlib::tableint n2 : second_hop) {
                    if (two_hop_used >= params.good_two_hop_cap) {
                        break;
                    }
                    if (visited[n2] == visit_tag) {
                        continue;
                    }
                    const int object_id = static_cast<int>(idx->getExternalLabel(n2));
                    bool should_expand = false;
                    if (object_id >= 0 && static_cast<size_t>(object_id) < candidate_bitmap.size()
                        && candidate_bitmap.test(static_cast<size_t>(object_id))) {
                        should_expand = true;
                    } else if (query_selectivity <= params.low_selectivity_threshold) {
                        should_expand = estimate_stats(n2).pass_rate >= params.bridge_pass_ratio;
                    }
                    if (!should_expand) {
                        continue;
                    }

                    visited[n2] = visit_tag;
                    ++two_hop_used;
                    const float d2 = idx->fstdistfunc_(query.data(), idx->getDataByInternalId(n2), idx->dist_func_param_);
                    if (!try_push_good(n2, d2, true)) {
                        push_bad_candidate(n2, d2);
                    }
                }
            }
        }

        if (best_good_distance + 1e-6f < before_good_best) {
            stagnation_count = 0;
        } else {
            ++stagnation_count;
        }

        if (!trigger_bridge && static_cast<int>(good_results.size()) >= ef && good_frontier.empty() && bad_frontier.empty()) {
            break;
        }

        if (trigger_bridge && bridge_ops < max_bridge_ops && !bad_frontier.empty()) {
            continue;
        }
    }

    idx->visited_list_pool_->releaseVisitedList(visited_list);

    std::vector<SearchResult> out;
    out.reserve(good_results.size());
    while (!good_results.empty()) {
        const auto p = good_results.top();
        good_results.pop();
        out.push_back({p.second, p.first});
    }
    std::reverse(out.begin(), out.end());
    if (static_cast<int>(out.size()) > k) {
        out.resize(static_cast<size_t>(k));
    }
    return out;
}

void HnswlibBSIndex::save(const std::string& path) const {
    auto* idx = static_cast<HnswIndex*>(index_.get());
    if (!idx) {
        throw std::runtime_error("hnswlib index not built");
    }
    idx->saveIndex(path);

    std::ofstream meta(hnsw_meta_path(path), std::ios::binary);
    if (!meta) {
        throw std::runtime_error("cannot open hnswlib meta file for write");
    }
    const int32_t dim = dim_;
    meta.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
    if (!meta) {
        throw std::runtime_error("failed writing hnswlib meta file");
    }
}

void HnswlibBSIndex::load(const std::string& path) {
    std::ifstream meta(hnsw_meta_path(path), std::ios::binary);
    if (!meta) {
        throw std::runtime_error("missing hnswlib meta file: " + hnsw_meta_path(path));
    }
    int32_t dim = 0;
    meta.read(reinterpret_cast<char*>(&dim), sizeof(dim));
    if (!meta || dim <= 0) {
        throw std::runtime_error("invalid hnswlib meta file: " + hnsw_meta_path(path));
    }

    dim_ = static_cast<int>(dim);
    auto space = std::make_shared<HnswSpace>(static_cast<size_t>(dim_));
    auto index = std::make_shared<HnswIndex>(space.get(), path, false, 0, false);
    index->setEf(static_cast<size_t>(ef_search_));

    space_ = std::move(space);
    index_ = std::move(index);
}

#ifdef USE_FAISS
FaissHnswIndex::FaissHnswIndex(int M, int ef_construction, int ef_search)
    : M_(M), ef_construction_(ef_construction), ef_search_(ef_search), dim_(0) {}

FaissHnswIndex::~FaissHnswIndex() = default;

void FaissHnswIndex::build(const std::vector<std::vector<float>>& vectors) {
    if (vectors.empty()) {
        throw std::runtime_error("empty vector dataset");
    }
    vectors_ = vectors;
    dim_ = static_cast<int>(vectors_[0].size());
    index_ = std::make_unique<::faiss::IndexHNSWFlat>(dim_, M_);
    index_->hnsw.efConstruction = ef_construction_;
    index_->hnsw.efSearch = ef_search_;

    std::vector<float> flat;
    flat.reserve(vectors_.size() * static_cast<size_t>(dim_));
    for (const auto& v : vectors_) {
        if (static_cast<int>(v.size()) != dim_) {
            throw std::runtime_error("vector dim mismatch while building faiss index");
        }
        flat.insert(flat.end(), v.begin(), v.end());
    }
    index_->add(static_cast<::faiss::idx_t>(vectors_.size()), flat.data());
}

std::vector<SearchResult> FaissHnswIndex::search(const std::vector<float>& query, int k) const {
    return overfetch_search(query, k);
}

std::vector<SearchResult> FaissHnswIndex::overfetch_search(const std::vector<float>& query, int overfetch_k) const {
    if (!index_) {
        throw std::runtime_error("faiss index not built");
    }
    if (static_cast<int>(query.size()) != dim_) {
        throw std::runtime_error("query dim mismatch in faiss search");
    }
    std::vector<::faiss::idx_t> labels(static_cast<size_t>(overfetch_k));
    std::vector<float> distances(static_cast<size_t>(overfetch_k));
    index_->search(1, query.data(), overfetch_k, distances.data(), labels.data());

    std::vector<SearchResult> out;
    out.reserve(static_cast<size_t>(overfetch_k));
    for (int i = 0; i < overfetch_k; ++i) {
        if (labels[static_cast<size_t>(i)] < 0) {
            continue;
        }
        out.push_back({static_cast<int>(labels[static_cast<size_t>(i)]), distances[static_cast<size_t>(i)]});
    }
    return out;
}

void FaissHnswIndex::save(const std::string& path) const {
    if (!index_) {
        throw std::runtime_error("faiss index not built");
    }
    ::faiss::write_index(index_.get(), path.c_str());
}

void FaissHnswIndex::load(const std::string& path) {
    std::unique_ptr<::faiss::Index> raw(::faiss::read_index(path.c_str()));
    if (!raw) {
        throw std::runtime_error("failed to read faiss index: " + path);
    }

    auto* hnsw = dynamic_cast<::faiss::IndexHNSWFlat*>(raw.release());
    if (!hnsw) {
        throw std::runtime_error("loaded index is not faiss::IndexHNSWFlat: " + path);
    }

    index_.reset(hnsw);
    dim_ = static_cast<int>(index_->d);
    index_->hnsw.efSearch = ef_search_;
}
#endif

std::unique_ptr<IVectorIndex> build_vector_index(const std::unordered_map<std::string, std::string>& args) {
    const auto it = args.find("vector_index");
    const std::string mode = it == args.end() ? "brute" : it->second;

    if (mode == "brute") {
        return std::make_unique<BruteForceIndex>();
    }

    if (mode == "faiss_hnsw") {
#ifdef USE_FAISS
        const int M = arg_int_or(args, "hnsw_M", 32);
        const int efc = arg_int_or(args, "ef_construction", 200);
        const int efs = arg_int_or(args, "ef_search", 64);
        return std::make_unique<FaissHnswIndex>(M, efc, efs);
#else
        throw std::runtime_error("faiss_hnsw selected but binary is built without USE_FAISS=ON");
#endif
    }

    if (mode == "hnswlib_bs") {
        const int M = arg_int_or(args, "hnsw_M", 32);
        const int efc = arg_int_or(args, "ef_construction", 200);
        const int efs = arg_int_or(args, "ef_search", 64);
        return std::make_unique<HnswlibBSIndex>(M, efc, efs);
    }

    throw std::runtime_error("unknown --vector_index value: " + mode);
}

}  // namespace ppt
