#pragma once

#include "metadata.hpp"
#include "vector_index.hpp"

#include <string>

namespace ppt {

struct QueryRunResult {
    int qid = -1;
    float selectivity = 0.0f;
    std::string chosen_mode;
    double latency_ms = 0.0;
    std::vector<SearchResult> topk;
    int bridge_expansions = 0;
    int bridge_discovered_pass = 0;
};

class PreFilterExecutor {
public:
    QueryRunResult run(
        const std::vector<float>& query,
        const QueryPredicate& pred,
        const MetadataIndex& metadata,
        const std::vector<std::vector<float>>& base_vectors) const;
};

class PostFilterExecutor {
public:
    explicit PostFilterExecutor(int overfetch_k) : overfetch_k_(overfetch_k) {}

    QueryRunResult run(
        const std::vector<float>& query,
        const QueryPredicate& pred,
        const MetadataIndex& metadata,
        const IVectorIndex& index) const;

private:
    int overfetch_k_;
};

class BSExecutor {
public:
    BSExecutor(int overfetch_k, int bridge_budget)
        : overfetch_k_(overfetch_k), bridge_budget_(bridge_budget) {}

    QueryRunResult run(
        const std::vector<float>& query,
        const QueryPredicate& pred,
        const MetadataIndex& metadata,
        const IVectorIndex& index) const;

private:
    int overfetch_k_;
    int bridge_budget_;
};

std::vector<QueryRunResult> run_ground_truth(
    const std::vector<std::vector<float>>& query_vectors,
    const std::vector<QueryPredicate>& predicates,
    const MetadataIndex& metadata,
    const std::vector<std::vector<float>>& base_vectors);

void write_results_csv(const std::string& path, const std::vector<QueryRunResult>& results);
std::unordered_map<int, std::vector<int>> read_result_ids(const std::string& path);

void cmd_run(const std::unordered_map<std::string, std::string>& args);

}  // namespace ppt
