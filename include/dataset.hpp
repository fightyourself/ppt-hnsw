#pragma once

#include "common.hpp"

namespace ppt {

struct ObjectMeta {
    int id = -1;
    std::vector<int> tags;
    float numeric_value = 0.0f;
};

struct QueryPredicate {
    int qid = -1;
    std::vector<int> must_tags;
    std::vector<int> must_not_tags;
    std::optional<float> num_low;
    std::optional<float> num_high;
    int topk = 10;
};

struct Dataset {
    std::vector<std::vector<float>> base_vectors;
    std::vector<std::vector<float>> query_vectors;
    std::vector<ObjectMeta> object_meta;
    std::vector<QueryPredicate> query_predicates;
};

std::vector<std::vector<float>> read_fvecs(const std::string& path);
void write_object_meta_csv(const std::string& path, const std::vector<ObjectMeta>& objects);
void write_query_predicates_csv(const std::string& path, const std::vector<QueryPredicate>& predicates);
std::vector<ObjectMeta> read_object_meta_csv(const std::string& path);
std::vector<QueryPredicate> read_query_predicates_csv(const std::string& path);

void cmd_prepare(const std::unordered_map<std::string, std::string>& args);

}  // namespace ppt
