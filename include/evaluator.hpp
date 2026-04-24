#pragma once

#include "executor.hpp"

namespace ppt {

struct EvalRow {
    int qid = -1;
    float selectivity = 0.0f;
    double latency_ms = 0.0;
    double recall_at_k = 0.0;
};

void cmd_eval(const std::unordered_map<std::string, std::string>& args);

}  // namespace ppt
