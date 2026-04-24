#include "evaluator.hpp"

#include <cmath>
#include <filesystem>

namespace ppt {

struct BucketAgg {
    int n = 0;
    double recall_sum = 0.0;
    double latency_sum = 0.0;
};

static std::string must_arg(const std::unordered_map<std::string, std::string>& args, const std::string& key) {
    const auto it = args.find(key);
    if (it == args.end()) {
        throw std::runtime_error("missing required arg: --" + key);
    }
    return it->second;
}

static double recall_at_k(const std::vector<int>& pred, const std::vector<int>& gt, int k) {
    if (k <= 0 || gt.empty()) {
        return 0.0;
    }
    std::unordered_set<int> gt_set;
    for (size_t i = 0; i < gt.size() && static_cast<int>(i) < k; ++i) {
        gt_set.insert(gt[i]);
    }
    int hit = 0;
    for (size_t i = 0; i < pred.size() && static_cast<int>(i) < k; ++i) {
        if (gt_set.find(pred[i]) != gt_set.end()) {
            ++hit;
        }
    }
    return static_cast<double>(hit) / static_cast<double>(k);
}

void cmd_eval(const std::unordered_map<std::string, std::string>& args) {
    const auto gt_csv = must_arg(args, "gt_csv");
    const auto run_csv = must_arg(args, "run_csv");
    const auto out_dir = must_arg(args, "out_dir");
    const int k = std::stoi(must_arg(args, "k"));

    auto gt = read_result_ids(gt_csv);

    std::ifstream in(run_csv);
    if (!in) {
        throw std::runtime_error("cannot open run_csv: " + run_csv);
    }

    std::vector<EvalRow> rows;
    std::unordered_map<int, BucketAgg> bucket_agg;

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
        const float sel = std::stof(trim(row[1]));
        const double latency = std::stod(trim(row[2]));

        std::vector<int> ids;
        for (const auto& s : split(trim(row[3]), '|')) {
            if (!trim(s).empty()) {
                ids.push_back(std::stoi(trim(s)));
            }
        }

        auto it = gt.find(qid);
        if (it == gt.end()) {
            continue;
        }

        EvalRow er;
        er.qid = qid;
        er.selectivity = sel;
        er.latency_ms = latency;
        er.recall_at_k = recall_at_k(ids, it->second, k);
        rows.push_back(er);

        int bucket = static_cast<int>(std::min(9.0f, std::floor(sel * 10.0f)));
        auto& agg = bucket_agg[bucket];
        agg.n += 1;
        agg.recall_sum += er.recall_at_k;
        agg.latency_sum += er.latency_ms;
    }

    std::filesystem::create_directories(out_dir);

    {
        std::ofstream out(out_dir + "/per_query_eval.csv");
        out << "qid,selectivity,latency_ms,recall_at_k\n";
        for (const auto& r : rows) {
            out << r.qid << "," << r.selectivity << "," << r.latency_ms << "," << r.recall_at_k << "\n";
        }
    }

    {
        std::ofstream out(out_dir + "/selectivity_recall_latency.csv");
        out << "selectivity_bucket,query_count,avg_recall,avg_latency_ms\n";
        for (int b = 0; b < 10; ++b) {
            const auto it = bucket_agg.find(b);
            if (it == bucket_agg.end()) {
                out << b << ",0,0,0\n";
                continue;
            }
            const auto& a = it->second;
            out << b << "," << a.n << "," << (a.recall_sum / a.n) << "," << (a.latency_sum / a.n) << "\n";
        }
    }

    std::cout << "eval done: " << out_dir << "\n";
}

}  // namespace ppt
