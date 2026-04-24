#include "dataset.hpp"
#include "evaluator.hpp"
#include "executor.hpp"
#include "metadata.hpp"

namespace ppt {

static std::unordered_map<std::string, std::string> parse_kv_args(int argc, char** argv, int start_idx) {
    std::unordered_map<std::string, std::string> args;
    for (int i = start_idx; i < argc; ++i) {
        std::string key = argv[i];
        if (key.rfind("--", 0) != 0) {
            continue;
        }
        key = key.substr(2);
        std::string val = "1";
        if (i + 1 < argc) {
            std::string next = argv[i + 1];
            if (next.rfind("--", 0) != 0) {
                val = next;
                ++i;
            }
        }
        args[key] = val;
    }
    return args;
}

static void print_usage() {
    std::cout
        << "ppt_cli <command> [args]\n\n"
        << "Commands:\n"
        << "  prepare        Build synthetic metadata and query predicates\n"
        << "  metadata_build Build and persist metadata index\n"
        << "  metadata_eval  Evaluate predicates and write selectivity\n"
        << "  run            Run ground_truth/pre_filter/post_filter\n"
        << "  eval           Compute recall-latency metrics\n\n"
        << "Examples:\n"
        << "  ppt_cli prepare --base_fvecs sift_base.fvecs --query_fvecs sift_query.fvecs --out_dir ./outputs\n"
        << "  ppt_cli metadata_build --meta_csv ./outputs/object_meta.csv --out_index ./outputs/meta.idx\n"
        << "  ppt_cli metadata_eval --meta_csv ./outputs/object_meta.csv --pred_csv ./outputs/query_predicates.csv --out_csv ./outputs/selectivity.csv\n"
        << "  ppt_cli metadata_eval --meta_index ./outputs/meta.idx --pred_csv ./outputs/query_predicates.csv --out_csv ./outputs/selectivity.csv\n"
        << "  ppt_cli run --mode ground_truth --base_fvecs sift_base.fvecs --query_fvecs sift_query.fvecs --meta_csv ./outputs/object_meta.csv --pred_csv ./outputs/query_predicates.csv --out_csv ./outputs/gt.csv\n"
        << "  ppt_cli run --mode pre_filter --base_fvecs sift_base.fvecs --query_fvecs sift_query.fvecs --meta_index ./outputs/meta.idx --pred_csv ./outputs/query_predicates.csv --out_csv ./outputs/pre.csv\n"
        << "  ppt_cli run --mode post_filter --vector_index faiss_hnsw --vector_index_path ./outputs/hnsw.faiss --overfetch_k 200 --base_fvecs sift_base.fvecs --query_fvecs sift_query.fvecs --meta_csv ./outputs/object_meta.csv --pred_csv ./outputs/query_predicates.csv --out_csv ./outputs/post.csv\n"
        << "  ppt_cli run --mode joint_filter --vector_index hnswlib_joint --vector_index_path ./outputs/hnsw_joint.bin --ef_search 128 --bridge_budget 100 --bridge_alpha 0.6 --bridge_rho 0.15 --bridge_tau 8 --bridge_batch 2 --bridge_p0 8 --base_fvecs sift_base.fvecs --query_fvecs sift_query.fvecs --meta_index ./outputs/meta.idx --pred_csv ./outputs/query_predicates.csv --out_csv ./outputs/joint.csv\n"
        << "  ppt_cli run --mode auto --vector_index hnswlib_joint --vector_index_path ./outputs/hnsw_joint.bin --base_fvecs sift_base.fvecs --query_fvecs sift_query.fvecs --meta_index ./outputs/meta.idx --pred_csv ./outputs/query_predicates.csv --out_csv ./outputs/auto.csv\n"
        << "  ppt_cli eval --gt_csv ./outputs/gt.csv --run_csv ./outputs/post.csv --k 10 --out_dir ./outputs/eval_post\n";
}

}  // namespace ppt

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            ppt::print_usage();
            return 0;
        }

        const std::string cmd = argv[1];
        const auto args = ppt::parse_kv_args(argc, argv, 2);

        if (cmd == "prepare") {
            ppt::cmd_prepare(args);
        } else if (cmd == "metadata_build") {
            ppt::cmd_metadata_build(args);
        } else if (cmd == "metadata_eval") {
            ppt::cmd_metadata_eval(args);
        } else if (cmd == "run") {
            ppt::cmd_run(args);
        } else if (cmd == "eval") {
            ppt::cmd_eval(args);
        } else {
            ppt::print_usage();
            return 1;
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 2;
    }
}
