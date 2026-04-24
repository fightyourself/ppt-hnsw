#include "dataset.hpp"

#include <filesystem>
#include <random>

namespace ppt {

static std::string must_arg(const std::unordered_map<std::string, std::string>& args, const std::string& key) {
    const auto it = args.find(key);
    if (it == args.end() || it->second.empty()) {
        throw std::runtime_error("missing required arg: --" + key);
    }
    return it->second;
}

static int arg_int(const std::unordered_map<std::string, std::string>& args, const std::string& key, int def) {
    const auto it = args.find(key);
    return it == args.end() ? def : std::stoi(it->second);
}

static float arg_float(const std::unordered_map<std::string, std::string>& args, const std::string& key, float def) {
    const auto it = args.find(key);
    return it == args.end() ? def : std::stof(it->second);
}

std::vector<std::vector<float>> read_fvecs(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open fvecs: " + path);
    }

    std::vector<std::vector<float>> out;
    while (true) {
        int dim = 0;
        in.read(reinterpret_cast<char*>(&dim), sizeof(int));
        if (!in) {
            break;
        }
        if (dim <= 0) {
            throw std::runtime_error("invalid fvecs dimension");
        }
        std::vector<float> v(dim);
        in.read(reinterpret_cast<char*>(v.data()), sizeof(float) * dim);
        if (!in) {
            throw std::runtime_error("broken fvecs file");
        }
        out.push_back(std::move(v));
    }
    return out;
}

void write_object_meta_csv(const std::string& path, const std::vector<ObjectMeta>& objects) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("cannot write file: " + path);
    }
    out << "id,tags,numeric_value\n";
    for (const auto& o : objects) {
        out << o.id << ",\"";
        for (size_t i = 0; i < o.tags.size(); ++i) {
            if (i > 0) {
                out << "|";
            }
            out << o.tags[i];
        }
        out << "\"," << o.numeric_value << "\n";
    }
}

void write_query_predicates_csv(const std::string& path, const std::vector<QueryPredicate>& predicates) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("cannot write file: " + path);
    }
    out << "qid,topk,must_tags,must_not_tags,num_low,num_high\n";
    for (const auto& q : predicates) {
        out << q.qid << "," << q.topk << ",\"";
        for (size_t i = 0; i < q.must_tags.size(); ++i) {
            if (i > 0) {
                out << "|";
            }
            out << q.must_tags[i];
        }
        out << "\",\"";
        for (size_t i = 0; i < q.must_not_tags.size(); ++i) {
            if (i > 0) {
                out << "|";
            }
            out << q.must_not_tags[i];
        }
        out << "\",";
        if (q.num_low.has_value()) {
            out << *q.num_low;
        }
        out << ",";
        if (q.num_high.has_value()) {
            out << *q.num_high;
        }
        out << "\n";
    }
}

std::vector<ObjectMeta> read_object_meta_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot open meta csv: " + path);
    }
    std::vector<ObjectMeta> objects;
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
        if (trim(line).empty()) {
            continue;
        }
        const auto row = read_csv_row(line);
        if (row.size() < 3) {
            continue;
        }
        ObjectMeta o;
        o.id = std::stoi(trim(row[0]));
        const auto tags = split(trim(row[1]), '|');
        for (const auto& t : tags) {
            if (!trim(t).empty()) {
                o.tags.push_back(std::stoi(trim(t)));
            }
        }
        o.numeric_value = std::stof(trim(row[2]));
        objects.push_back(std::move(o));
    }
    return objects;
}

std::vector<QueryPredicate> read_query_predicates_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot open predicate csv: " + path);
    }
    std::vector<QueryPredicate> out;
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
        if (trim(line).empty()) {
            continue;
        }
        const auto row = read_csv_row(line);
        if (row.size() < 6) {
            continue;
        }
        QueryPredicate q;
        q.qid = std::stoi(trim(row[0]));
        q.topk = std::stoi(trim(row[1]));
        for (const auto& t : split(trim(row[2]), '|')) {
            if (!trim(t).empty()) {
                q.must_tags.push_back(std::stoi(trim(t)));
            }
        }
        for (const auto& t : split(trim(row[3]), '|')) {
            if (!trim(t).empty()) {
                q.must_not_tags.push_back(std::stoi(trim(t)));
            }
        }
        const auto low = trim(row[4]);
        const auto high = trim(row[5]);
        if (!low.empty()) {
            q.num_low = std::stof(low);
        }
        if (!high.empty()) {
            q.num_high = std::stof(high);
        }
        out.push_back(std::move(q));
    }
    return out;
}

void cmd_prepare(const std::unordered_map<std::string, std::string>& args) {
    const auto base_path = must_arg(args, "base_fvecs");
    const auto query_path = must_arg(args, "query_fvecs");
    const auto out_dir = must_arg(args, "out_dir");

    const int tag_vocab = arg_int(args, "tag_vocab", 256);
    const int tags_per_object = arg_int(args, "tags_per_object", 3);
    const int topk = arg_int(args, "topk", 10);
    const int seed = arg_int(args, "seed", 42);
    const float range_width = arg_float(args, "range_width", 0.2f);

    auto base = read_fvecs(base_path);
    auto queries = read_fvecs(query_path);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> tag_dist(0, std::max(tag_vocab - 1, 0));
    std::uniform_real_distribution<float> val_dist(0.0f, 1.0f);

    std::vector<ObjectMeta> objects;
    objects.reserve(base.size());
    for (size_t i = 0; i < base.size(); ++i) {
        ObjectMeta o;
        o.id = static_cast<int>(i);
        std::unordered_set<int> used;
        while (static_cast<int>(o.tags.size()) < tags_per_object) {
            const int t = tag_dist(rng);
            if (used.insert(t).second) {
                o.tags.push_back(t);
            }
        }
        o.numeric_value = val_dist(rng);
        objects.push_back(std::move(o));
    }

    std::vector<QueryPredicate> predicates;
    predicates.reserve(queries.size());
    for (size_t qi = 0; qi < queries.size(); ++qi) {
        QueryPredicate q;
        q.qid = static_cast<int>(qi);
        q.topk = topk;
        q.must_tags.push_back(tag_dist(rng));
        if ((qi % 3) == 0) {
            q.must_tags.push_back(tag_dist(rng));
        }
        if ((qi % 5) == 0) {
            q.must_not_tags.push_back(tag_dist(rng));
        }
        const float center = val_dist(rng);
        q.num_low = std::max(0.0f, center - range_width / 2.0f);
        q.num_high = std::min(1.0f, center + range_width / 2.0f);
        predicates.push_back(std::move(q));
    }

    std::filesystem::create_directories(out_dir);
    write_object_meta_csv(out_dir + "/object_meta.csv", objects);
    write_query_predicates_csv(out_dir + "/query_predicates.csv", predicates);

    std::cout << "prepare done: generated object_meta.csv and query_predicates.csv in " << out_dir << "\n";
}

}  // namespace ppt
