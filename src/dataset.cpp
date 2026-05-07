#include "dataset.hpp"

namespace ppt {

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

}  // namespace ppt
