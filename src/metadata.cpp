#include "metadata.hpp"

namespace ppt {

namespace {

constexpr uint32_t kMetaMagic = 0x5050544D;  // PPTM
constexpr uint32_t kMetaVersion = 2;

template <typename T>
void write_pod(std::ofstream& out, const T& v) {
    out.write(reinterpret_cast<const char*>(&v), sizeof(T));
    if (!out) {
        throw std::runtime_error("failed writing metadata index file");
    }
}

template <typename T>
void read_pod(std::ifstream& in, T& v) {
    in.read(reinterpret_cast<char*>(&v), sizeof(T));
    if (!in) {
        throw std::runtime_error("failed reading metadata index file");
    }
}

std::string get_arg(const std::unordered_map<std::string, std::string>& args, const std::string& key) {
    const auto it = args.find(key);
    if (it == args.end() || it->second.empty()) {
        throw std::runtime_error("missing required arg: --" + key);
    }
    return it->second;
}

}

static size_t popcount64(uint64_t x) {
    size_t c = 0;
    while (x != 0) {
        x &= (x - 1);
        ++c;
    }
    return c;
}

Bitmap::Bitmap(size_t n) : nbits_(n), words_((n + 63) / 64, 0) {}

void Bitmap::set(size_t idx) {
    if (idx >= nbits_) {
        throw std::runtime_error("bitmap set out of range");
    }
    words_[idx / 64] |= (1ULL << (idx % 64));
}

void Bitmap::clear(size_t idx) {
    if (idx >= nbits_) {
        return;
    }
    words_[idx / 64] &= ~(1ULL << (idx % 64));
}

bool Bitmap::test(size_t idx) const {
    if (idx >= nbits_) {
        return false;
    }
    return (words_[idx / 64] >> (idx % 64)) & 1ULL;
}

size_t Bitmap::size() const { return nbits_; }

size_t Bitmap::count() const {
    size_t c = 0;
    for (uint64_t w : words_) {
        c += popcount64(w);
    }
    return c;
}

void Bitmap::resize(size_t nbits) {
    nbits_ = nbits;
    words_.resize((nbits + 63) / 64, 0);
    if (nbits_ % 64 != 0 && !words_.empty()) {
        const uint64_t mask = (1ULL << (nbits_ % 64)) - 1ULL;
        words_.back() &= mask;
    }
}

Bitmap Bitmap::bit_and(const Bitmap& other) const {
    if (nbits_ != other.nbits_) {
        throw std::runtime_error("bitmap size mismatch in and");
    }
    Bitmap out(nbits_);
    for (size_t i = 0; i < words_.size(); ++i) {
        out.words_[i] = words_[i] & other.words_[i];
    }
    return out;
}

Bitmap Bitmap::bit_or(const Bitmap& other) const {
    if (nbits_ != other.nbits_) {
        throw std::runtime_error("bitmap size mismatch in or");
    }
    Bitmap out(nbits_);
    for (size_t i = 0; i < words_.size(); ++i) {
        out.words_[i] = words_[i] | other.words_[i];
    }
    return out;
}

Bitmap Bitmap::bit_not() const {
    Bitmap out(nbits_);
    for (size_t i = 0; i < words_.size(); ++i) {
        out.words_[i] = ~words_[i];
    }
    if (nbits_ % 64 != 0) {
        const uint64_t mask = (1ULL << (nbits_ % 64)) - 1ULL;
        out.words_.back() &= mask;
    }
    return out;
}

std::vector<int> Bitmap::to_ids() const {
    std::vector<int> ids;
    ids.reserve(count());
    for (size_t i = 0; i < nbits_; ++i) {
        if (test(i)) {
            ids.push_back(static_cast<int>(i));
        }
    }
    return ids;
}

const std::vector<uint64_t>& Bitmap::words() const { return words_; }

void Bitmap::assign_words(size_t nbits, std::vector<uint64_t> words) {
    const size_t expected = (nbits + 63) / 64;
    if (words.size() != expected) {
        throw std::runtime_error("bitmap words size mismatch");
    }
    nbits_ = nbits;
    words_ = std::move(words);
}

MetadataIndex::MetadataIndex() : n_(0) {}

MetadataIndex::MetadataIndex(const std::vector<ObjectMeta>& objects)
    : n_(0), alive_(0), numeric_tree_(32) {
    int max_id = -1;
    for (const auto& o : objects) {
        max_id = std::max(max_id, o.id);
    }
    ensure_size(static_cast<size_t>(max_id + 1));

    for (const auto& o : objects) {
        insert_object(o);
    }
}

Bitmap MetadataIndex::build_numeric_bitmap(float low, float high) const {
    Bitmap bm(n_);
    for (const auto& p : numeric_tree_.range_query(low, high)) {
        if (p.second >= 0 && static_cast<size_t>(p.second) < n_) {
            bm.set(static_cast<size_t>(p.second));
        }
    }
    return bm;
}

void MetadataIndex::ensure_size(size_t n) {
    if (n <= n_) {
        return;
    }
    n_ = n;
    alive_.resize(n_);
    present_.resize(n_, false);
    objects_.resize(n_);
    for (auto& kv : tag_bitmaps_) {
        kv.second.resize(n_);
    }
}

void MetadataIndex::set_object_tags(int object_id, const std::vector<int>& tags) {
    for (int tag : tags) {
        auto it = tag_bitmaps_.find(tag);
        if (it == tag_bitmaps_.end()) {
            it = tag_bitmaps_.emplace(tag, Bitmap(n_)).first;
        }
        it->second.set(static_cast<size_t>(object_id));
    }
}

void MetadataIndex::insert_object(const ObjectMeta& object) {
    if (object.id < 0) {
        throw std::runtime_error("object id must be non-negative");
    }

    const size_t idx = static_cast<size_t>(object.id);
    ensure_size(idx + 1);

    if (present_[idx] && alive_.test(idx)) {
        delete_object(object.id);
    }

    objects_[idx] = object;
    present_[idx] = true;
    alive_.set(idx);
    set_object_tags(object.id, object.tags);
    numeric_tree_.insert(object.numeric_value, object.id);
}

bool MetadataIndex::delete_object(int object_id) {
    if (object_id < 0 || static_cast<size_t>(object_id) >= n_) {
        return false;
    }
    const size_t idx = static_cast<size_t>(object_id);
    if (!present_[idx] || !alive_.test(idx)) {
        return false;
    }
    alive_.clear(idx);
    numeric_tree_.remove(objects_[idx].numeric_value, object_id);
    return true;
}

bool MetadataIndex::update_object(int object_id, const ObjectMeta& object) {
    if (object_id != object.id) {
        throw std::runtime_error("update_object requires matching id");
    }
    const bool existed = delete_object(object_id);
    insert_object(object);
    return existed;
}

size_t MetadataIndex::count_alive() const {
    return alive_.count();
}

SelectivityResult MetadataIndex::evaluate(const QueryPredicate& pred) const {
    Bitmap cur = alive_;

    for (int tag : pred.must_tags) {
        auto it = tag_bitmaps_.find(tag);
        if (it == tag_bitmaps_.end()) {
            SelectivityResult out;
            out.selectivity = 0.0f;
            return out;
        }
        cur = cur.bit_and(it->second);
    }

    for (int tag : pred.must_not_tags) {
        auto it = tag_bitmaps_.find(tag);
        if (it != tag_bitmaps_.end()) {
            cur = cur.bit_and(it->second.bit_not());
        }
    }

    if (pred.num_low.has_value() || pred.num_high.has_value()) {
        const float low = pred.num_low.value_or(std::numeric_limits<float>::lowest());
        const float high = pred.num_high.value_or(std::numeric_limits<float>::max());
        cur = cur.bit_and(build_numeric_bitmap(low, high));
    }

    SelectivityResult out;
    out.candidate_bitmap = std::move(cur);
    out.candidate_ids = out.candidate_bitmap.to_ids();
    const size_t alive = count_alive();
    out.selectivity = alive == 0 ? 0.0f : static_cast<float>(out.candidate_ids.size()) / static_cast<float>(alive);
    return out;
}

bool MetadataIndex::matches(int object_id, const QueryPredicate& pred) const {
    if (object_id < 0 || static_cast<size_t>(object_id) >= objects_.size()) {
        return false;
    }
    const size_t idx = static_cast<size_t>(object_id);
    if (!present_[idx] || !alive_.test(idx)) {
        return false;
    }
    const auto& o = objects_[object_id];
    for (int t : pred.must_tags) {
        if (std::find(o.tags.begin(), o.tags.end(), t) == o.tags.end()) {
            return false;
        }
    }
    for (int t : pred.must_not_tags) {
        if (std::find(o.tags.begin(), o.tags.end(), t) != o.tags.end()) {
            return false;
        }
    }
    if (pred.num_low.has_value() && o.numeric_value < *pred.num_low) {
        return false;
    }
    if (pred.num_high.has_value() && o.numeric_value > *pred.num_high) {
        return false;
    }
    return true;
}

void MetadataIndex::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("cannot open metadata index for write: " + path);
    }

    write_pod(out, kMetaMagic);
    write_pod(out, kMetaVersion);

    const uint64_t n = static_cast<uint64_t>(n_);
    write_pod(out, n);

    const uint64_t alive_words_n = static_cast<uint64_t>(alive_.words().size());
    write_pod(out, alive_words_n);
    out.write(reinterpret_cast<const char*>(alive_.words().data()), static_cast<std::streamsize>(alive_words_n * sizeof(uint64_t)));
    if (!out) {
        throw std::runtime_error("failed writing alive bitmap");
    }

    const uint64_t present_n = static_cast<uint64_t>(present_.size());
    write_pod(out, present_n);
    for (bool v : present_) {
        const uint8_t b = v ? 1 : 0;
        write_pod(out, b);
    }

    const uint64_t obj_n = static_cast<uint64_t>(objects_.size());
    write_pod(out, obj_n);
    for (const auto& o : objects_) {
        write_pod(out, o.id);
        write_pod(out, o.numeric_value);
        const uint32_t tag_n = static_cast<uint32_t>(o.tags.size());
        write_pod(out, tag_n);
        for (int t : o.tags) {
            write_pod(out, t);
        }
    }

    const uint32_t bitmap_n = static_cast<uint32_t>(tag_bitmaps_.size());
    write_pod(out, bitmap_n);
    for (const auto& kv : tag_bitmaps_) {
        write_pod(out, kv.first);
        const auto& words = kv.second.words();
        const uint64_t words_n = static_cast<uint64_t>(words.size());
        write_pod(out, words_n);
        out.write(reinterpret_cast<const char*>(words.data()), static_cast<std::streamsize>(words_n * sizeof(uint64_t)));
        if (!out) {
            throw std::runtime_error("failed writing tag bitmap words");
        }
    }

    const auto pairs = numeric_tree_.all_pairs();
    const uint64_t sn_n = static_cast<uint64_t>(pairs.size());
    write_pod(out, sn_n);
    for (const auto& p : pairs) {
        write_pod(out, p.first);
        write_pod(out, p.second);
    }
}

MetadataIndex MetadataIndex::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open metadata index for read: " + path);
    }

    uint32_t magic = 0;
    uint32_t version = 0;
    read_pod(in, magic);
    read_pod(in, version);
    if (magic != kMetaMagic) {
        throw std::runtime_error("invalid metadata index magic");
    }
    if (version != kMetaVersion) {
        throw std::runtime_error("unsupported metadata index version");
    }

    MetadataIndex out;

    uint64_t n = 0;
    read_pod(in, n);
    out.n_ = static_cast<size_t>(n);

    uint64_t alive_words_n = 0;
    read_pod(in, alive_words_n);
    std::vector<uint64_t> alive_words(static_cast<size_t>(alive_words_n));
    in.read(reinterpret_cast<char*>(alive_words.data()), static_cast<std::streamsize>(alive_words_n * sizeof(uint64_t)));
    if (!in) {
        throw std::runtime_error("failed reading alive bitmap");
    }
    out.alive_.assign_words(out.n_, std::move(alive_words));

    uint64_t present_n = 0;
    read_pod(in, present_n);
    out.present_.resize(static_cast<size_t>(present_n));
    for (uint64_t i = 0; i < present_n; ++i) {
        uint8_t b = 0;
        read_pod(in, b);
        out.present_[static_cast<size_t>(i)] = (b != 0);
    }

    uint64_t obj_n = 0;
    read_pod(in, obj_n);
    out.objects_.reserve(static_cast<size_t>(obj_n));
    for (uint64_t i = 0; i < obj_n; ++i) {
        ObjectMeta o;
        read_pod(in, o.id);
        read_pod(in, o.numeric_value);
        uint32_t tag_n = 0;
        read_pod(in, tag_n);
        o.tags.resize(tag_n);
        for (uint32_t j = 0; j < tag_n; ++j) {
            read_pod(in, o.tags[j]);
        }
        out.objects_.push_back(std::move(o));
    }

    uint32_t bitmap_n = 0;
    read_pod(in, bitmap_n);
    out.tag_bitmaps_.clear();
    for (uint32_t i = 0; i < bitmap_n; ++i) {
        int tag = 0;
        read_pod(in, tag);
        uint64_t words_n = 0;
        read_pod(in, words_n);
        std::vector<uint64_t> words(static_cast<size_t>(words_n));
        in.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(words_n * sizeof(uint64_t)));
        if (!in) {
            throw std::runtime_error("failed reading tag bitmap words");
        }
        Bitmap bm;
        bm.assign_words(out.n_, std::move(words));
        out.tag_bitmaps_.emplace(tag, std::move(bm));
    }

    out.numeric_tree_.clear();
    uint64_t sn_n = 0;
    read_pod(in, sn_n);
    for (uint64_t i = 0; i < sn_n; ++i) {
        float v = 0.0f;
        int id = -1;
        read_pod(in, v);
        read_pod(in, id);
        out.numeric_tree_.insert(v, id);
    }

    return out;
}

void cmd_metadata_eval(const std::unordered_map<std::string, std::string>& args) {
    const auto pred_path = get_arg(args, "pred_csv");
    const auto out_path = get_arg(args, "out_csv");

    MetadataIndex index;
    const auto idx_it = args.find("meta_index");
    if (idx_it != args.end() && !idx_it->second.empty()) {
        index = MetadataIndex::load(idx_it->second);
    } else {
        const auto meta_path = get_arg(args, "meta_csv");
        auto objects = read_object_meta_csv(meta_path);
        index = MetadataIndex(objects);
    }

    auto preds = read_query_predicates_csv(pred_path);

    std::ofstream out(out_path);
    out << "qid,candidate_size,selectivity\n";
    for (const auto& p : preds) {
        auto sel = index.evaluate(p);
        out << p.qid << "," << sel.candidate_ids.size() << "," << sel.selectivity << "\n";
    }
    std::cout << "metadata eval done: " << out_path << "\n";
}

void cmd_metadata_build(const std::unordered_map<std::string, std::string>& args) {
    const auto meta_csv = get_arg(args, "meta_csv");
    const auto out_index = get_arg(args, "out_index");
    auto objects = read_object_meta_csv(meta_csv);
    MetadataIndex index(objects);
    index.save(out_index);
    std::cout << "metadata build done: " << out_index << "\n";
}

}  // namespace ppt
