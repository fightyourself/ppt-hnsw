#pragma once

#include "bptree.hpp"
#include "dataset.hpp"

namespace ppt {

class Bitmap {
public:
    explicit Bitmap(size_t n = 0);
    void set(size_t idx);
    void clear(size_t idx);
    bool test(size_t idx) const;
    size_t size() const;
    size_t count() const;
    void resize(size_t nbits);

    Bitmap bit_and(const Bitmap& other) const;
    Bitmap bit_or(const Bitmap& other) const;
    Bitmap bit_not() const;

    std::vector<int> to_ids() const;
    const std::vector<uint64_t>& words() const;
    void assign_words(size_t nbits, std::vector<uint64_t> words);

private:
    size_t nbits_;
    std::vector<uint64_t> words_;
};

struct SelectivityResult {
    std::vector<int> candidate_ids;
    Bitmap candidate_bitmap;
    float selectivity = 0.0f;
};

class MetadataIndex {
public:
    explicit MetadataIndex(const std::vector<ObjectMeta>& objects);
    MetadataIndex();

    SelectivityResult evaluate(const QueryPredicate& pred) const;
    bool matches(int object_id, const QueryPredicate& pred) const;

    void insert_object(const ObjectMeta& object);
    bool delete_object(int object_id);
    bool update_object(int object_id, const ObjectMeta& object);
    size_t count_alive() const;

    void save(const std::string& path) const;
    static MetadataIndex load(const std::string& path);

private:
    Bitmap build_numeric_bitmap(float low, float high) const;
    void ensure_size(size_t n);
    void set_object_tags(int object_id, const std::vector<int>& tags);

    size_t n_;
    Bitmap alive_;
    std::vector<bool> present_;
    std::vector<ObjectMeta> objects_;
    std::unordered_map<int, Bitmap> tag_bitmaps_;
    BPlusTree numeric_tree_;
};

void cmd_metadata_eval(const std::unordered_map<std::string, std::string>& args);
void cmd_metadata_build(const std::unordered_map<std::string, std::string>& args);

}  // namespace ppt
