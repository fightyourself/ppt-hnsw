#pragma once

#include "common.hpp"

namespace ppt {

class BPlusTree {
public:
    explicit BPlusTree(size_t order = 32);
    ~BPlusTree() = default;
    BPlusTree(const BPlusTree&) = delete;
    BPlusTree& operator=(const BPlusTree&) = delete;
    BPlusTree(BPlusTree&&) noexcept = default;
    BPlusTree& operator=(BPlusTree&&) noexcept = default;

    void insert(float key, int id);
    bool remove(float key, int id);
    std::vector<std::pair<float, int>> range_query(float low, float high) const;
    std::vector<std::pair<float, int>> all_pairs() const;
    void clear();

private:
    struct Node {
        bool leaf = true;
        std::vector<float> keys;
        std::vector<std::vector<int>> values;
        std::vector<std::unique_ptr<Node>> children;
        Node* parent = nullptr;
        Node* next = nullptr;
    };

    size_t max_keys_;
    std::unique_ptr<Node> root_;

    Node* find_leaf(float key) const;
    void insert_into_leaf(Node* leaf, float key, int id);
    void insert_into_parent(Node* left, float key, std::unique_ptr<Node> right);
    void split_leaf(Node* leaf);
    void split_internal(Node* node);
};

}  // namespace ppt
