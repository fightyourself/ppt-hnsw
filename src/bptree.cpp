#include "bptree.hpp"

namespace ppt {

BPlusTree::BPlusTree(size_t order) : max_keys_(std::max<size_t>(3, order - 1)), root_(std::make_unique<Node>()) {}

void BPlusTree::clear() {
    root_ = std::make_unique<Node>();
}

BPlusTree::Node* BPlusTree::find_leaf(float key) const {
    Node* cur = root_.get();
    while (cur != nullptr && !cur->leaf) {
        const auto it = std::upper_bound(cur->keys.begin(), cur->keys.end(), key);
        const size_t child_idx = static_cast<size_t>(std::distance(cur->keys.begin(), it));
        cur = cur->children[child_idx].get();
    }
    return cur;
}

void BPlusTree::insert(float key, int id) {
    Node* leaf = find_leaf(key);
    if (!leaf) {
        throw std::runtime_error("b+tree internal error: null leaf");
    }
    insert_into_leaf(leaf, key, id);
    if (leaf->keys.size() > max_keys_) {
        split_leaf(leaf);
    }
}

void BPlusTree::insert_into_leaf(Node* leaf, float key, int id) {
    const auto it = std::lower_bound(leaf->keys.begin(), leaf->keys.end(), key);
    const size_t pos = static_cast<size_t>(std::distance(leaf->keys.begin(), it));
    if (it != leaf->keys.end() && *it == key) {
        auto& bucket = leaf->values[pos];
        if (std::find(bucket.begin(), bucket.end(), id) == bucket.end()) {
            bucket.push_back(id);
        }
        return;
    }
    leaf->keys.insert(it, key);
    leaf->values.insert(leaf->values.begin() + static_cast<std::ptrdiff_t>(pos), std::vector<int>{id});
}

void BPlusTree::split_leaf(Node* leaf) {
    auto right = std::make_unique<Node>();
    right->leaf = true;
    right->parent = leaf->parent;

    const size_t split = leaf->keys.size() / 2;
    right->keys.assign(leaf->keys.begin() + static_cast<std::ptrdiff_t>(split), leaf->keys.end());
    right->values.assign(leaf->values.begin() + static_cast<std::ptrdiff_t>(split), leaf->values.end());

    leaf->keys.resize(split);
    leaf->values.resize(split);

    right->next = leaf->next;
    leaf->next = right.get();

    const float promote_key = right->keys.front();
    insert_into_parent(leaf, promote_key, std::move(right));
}

void BPlusTree::insert_into_parent(Node* left, float key, std::unique_ptr<Node> right) {
    if (left == root_.get()) {
        auto new_root = std::make_unique<Node>();
        new_root->leaf = false;
        new_root->keys.push_back(key);
        new_root->children.push_back(std::move(root_));
        new_root->children.push_back(std::move(right));
        new_root->children[0]->parent = new_root.get();
        new_root->children[1]->parent = new_root.get();
        root_ = std::move(new_root);
        return;
    }

    Node* parent = left->parent;
    if (!parent) {
        throw std::runtime_error("b+tree internal error: missing parent");
    }

    size_t left_idx = 0;
    while (left_idx < parent->children.size() && parent->children[left_idx].get() != left) {
        ++left_idx;
    }
    if (left_idx >= parent->children.size()) {
        throw std::runtime_error("b+tree internal error: parent linkage broken");
    }

    parent->keys.insert(parent->keys.begin() + static_cast<std::ptrdiff_t>(left_idx), key);
    right->parent = parent;
    parent->children.insert(parent->children.begin() + static_cast<std::ptrdiff_t>(left_idx + 1), std::move(right));

    if (parent->keys.size() > max_keys_) {
        split_internal(parent);
    }
}

void BPlusTree::split_internal(Node* node) {
    auto right = std::make_unique<Node>();
    right->leaf = false;
    right->parent = node->parent;

    const size_t mid = node->keys.size() / 2;
    const float promote_key = node->keys[mid];

    right->keys.assign(node->keys.begin() + static_cast<std::ptrdiff_t>(mid + 1), node->keys.end());
    node->keys.resize(mid);

    right->children.assign(
        std::make_move_iterator(node->children.begin() + static_cast<std::ptrdiff_t>(mid + 1)),
        std::make_move_iterator(node->children.end()));
    node->children.resize(mid + 1);

    for (auto& child : right->children) {
        child->parent = right.get();
    }

    insert_into_parent(node, promote_key, std::move(right));
}

bool BPlusTree::remove(float key, int id) {
    Node* leaf = find_leaf(key);
    if (!leaf) {
        return false;
    }

    const auto it = std::lower_bound(leaf->keys.begin(), leaf->keys.end(), key);
    if (it == leaf->keys.end() || *it != key) {
        return false;
    }

    const size_t pos = static_cast<size_t>(std::distance(leaf->keys.begin(), it));
    auto& bucket = leaf->values[pos];
    const auto id_it = std::find(bucket.begin(), bucket.end(), id);
    if (id_it == bucket.end()) {
        return false;
    }
    bucket.erase(id_it);
    if (bucket.empty()) {
        leaf->keys.erase(leaf->keys.begin() + static_cast<std::ptrdiff_t>(pos));
        leaf->values.erase(leaf->values.begin() + static_cast<std::ptrdiff_t>(pos));
    }
    return true;
}

std::vector<std::pair<float, int>> BPlusTree::range_query(float low, float high) const {
    std::vector<std::pair<float, int>> out;
    if (low > high) {
        return out;
    }

    Node* leaf = find_leaf(low);
    while (leaf != nullptr) {
        for (size_t i = 0; i < leaf->keys.size(); ++i) {
            const float key = leaf->keys[i];
            if (key < low) {
                continue;
            }
            if (key > high) {
                return out;
            }
            for (int id : leaf->values[i]) {
                out.push_back({key, id});
            }
        }
        leaf = leaf->next;
    }
    return out;
}

std::vector<std::pair<float, int>> BPlusTree::all_pairs() const {
    std::vector<std::pair<float, int>> out;
    const Node* cur = root_.get();
    while (cur != nullptr && !cur->leaf) {
        cur = cur->children.front().get();
    }

    const Node* leaf = cur;
    while (leaf != nullptr) {
        for (size_t i = 0; i < leaf->keys.size(); ++i) {
            for (int id : leaf->values[i]) {
                out.push_back({leaf->keys[i], id});
            }
        }
        leaf = leaf->next;
    }
    return out;
}

}  // namespace ppt
