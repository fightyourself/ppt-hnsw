# Joint-Filter Pseudocode

这个文档描述项目中严格意义上的 `joint-filter`，对应 `HnswlibJointIndex::joint_search(...)` 的核心逻辑（`src/vector_index.cpp:138`）。

---

## Algorithm: Joint-Filter Search on HNSW

```text
Algorithm JointFilterSearch(q, k, params, candidate_bitmap)

Input:
    q                : query vector
    k                : number of final results
    params           : asymmetric frontier parameters
    candidate_bitmap : bitmap indicating which objects satisfy metadata predicate

Output:
    top-k nearest neighbors that satisfy the predicate

if index is empty:
    return []

curr = enterpoint
curr_dist = distance(q, curr)

# Phase 1: Greedy traversal from high levels down to level 1
for level from max_level down to 1:
    changed = true
    while changed:
        changed = false
        for each neighbor u of curr at level:
            d = distance(q, u)
            if d < curr_dist:
                curr = u
                curr_dist = d
                changed = true

# Phase 2: Initialize frontier and result structures
ef = max(k, ef_search)

good_frontier = empty min-heap ordered by distance
bad_frontier  = empty max-heap ordered by bridge score
good_results  = empty max-heap ordered by distance, capacity = ef
visited = empty set
bridge_ops = 0

entry_label = external_label(curr)

if entry_label >= 0 and candidate_bitmap[entry_label] == true:
    push (curr_dist, curr) into good_frontier
    push (curr_dist, entry_label) into good_results
else if bridge_budget > 0:
    push (curr_dist, curr) into bad_frontier

mark curr as visited

# Phase 3: Asymmetric search at level 0
while good_frontier is not empty or bad_frontier is not empty:

    lower_bound = 
        +inf, if good_results is empty
        worst distance in good_results, otherwise

    trigger_bridge =
        good_frontier is empty OR
        size(good_frontier) < params.min_good_frontier OR
        good stagnates for params.stagnation_limit steps OR
        query_selectivity <= params.low_selectivity_threshold

    if trigger_bridge and bridge_ops < Bmax:
        pop top-b bridge nodes from bad_frontier
        for each bridge node u:
            one_hop = top-p nearest neighbors of u
            p = params.p0 * min(1, params.beta + p_hat(u))
            for v in one_hop:
                process v
                for w in neighbors(v):   # directed 2-hop
                    if w is pass OR p_hat(w) >= pass_ratio_threshold:
                        process w
        continue

    cur = pop top of good_frontier

    for each neighbor v of cur at level 0:
        if v is visited:
            continue
        mark v as visited

        d = distance(q, v)
        obj = external_label(v)

        current_lower_bound = 
            +inf, if good_results is empty
            worst distance in good_results, otherwise

        if obj >= 0 and candidate_bitmap[obj] == true:
            if size(good_results) < ef or d < current_lower_bound:
                push (d, v) into good_frontier
                push (d, obj) into good_results
                if bridge mode discovered this obj first:
                    bridge_discovered_pass += 1
                if size(good_results) > ef:
                    pop worst from good_results
        else:
            score_b(v) = -d + lambda * p_hat(v) + mu * novelty(v) - eta * expanded_count(v)
            push (score_b(v), d, v) into bad_frontier

# Phase 4: Extract and return results
out = extract all items from good_results
sort out by distance ascending
if size(out) > k:
    truncate out to first k
return out
```

---

## Key Ideas

- **Asymmetric responsibilities**: `good_frontier` approximates top-k in legal subspace; `bad_frontier` repairs navigation when filtering breaks local connectivity.
- **Bridge potential score**: bad nodes are ranked by bridge utility, not by nearest-neighbor quality.
- **Directed 2-hop bridge**: bad expansion explores top-p 1-hop neighbors, then selectively examines 2-hop neighbors and routes useful pass nodes back to `good_frontier`.
- **Controlled budget**: bridge expansions are bounded by per-query budget (`alpha * ef_search`) and per-node expansion cap (`c_max`).
- **Results from good only**: `good_results` contains only predicate-satisfying candidates. Bridge nodes are never returned.
- **Termination condition**: The search stops when:
  - both frontiers are empty
  - or `bridge_budget` is exhausted while `good_frontier` is empty
  - or `good_results` is full and the nearest remaining candidate in `good_frontier` is farther than the worst result already found.

---

## Parameter Effects

- **`ef_search`**: Larger values increase search breadth, leading to higher recall and higher latency.
- **`bridge_budget` + `bridge_alpha`**: Jointly cap bridge work to avoid over-fetch style explosion.
- **`bridge_rho` / `bridge_tau` / `bridge_gmin`**: Control bridge trigger aggressiveness.
- **`bridge_p0` / `bridge_beta` / `bridge_pass_ratio`**: Control directed 2-hop width and filtering.

---

## Contrast with Post-Filter

- **Post-filter**: Perform standard ANN search (ignoring predicate), then filter results.
- **Asymmetric joint-filter**: `bad_frontier` participates during search as a bridge-and-redirection mechanism with directed 2-hop traversal; it still never participates in final ranking.

Joint-filter is more efficient when:
- The predicate has moderate selectivity
- Predicate-satisfying objects are not uniformly distributed in the vector space
- Standard post-filter would need a very large `overfetch_k` to achieve acceptable recall.
