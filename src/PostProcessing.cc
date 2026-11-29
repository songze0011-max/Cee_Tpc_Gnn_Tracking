#include "TrackingInternal.hh"

#include <map>
#include <numeric>

namespace cee_tpc::detail {

void append_tracks(const Graph& graph, const torch::Tensor& scores, double threshold, std::vector<Track>& tracks) {
    const auto edges = graph.edges.accessor<std::int64_t, 2>();
    const auto values = scores.accessor<float, 1>();
    std::vector<std::size_t> parents(graph.hit_ids.size());
    std::iota(parents.begin(), parents.end(), 0);
    std::vector<bool> linked(graph.hit_ids.size());
    const auto root = [&](std::size_t node) {
        while (parents[node] != node) {
            parents[node] = parents[parents[node]];
            node = parents[node];
        }
        return node;
    };
    for (std::int64_t i = 0; i < graph.edges.size(1); ++i) {
        if (values[i] >= threshold) {
            const auto src = edges[0][i], dst = edges[1][i];
            parents[root(src)] = root(dst);
            linked[src] = linked[dst] = true;
        }
    }
    std::map<std::size_t, std::size_t> components;
    for (std::size_t i = 0; i < graph.hit_ids.size(); ++i) {
        if (linked[i]) {
            const auto [entry, inserted] = components.try_emplace(root(i), tracks.size());
            if (inserted) {
                tracks.push_back({graph.sector, {}});
            }
            tracks[entry->second].hit_ids.push_back(graph.hit_ids[i]);
        }
    }
}

} // namespace cee_tpc::detail
