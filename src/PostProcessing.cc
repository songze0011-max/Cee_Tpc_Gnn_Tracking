#include "TrackingInternal.hh"

#include <numeric>

namespace cee_tpc::detail {

std::vector<std::int64_t> find_cpu_components(const Graph& graph, const torch::Tensor& scores, double threshold) {
    const auto host_edges = graph.edges.cpu();
    const auto edges = host_edges.accessor<std::int64_t, 2>();
    const auto values = scores.accessor<float, 1>();
    std::vector<std::int64_t> parents(graph.hit_ids.size());
    std::iota(parents.begin(), parents.end(), std::int64_t{0});
    std::vector<bool> linked(graph.hit_ids.size());
    const auto root = [&](std::int64_t node) {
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
    for (std::size_t i = 0; i < graph.hit_ids.size(); ++i) {
        parents[i] = linked[i] ? root(i) : -1;
    }
    return parents;
}

void append_track_components(const Graph& graph, const std::int64_t* components, std::vector<Track>& tracks) {
    std::vector<std::int64_t> track_indices(graph.hit_ids.size(), -1);
    for (std::size_t i = 0; i < graph.hit_ids.size(); ++i) {
        const auto component = components[i];
        if (component < 0) {
            continue;
        }
        auto& index = track_indices[component];
        if (index < 0) {
            index = static_cast<std::int64_t>(tracks.size());
            tracks.push_back({graph.sector, {}});
        }
        tracks[index].hit_ids.push_back(graph.hit_ids[i]);
    }
}

} // namespace cee_tpc::detail
