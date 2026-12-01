#include "TrackingInternal.hh"

#include <torch/nn/modules/activation.h>
#include <torch/nn/modules/linear.h>
#include <torch/utils.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace cee_tpc::detail {

void validate_graph_config(GraphConfig config) {
    if (!std::isfinite(config.radius) || config.radius <= 0 || config.max_neighbors < 1) {
        throw std::invalid_argument("Embedding radius and max neighbors must be positive");
    }
}

HitEmbedding::HitEmbedding(torch::Tensor scale) {
    scale_ = register_buffer("scale", std::move(scale));
    encode = register_module("encode", torch::nn::Sequential(
        torch::nn::Linear(4, 32), torch::nn::ReLU(), torch::nn::Linear(32, 8)));
}

torch::Tensor HitEmbedding::forward(const torch::Tensor& coordinates) {
    return encode->forward(coordinates / scale_);
}

std::map<int, SectorHits> split_sectors(const std::vector<Hit>& hits) {
    std::map<int, SectorHits> sectors;
    std::unordered_set<std::int64_t> hit_ids;
    for (const auto& hit : hits) {
        if (hit.sector < 0 || hit.row < 0 || !hit_ids.insert(hit.hit_id).second ||
            !std::all_of(hit.position.begin(), hit.position.end(), [](float x) { return std::isfinite(x); })) {
            throw std::invalid_argument("Invalid hit IDs, positions or rows in event");
        }
        sectors[hit.sector].push_back(&hit);
    }
    return sectors;
}

HitTensors hit_tensors(const SectorHits& hits, torch::Device device) {
    std::vector<float> coordinates;
    std::vector<std::int64_t> track_ids;
    coordinates.reserve(4 * hits.size());
    track_ids.reserve(hits.size());
    for (const auto* hit : hits) {
        coordinates.insert(coordinates.end(), hit->position.begin(), hit->position.end());
        coordinates.push_back(static_cast<float>(hit->row));
        track_ids.push_back(hit->mc_track_id);
    }
    return {torch::tensor(coordinates, torch::kFloat32).reshape({-1, 4}).to(device),
            torch::tensor(track_ids, torch::kInt64).to(device)};
}

Neighbors nearest_neighbors(const torch::Tensor& embedding, const torch::Tensor& rows, int max_neighbors) {
    torch::NoGradGuard guard;
    const auto nodes = embedding.size(0);
    const auto count = std::min<std::int64_t>(nodes, max_neighbors);
    std::vector<torch::Tensor> distances, targets;
    // ponytail: exact search in batches bounds memory. Use an index if occupancy makes the quadratic work costly.
    constexpr std::int64_t batch_size = 256;
    for (std::int64_t begin = 0; begin < nodes; begin += batch_size) {
        const auto end = std::min(nodes, begin + batch_size);
        auto distance = torch::cdist(embedding.slice(0, begin, end), embedding);
        distance.masked_fill_(rows.slice(0, begin, end).unsqueeze(1).ge(rows),
                              std::numeric_limits<float>::infinity());
        auto [values, indices] = distance.topk(count, 1, false);
        distances.push_back(std::move(values));
        targets.push_back(std::move(indices));
    }
    return {torch::cat(distances), torch::cat(targets)};
}

torch::Tensor Neighbors::edges(GraphConfig config) const {
    const auto count = std::min<std::int64_t>(targets.size(1), config.max_neighbors);
    const auto accepted = distances.narrow(1, 0, count).le(config.radius);
    const auto sources = accepted.nonzero().select(1, 0);
    const auto destinations = targets.narrow(1, 0, count).masked_select(accepted);
    return torch::stack({sources, destinations});
}

std::vector<Graph> build_event(const std::vector<Hit>& hits, HitEmbedding& embedding,
                               GraphConfig config, torch::Device device) {
    torch::NoGradGuard guard;
    std::vector<Graph> result;
    for (const auto& [sector, sector_hits] : split_sectors(hits)) {
        const auto [coordinates, track_ids] = hit_tensors(sector_hits, device);
        const auto rows = coordinates.select(1, 3);
        const auto edges = nearest_neighbors(embedding.forward(coordinates), rows, config.max_neighbors).edges(config);
        const auto src = edges[0], dst = edges[1];
        const auto delta = coordinates.index_select(0, dst) - coordinates.index_select(0, src);
        const auto displacements = delta.narrow(1, 0, 3);
        const auto distances = displacements.square().sum(1, true).sqrt();
        const auto features = torch::cat({displacements, distances, delta.narrow(1, 3, 1)}, 1);
        const auto a = track_ids.index_select(0, src), b = track_ids.index_select(0, dst);
        const auto labels = torch::where(a.ge(0).logical_and(b.ge(0)), a.eq(b).to(torch::kFloat32), -1.0);
        Graph graph{sector, {}, coordinates.narrow(1, 0, 3), edges, features, labels};
        graph.hit_ids.reserve(sector_hits.size());
        for (const auto* hit : sector_hits) {
            graph.hit_ids.push_back(hit->hit_id);
        }
        result.push_back(std::move(graph));
    }
    return result;
}

} // namespace cee_tpc::detail
