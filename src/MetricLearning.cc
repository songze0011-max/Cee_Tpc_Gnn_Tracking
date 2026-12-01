#include "TrackingInternal.hh"

#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>
#include <tuple>

namespace cee_tpc::detail {
namespace {

torch::Tensor truth_edges(const SectorHits& hits, torch::Device device) {
    std::vector<std::int64_t> ordered, sources, targets;
    for (std::size_t i = 0; i < hits.size(); ++i) {
        if (hits[i]->mc_track_id >= 0) {
            ordered.push_back(i);
        }
    }
    const auto key = [&](auto index) {
        const auto& hit = *hits[index];
        return std::tie(hit.mc_track_id, hit.row, hit.hit_id);
    };
    std::sort(ordered.begin(), ordered.end(), [&](auto a, auto b) { return key(a) < key(b); });
    for (std::size_t i = 1; i < ordered.size(); ++i) {
        const auto a = ordered[i - 1], b = ordered[i];
        if (hits[a]->mc_track_id == hits[b]->mc_track_id && hits[a]->row < hits[b]->row) {
            sources.push_back(a);
            targets.push_back(b);
        }
    }
    return torch::stack({torch::tensor(sources, torch::kInt64), torch::tensor(targets, torch::kInt64)}).to(device);
}

torch::Tensor squared_distances(const torch::Tensor& embedding, const torch::Tensor& edges) {
    return (embedding.index_select(0, edges[0]) - embedding.index_select(0, edges[1])).square().sum(1);
}

torch::Tensor edge_keys(const torch::Tensor& edges, std::int64_t nodes) {
    return edges[0] * nodes + edges[1];
}

struct GraphStats {
    GraphConfig config;
    std::int64_t edges = 0, recovered = 0, negative_edges = 0;
};

} // namespace

void train_embedding(HitEmbedding& model, const std::vector<std::vector<Hit>>& events,
                     const std::vector<std::size_t>& train_ids, int epochs, torch::Device device) {
    torch::optim::AdamW optimizer(model.parameters(), torch::optim::AdamWOptions(0.001));
    const GraphConfig mining{1.0, 8};
    model.train();
    for (int epoch = 0; epoch < epochs; ++epoch) {
        double total_loss = 0;
        std::size_t sectors = 0;
        for (const auto event : train_ids) {
            for (const auto& [sector, hits] : split_sectors(events[event])) {
                const auto truth = truth_edges(hits, device);
                if (truth.size(1) == 0) {
                    continue;
                }
                const auto [coordinates, track_ids] = hit_tensors(hits, device);
                const auto embedding = model.forward(coordinates);
                const auto neighbors = nearest_neighbors(embedding, coordinates.select(1, 3), mining.max_neighbors);
                const auto nearby = neighbors.edges(mining);
                const auto a = track_ids.index_select(0, nearby[0]), b = track_ids.index_select(0, nearby[1]);
                const auto negative = a.ge(0).logical_and(b.ge(0)).logical_and(a.ne(b));
                const auto hard = nearby.index_select(1, negative.nonzero().flatten());
                auto loss = squared_distances(embedding, truth).mean();
                if (hard.size(1) != 0) {
                    loss = loss + (1 - squared_distances(embedding, hard)).relu().mean();
                }
                optimizer.zero_grad();
                loss.backward();
                optimizer.step();
                total_loss += loss.item<double>();
                ++sectors;
            }
        }
        if (sectors == 0) {
            throw std::invalid_argument("Embedding training needs same-track hits in different pad rows");
        }
        std::cout << "Embedding epoch " << epoch + 1 << ": loss=" << total_loss / sectors << '\n';
    }
    model.eval();
}

GraphConfig select_graph_config(HitEmbedding& model, const std::vector<std::vector<Hit>>& events,
                                const std::vector<std::size_t>& validation_ids, GraphConfig limit,
                                torch::Device device) {
    torch::NoGradGuard guard;
    const auto half_k = std::max(1, limit.max_neighbors / 2);
    const auto half_radius = limit.radius / 2;
    std::array trials{GraphStats{{half_radius, half_k}}, GraphStats{{half_radius, limit.max_neighbors}},
                      GraphStats{{limit.radius, half_k}}, GraphStats{limit}};
    std::int64_t truth_count = 0;
    for (const auto event : validation_ids) {
        for (const auto& [sector, hits] : split_sectors(events[event])) {
            const auto [coordinates, track_ids] = hit_tensors(hits, device);
            const auto truth = truth_edges(hits, device);
            const auto nodes = coordinates.size(0);
            truth_count += truth.size(1);
            const auto truth_keys = edge_keys(truth, nodes);
            const auto rows = coordinates.select(1, 3);
            const auto neighbors = nearest_neighbors(model.forward(coordinates), rows, limit.max_neighbors);
            for (auto& trial : trials) {
                const auto edges = neighbors.edges(trial.config);
                const auto a = track_ids.index_select(0, edges[0]), b = track_ids.index_select(0, edges[1]);
                trial.edges += edges.size(1);
                trial.recovered += torch::isin(truth_keys, edge_keys(edges, nodes)).sum().item<std::int64_t>();
                trial.negative_edges += a.ge(0).logical_and(b.ge(0)).logical_and(a.ne(b)).sum().item<std::int64_t>();
            }
        }
    }
    if (truth_count == 0) {
        throw std::invalid_argument("Validation needs same-track hits in different pad rows");
    }
    auto selected = trials.back();
    const auto minimum_recovered = 0.99 * selected.recovered;
    for (const auto& trial : trials) {
        std::cout << "Validation graph: radius=" << trial.config.radius << ", max_neighbors=" << trial.config.max_neighbors
                  << ", edges/event=" << static_cast<double>(trial.edges) / validation_ids.size()
                  << ", truth recall=" << static_cast<double>(trial.recovered) / truth_count << '\n';
        if (trial.recovered >= minimum_recovered && trial.negative_edges != 0 && trial.edges < selected.edges) {
            selected = trial;
        }
    }
    if (selected.recovered == 0 || selected.negative_edges == 0) {
        throw std::invalid_argument("Validation graph needs truth edges and negative edges. Try raising the search limits.");
    }
    std::cout << "Selected graph: radius=" << selected.config.radius
              << ", max_neighbors=" << selected.config.max_neighbors << '\n';
    return selected.config;
}

} // namespace cee_tpc::detail
