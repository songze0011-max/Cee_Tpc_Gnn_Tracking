#include "TrackingInternal.hh"

#include <torch/nn/modules/activation.h>
#include <torch/nn/modules/linear.h>

#include <utility>

namespace cee_tpc::detail {

EdgeGNN::EdgeGNN(GraphCuts cuts, torch::Tensor scale) {
    constexpr int hidden = 32;
    constexpr int edge_input = 2 * hidden + 5;
    const auto distance = static_cast<float>(cuts.max_distance);
    node_scale = register_buffer("node_scale", std::move(scale));
    edge_scale = register_buffer("edge_scale", torch::tensor({distance, distance, distance, distance,
                                                             static_cast<float>(cuts.max_gap)}));
    encode = register_module("encode", torch::nn::Sequential(torch::nn::Linear(3, hidden), torch::nn::ReLU()));
    message = register_module("message", torch::nn::Sequential(torch::nn::Linear(edge_input, hidden), torch::nn::ReLU()));
    update = register_module("update", torch::nn::Sequential(torch::nn::Linear(2 * hidden, hidden), torch::nn::ReLU()));
    classify = register_module("classify", torch::nn::Sequential(torch::nn::Linear(edge_input, hidden),
                                                                torch::nn::ReLU(), torch::nn::Linear(hidden, 1)));
}

torch::Tensor EdgeGNN::score(const Graph& graph, const torch::Device& device) {
    const auto edge_index = graph.edges.to(device);
    const auto src = edge_index[0];
    const auto dst = edge_index[1];
    const auto features = graph.features.to(device) / edge_scale;
    auto nodes = encode->forward(graph.positions.to(device) / node_scale);
    const auto degree = torch::bincount(edge_index.flatten(), {}, nodes.size(0)).clamp_min(1).unsqueeze(1);
    const auto edge_input = [&] {
        return torch::cat({nodes.index_select(0, src), nodes.index_select(0, dst), features}, 1);
    };
    for (int round = 0; round < 2; ++round) {
        const auto messages = message->forward(edge_input());
        auto neighbors = torch::zeros_like(nodes);
        neighbors.index_add_(0, src, messages);
        neighbors.index_add_(0, dst, messages);
        nodes = nodes + update->forward(torch::cat({nodes, neighbors / degree}, 1));
    }
    return classify->forward(edge_input()).squeeze(1);
}

} // namespace cee_tpc::detail
