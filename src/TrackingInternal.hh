#pragma once

#include "cee_tpc/TrackFinder.hh"

#include <torch/nn/modules/container/sequential.h>
#include <torch/types.h>

namespace cee_tpc::detail {

struct Graph {
    int sector;
    std::vector<std::int64_t> hit_ids;
    torch::Tensor positions, edges, features, labels;
};

torch::Device run_device();
void validate_cuts(GraphCuts cuts);
std::vector<Graph> build_event(const std::vector<Hit>& hits, GraphCuts cuts);
void append_tracks(const Graph& graph, const torch::Tensor& scores,
                   double threshold, std::vector<Track>& tracks);

class EdgeGNN : public torch::nn::Module {
public:
    EdgeGNN(GraphCuts cuts, torch::Tensor scale = torch::ones({3}, torch::kFloat32));
    torch::Tensor score(const Graph& graph, const torch::Device& device);

private:
    torch::Tensor node_scale, edge_scale;
    torch::nn::Sequential encode{nullptr}, message{nullptr}, update{nullptr}, classify{nullptr};
};

} // namespace cee_tpc::detail
