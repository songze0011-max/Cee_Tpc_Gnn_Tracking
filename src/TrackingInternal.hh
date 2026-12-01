#pragma once

#include "cee_tpc/TrackFinder.hh"

#include <torch/nn/modules/container/sequential.h>
#include <torch/types.h>

#include <map>

namespace cee_tpc::detail {

struct Graph {
    int sector;
    std::vector<std::int64_t> hit_ids;
    torch::Tensor positions, edges, features, labels;
};

using SectorHits = std::vector<const Hit*>;

struct HitTensors {
    torch::Tensor coordinates, track_ids;
};

struct Neighbors {
    torch::Tensor distances, targets;
    torch::Tensor edges(GraphConfig config) const;
};

class HitEmbedding : public torch::nn::Module {
public:
    explicit HitEmbedding(torch::Tensor scale = torch::ones({4}, torch::kFloat32));
    torch::Tensor forward(const torch::Tensor& coordinates);

private:
    torch::Tensor scale_;
    torch::nn::Sequential encode{nullptr};
};

torch::Device run_device();
void validate_graph_config(GraphConfig config);
std::map<int, SectorHits> split_sectors(const std::vector<Hit>& hits);
HitTensors hit_tensors(const SectorHits& hits, torch::Device device);
Neighbors nearest_neighbors(const torch::Tensor& embedding, const torch::Tensor& rows, int max_neighbors);
std::vector<Graph> build_event(const std::vector<Hit>& hits, HitEmbedding& embedding,
                               GraphConfig config, torch::Device device);
void train_embedding(HitEmbedding& model, const std::vector<std::vector<Hit>>& events,
                     const std::vector<std::size_t>& train_ids, int epochs, torch::Device device);
GraphConfig select_graph_config(HitEmbedding& model, const std::vector<std::vector<Hit>>& events,
                                const std::vector<std::size_t>& validation_ids, GraphConfig limit,
                                torch::Device device);
std::vector<std::int64_t> find_cpu_components(const Graph& graph, const torch::Tensor& scores, double threshold);
void append_track_components(const Graph& graph, const std::int64_t* components, std::vector<Track>& tracks);
void find_cuda_components(const Graph& graph, const torch::Tensor& scores, double threshold,
                          const torch::Tensor& components);

class EdgeGNN : public torch::nn::Module {
public:
    explicit EdgeGNN(torch::Tensor node_scale = torch::ones({3}, torch::kFloat32),
                     torch::Tensor edge_scale = torch::ones({5}, torch::kFloat32));
    torch::Tensor score(const Graph& graph, const torch::Device& device);

private:
    torch::Tensor node_scale, edge_scale;
    torch::nn::Sequential encode{nullptr}, message{nullptr}, update{nullptr}, classify{nullptr};
};

} // namespace cee_tpc::detail
