#include "TrackingInternal.hh"

#include <torch/cuda.h>
#include <torch/torch.h>

#include <stdexcept>

namespace cee_tpc::detail {

torch::Device run_device() {
#ifdef CEE_TPC_CPU_TEST
    return torch::kCPU;
#else
    if (!torch::cuda::is_available()) {
        throw std::runtime_error("CUDA is required. Use a CUDA-enabled LibTorch and an NVIDIA GPU.");
    }
    return torch::kCUDA;
#endif
}

} // namespace cee_tpc::detail

namespace cee_tpc {
using namespace detail;

struct TrackFinder::Impl {
    torch::Device device = run_device();
    GraphCuts cuts;
    double threshold;
    std::unique_ptr<EdgeGNN> model;

    torch::Tensor scores(const Graph& graph) const {
        return model->score(graph, device).sigmoid().cpu();
    }
};

TrackFinder::TrackFinder(const std::string& checkpoint, std::optional<double> threshold_override)
    : impl_(std::make_unique<Impl>()) {
    torch::serialize::InputArchive input, weights;
    input.load_from(checkpoint, torch::Device(torch::kCPU));
    torch::Tensor max_distance, max_gap, threshold;
    input.read("max_distance", max_distance);
    input.read("max_gap", max_gap);
    input.read("threshold", threshold);
    impl_->cuts = {max_distance.item<double>(), max_gap.item<int>()};
    impl_->threshold = threshold_override.value_or(threshold.item<double>());
    if (!(impl_->threshold >= 0 && impl_->threshold <= 1)) {
        throw std::invalid_argument("Edge threshold must be between 0 and 1");
    }
    validate_cuts(impl_->cuts);
    input.read("model", weights);
    impl_->model = std::make_unique<EdgeGNN>(impl_->cuts);
    impl_->model->load(weights);
    impl_->model->to(impl_->device);
    impl_->model->eval();
}

TrackFinder::~TrackFinder() = default;

std::vector<Track> TrackFinder::find_tracks(const std::vector<Hit>& event_hits) const {
    torch::NoGradGuard guard;
    std::vector<Track> tracks;
    for (const auto& graph : build_event(event_hits, impl_->cuts)) {
        if (graph.edges.size(1) == 0) {
            continue;
        }
        append_tracks(graph, impl_->scores(graph), impl_->threshold, tracks);
    }
    return tracks;
}

std::vector<ScoredEdge> TrackFinder::score_edges(const std::vector<Hit>& event_hits) const {
    torch::NoGradGuard guard;
    std::vector<ScoredEdge> scored;
    for (const auto& graph : build_event(event_hits, impl_->cuts)) {
        if (graph.edges.size(1) == 0) {
            continue;
        }
        const auto scores = impl_->scores(graph);
        const auto values = scores.accessor<float, 1>();
        const auto edges = graph.edges.accessor<std::int64_t, 2>();
        for (std::int64_t i = 0; i < graph.edges.size(1); ++i) {
            scored.push_back({graph.sector, graph.hit_ids[edges[0][i]], graph.hit_ids[edges[1][i]], values[i]});
        }
    }
    return scored;
}

} // namespace cee_tpc
