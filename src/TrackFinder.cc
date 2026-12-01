#include "TrackingInternal.hh"

#include <torch/cuda.h>
#include <torch/torch.h>

#ifndef CEE_TPC_CPU_TEST
#include <ATen/cuda/CUDAEvent.h>
#endif

#include <chrono>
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

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

#ifndef CEE_TPC_CPU_TEST
struct SectorTimingEvents {
    at::cuda::CUDAEvent start{cudaEventDefault};
    at::cuda::CUDAEvent scored{cudaEventDefault};
    at::cuda::CUDAEvent components_ready{cudaEventDefault};
};
#endif

} // namespace

struct TrackFinder::Impl {
    torch::Device device = run_device();
    GraphConfig graph_config;
    double threshold;
    HitEmbedding embedding;
    EdgeGNN model;

    torch::Tensor scores(const Graph& graph) {
        return model.score(graph, device).sigmoid();
    }
};

TrackFinder::TrackFinder(const std::string& checkpoint, std::optional<double> threshold_override)
    : impl_(std::make_unique<Impl>()) {
    torch::serialize::InputArchive input, weights, embedding_weights;
    input.load_from(checkpoint, torch::Device(torch::kCPU));
    if (!input.try_read("embedding", embedding_weights)) {
        throw std::invalid_argument("Checkpoint has no hit embedding. Train a new metric-learning checkpoint.");
    }
    torch::Tensor radius, max_neighbors, threshold;
    input.read("radius", radius);
    input.read("max_neighbors", max_neighbors);
    input.read("threshold", threshold);
    impl_->graph_config = {radius.item<double>(), max_neighbors.item<int>()};
    impl_->threshold = threshold_override.value_or(threshold.item<double>());
    if (!(impl_->threshold >= 0 && impl_->threshold <= 1)) {
        throw std::invalid_argument("Edge threshold must be between 0 and 1");
    }
    validate_graph_config(impl_->graph_config);
    input.read("model", weights);
    impl_->embedding.load(embedding_weights);
    impl_->embedding.to(impl_->device);
    impl_->embedding.eval();
    impl_->model.load(weights);
    impl_->model.to(impl_->device);
    impl_->model.eval();
}

TrackFinder::~TrackFinder() = default;

std::vector<Track> TrackFinder::find_tracks(const std::vector<Hit>& event_hits) const {
    return find_tracks_impl(event_hits, nullptr);
}

std::vector<Track> TrackFinder::find_tracks(const std::vector<Hit>& event_hits, TrackFindingTimings& timings) const {
    timings = {};
    return find_tracks_impl(event_hits, &timings);
}

std::vector<Track> TrackFinder::find_tracks_impl(const std::vector<Hit>& event_hits,
                                                TrackFindingTimings* timings) const {
    const auto timestamp = [&] { return timings ? Clock::now() : Clock::time_point{}; };
    const auto total_start = timestamp();
    torch::NoGradGuard guard;
    std::vector<Track> tracks;
    const auto graph_start = timestamp();
    const auto graphs = build_event(event_hits, impl_->embedding, impl_->graph_config, impl_->device);
#ifndef CEE_TPC_CPU_TEST
    std::optional<c10::cuda::CUDAStream> stream;
    if (timings && !graphs.empty()) {
        stream = c10::cuda::getCurrentCUDAStream(impl_->device.index());
        // Include the last queued GPU work in the mixed CPU/GPU build time.
        stream->synchronize();
    }
#endif
    if (timings) {
        timings->graph_build_ms = elapsed_ms(graph_start);
    }
#ifdef CEE_TPC_CPU_TEST
    for (const auto& graph : graphs) {
        if (graph.edges.size(1) == 0) {
            continue;
        }
        const auto score_start = timestamp();
        const auto scores = impl_->scores(graph);
        const auto components_start = timestamp();
        const auto components = find_cpu_components(graph, scores, impl_->threshold);
        const auto assembly_start = timestamp();
        append_track_components(graph, components.data(), tracks);
        if (timings) {
            using Milliseconds = std::chrono::duration<double, std::milli>;
            timings->gnn_ms += Milliseconds(components_start - score_start).count();
            timings->components_ms += Milliseconds(assembly_start - components_start).count();
            timings->track_assembly_ms += elapsed_ms(assembly_start);
        }
    }
#else
    std::int64_t count = 0;
    for (const auto& graph : graphs) {
        if (graph.edges.size(1) != 0) {
            count += graph.positions.size(0);
        }
    }
    if (count == 0) {
        if (timings) {
            timings->total_ms = elapsed_ms(total_start);
        }
        return tracks;
    }

    std::vector<SectorTimingEvents> sector_events;
    if (timings) {
        sector_events.reserve(graphs.size());
    }
    const auto device_components = torch::empty({count}, torch::TensorOptions().device(impl_->device).dtype(torch::kInt64));
    std::int64_t offset = 0;
    for (const auto& graph : graphs) {
        if (graph.edges.size(1) == 0) {
            continue;
        }
        const auto nodes = graph.positions.size(0);
        const auto labels = device_components.narrow(0, offset, nodes);
        if (timings) {
            sector_events.emplace_back().start.record(*stream);
        }
        const auto scores = impl_->scores(graph);
        if (timings) {
            sector_events.back().scored.record(*stream);
        }
        find_cuda_components(graph, scores, impl_->threshold, labels);
        if (timings) {
            sector_events.back().components_ready.record(*stream);
        }
        offset += nodes;
    }

    // Only component labels cross back to the host, once for the whole event.
    const auto copy_start = timestamp();
    const auto host_components = device_components.cpu();
    if (timings) {
        timings->result_copy_wait_ms = elapsed_ms(copy_start);
    }
    const auto assembly_start = timestamp();
    const auto* components = host_components.data_ptr<std::int64_t>();
    for (const auto& graph : graphs) {
        if (graph.edges.size(1) != 0) {
            append_track_components(graph, components, tracks);
            components += graph.positions.size(0);
        }
    }
    if (timings) {
        timings->track_assembly_ms = elapsed_ms(assembly_start);
    }
#endif
    if (timings) {
        timings->total_ms = elapsed_ms(total_start);
#ifndef CEE_TPC_CPU_TEST
        // The blocking copy above already waited for these events on the current stream.
        for (const auto& events : sector_events) {
            timings->gnn_ms += events.start.elapsed_time(events.scored);
            timings->components_ms += events.scored.elapsed_time(events.components_ready);
        }
#endif
    }
    return tracks;
}

std::vector<ScoredEdge> TrackFinder::score_edges(const std::vector<Hit>& event_hits) const {
    torch::NoGradGuard guard;
    std::vector<ScoredEdge> scored;
    for (const auto& graph : build_event(event_hits, impl_->embedding, impl_->graph_config, impl_->device)) {
        if (graph.edges.size(1) == 0) {
            continue;
        }
        const auto scores = impl_->scores(graph).cpu();
        const auto values = scores.accessor<float, 1>();
        const auto host_edges = graph.edges.cpu();
        const auto edges = host_edges.accessor<std::int64_t, 2>();
        for (std::int64_t i = 0; i < graph.edges.size(1); ++i) {
            scored.push_back({graph.sector, graph.hit_ids[edges[0][i]], graph.hit_ids[edges[1][i]], values[i]});
        }
    }
    return scored;
}

} // namespace cee_tpc
