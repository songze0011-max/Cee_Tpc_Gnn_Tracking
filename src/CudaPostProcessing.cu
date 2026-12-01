#include "TrackingInternal.hh"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda/atomic>
#include <cuda_runtime.h>

namespace cee_tpc::detail {
namespace {

constexpr int block_size = 256;
using Index = std::int64_t;
using AtomicIndex = cuda::atomic_ref<Index, cuda::thread_scope_device>;

__device__ Index find_root(Index* parents, Index node) {
    auto parent = AtomicIndex(parents[node]).load(cuda::memory_order_relaxed);
    while (parent != node) {
        const auto grandparent = AtomicIndex(parents[parent]).load(cuda::memory_order_relaxed);
        if (grandparent != parent) {
            auto expected = parent;
            AtomicIndex(parents[node]).compare_exchange_strong(expected, grandparent, cuda::memory_order_relaxed);
        }
        node = parent;
        parent = grandparent;
    }
    return node;
}

__global__ void join_accepted_edges(const Index* edges, const float* scores, Index edge_count,
                                    double threshold, Index* parents) {
    const auto edge = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (edge >= edge_count || !(scores[edge] >= threshold)) {
        return;
    }

    const auto source = edges[edge];
    const auto target = edges[edge_count + edge];
    Index isolated = -1;
    AtomicIndex(parents[source]).compare_exchange_strong(isolated, source, cuda::memory_order_relaxed);
    isolated = -1;
    AtomicIndex(parents[target]).compare_exchange_strong(isolated, target, cuda::memory_order_relaxed);

    auto a = find_root(parents, source);
    auto b = find_root(parents, target);
    while (a != b) {
        const auto lower = a < b ? a : b;
        const auto higher = a < b ? b : a;
        auto expected = higher;
        // Parents only move toward smaller indices, so concurrent unions cannot form a cycle.
        if (AtomicIndex(parents[higher]).compare_exchange_strong(expected, lower, cuda::memory_order_relaxed)) {
            return;
        }
        a = find_root(parents, lower);
        b = find_root(parents, higher);
    }
}

__global__ void write_components(const Index* parents, Index nodes, Index* components) {
    const auto node = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (node < nodes) {
        auto component = parents[node];
        while (component >= 0 && parents[component] != component) {
            component = parents[component];
        }
        components[node] = component;
    }
}

} // namespace

void find_cuda_components(const Graph& graph, const torch::Tensor& scores, double threshold,
                          const torch::Tensor& components) {
    const c10::cuda::CUDAGuard guard(components.device());
    const auto stream = c10::cuda::getCurrentCUDAStream();
    const auto nodes = components.numel();
    const auto edge_count = graph.edges.size(1);
    const auto parents = torch::full({nodes}, -1, components.options());

    join_accepted_edges<<<(edge_count + block_size - 1) / block_size, block_size, 0, stream>>>(
        graph.edges.data_ptr<Index>(), scores.data_ptr<float>(), edge_count, threshold, parents.data_ptr<Index>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    write_components<<<(nodes + block_size - 1) / block_size, block_size, 0, stream>>>(
        parents.data_ptr<Index>(), nodes, components.data_ptr<Index>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace cee_tpc::detail
