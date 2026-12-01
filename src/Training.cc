#include "TrackingInternal.hh"

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>

namespace cee_tpc {
using namespace detail;

namespace {

struct Metrics {
    double precision, recall, f1;
};

using EdgeScores = std::pair<torch::Tensor, torch::Tensor>;

EdgeScores evaluate(EdgeGNN& model, const std::vector<Graph>& graphs, const torch::Device& device) {
    torch::NoGradGuard guard;
    model.eval();
    std::vector<torch::Tensor> scores, labels;
    for (const auto& graph : graphs) {
        const auto known = graph.labels.ge(0);
        if (known.any().item<bool>()) {
            scores.push_back(model.score(graph, device).sigmoid().cpu().masked_select(known));
            labels.push_back(graph.labels.masked_select(known));
        }
    }
    if (labels.empty()) {
        throw std::invalid_argument("Evaluation split has no labeled candidate edges");
    }
    return {torch::cat(scores), torch::cat(labels)};
}

Metrics metrics(const EdgeScores& data, double threshold) {
    const auto selected = data.first.ge(threshold);
    const auto truth = data.second.eq(1);
    const auto correct = selected.logical_and(truth).sum().item<double>();
    const auto n_selected = selected.sum().item<double>();
    const auto n_truth = truth.sum().item<double>();
    return {correct / std::max(1.0, n_selected), correct / std::max(1.0, n_truth),
            2 * correct / std::max(1.0, n_selected + n_truth)};
}

} // namespace

std::vector<EventSplit> train(const std::vector<std::vector<Hit>>& events, GraphConfig graph_config,
                              int epochs, const std::string& checkpoint) {
    const auto device = run_device();
    validate_graph_config(graph_config);
    if (events.size() < 3 || epochs < 1) {
        throw std::invalid_argument("Training needs at least three events and one epoch");
    }
    std::vector<std::size_t> event_order(events.size());
    std::iota(event_order.begin(), event_order.end(), 0);
    std::mt19937 random(42);
    std::shuffle(event_order.begin(), event_order.end(), random);
    const auto split_size = std::max<std::size_t>(1, events.size() / 10);
    std::vector<EventSplit> splits(events.size(), EventSplit::train);
    const auto validation_begin = event_order.begin() + split_size;
    const auto training_begin = validation_begin + split_size;
    const std::vector<std::size_t> validation_ids(validation_begin, training_begin);
    const std::vector<std::size_t> train_ids(training_begin, event_order.end());
    std::array<float, 4> input_scale{1, 1, 1, 1};
    for (const auto index : train_ids) {
        for (const auto& hit : events[index]) {
            for (std::size_t axis = 0; axis < hit.position.size(); ++axis) {
                input_scale[axis] = std::max(input_scale[axis], std::abs(hit.position[axis]));
            }
            input_scale[3] = std::max(input_scale[3], static_cast<float>(hit.row));
        }
    }
    torch::manual_seed(42);
    std::cout << "Device: " << device << '\n';
    HitEmbedding embedding(torch::tensor(std::vector<float>(input_scale.begin(), input_scale.end())));
    embedding.to(device);
    train_embedding(embedding, events, train_ids, epochs, device);
    graph_config = select_graph_config(embedding, events, validation_ids, graph_config, device);

    std::vector<Graph> testing, validation, training;
    auto edge_scale = torch::ones({5}, torch::kFloat32);
    bool has_positive = false, has_negative = false;
    for (std::size_t i = 0; i < event_order.size(); ++i) {
        const auto index = event_order[i];
        if (i < split_size) {
            splits[index] = EventSplit::test;
        } else if (i < 2 * split_size) {
            splits[index] = EventSplit::validation;
        }
        for (auto& graph : build_event(events[index], embedding, graph_config, device)) {
            graph.positions = graph.positions.cpu();
            graph.edges = graph.edges.cpu();
            graph.features = graph.features.cpu();
            graph.labels = graph.labels.cpu();
            if (splits[index] == EventSplit::test) {
                testing.push_back(std::move(graph));
            } else if (splits[index] == EventSplit::validation) {
                validation.push_back(std::move(graph));
            } else if (graph.labels.ge(0).any().item<bool>()) {
                edge_scale = torch::maximum(edge_scale, graph.features.abs().amax({0}));
                has_positive |= graph.labels.eq(1).any().item<bool>();
                has_negative |= graph.labels.eq(0).any().item<bool>();
                training.push_back(std::move(graph));
            }
        }
    }
    if (!has_positive || !has_negative) {
        throw std::invalid_argument("Training split must contain both candidate edge labels");
    }

    EdgeGNN model(torch::tensor({input_scale[0], input_scale[1], input_scale[2]}), edge_scale);
    model.to(device);
    torch::optim::AdamW optimizer(model.parameters(), torch::optim::AdamWOptions(0.001));
    torch::nn::BCEWithLogitsLoss loss_fn;
    std::cout << "Graphs: train=" << training.size()
              << ", validation=" << validation.size() << ", test=" << testing.size() << '\n';
    for (int epoch = 0; epoch < epochs; ++epoch) {
        model.train();
        std::shuffle(training.begin(), training.end(), random);
        double total_loss = 0;
        for (const auto& graph : training) {
            const auto labels = graph.labels.to(device);
            const auto known = labels.ge(0);
            optimizer.zero_grad();
            auto loss = loss_fn(model.score(graph, device).masked_select(known), labels.masked_select(known));
            loss.backward();
            optimizer.step();
            total_loss += loss.item<double>();
        }
        std::cout << "Epoch " << epoch + 1 << ": loss=" << total_loss / training.size() << '\n';
    }

    const auto val = evaluate(model, validation, device);
    if (val.second.min().item<float>() == val.second.max().item<float>()) {
        throw std::invalid_argument("Validation split must contain both edge classes to select a threshold");
    }
    double threshold = 0.5;
    double best_f1 = -1;
    for (int step = 1; step < 20; ++step) {
        const double candidate = step / 20.0;
        const double f1 = metrics(val, candidate).f1;
        if (std::pair{f1, -std::abs(candidate - 0.5)} > std::pair{best_f1, -std::abs(threshold - 0.5)}) {
            best_f1 = f1;
            threshold = candidate;
        }
    }
    const auto [precision, recall, f1] = metrics(evaluate(model, testing, device), threshold);
    std::cout << "Threshold=" << threshold << ", test candidate-edge precision=" << precision
              << ", recall=" << recall << ", F1=" << f1 << '\n';

    torch::serialize::OutputArchive output, weights, embedding_weights;
    model.to(torch::kCPU);
    model.save(weights);
    embedding.to(torch::kCPU);
    embedding.save(embedding_weights);
    output.write("model", weights);
    output.write("embedding", embedding_weights);
    output.write("radius", torch::tensor(graph_config.radius, torch::kFloat64));
    output.write("max_neighbors", torch::tensor(graph_config.max_neighbors, torch::kInt32));
    output.write("threshold", torch::tensor(threshold, torch::kFloat64));
    output.save_to(checkpoint);
    return splits;
}

} // namespace cee_tpc
