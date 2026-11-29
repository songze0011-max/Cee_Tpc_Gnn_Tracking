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

std::vector<EventSplit> train(const std::vector<std::vector<Hit>>& events, GraphCuts cuts,
                              int epochs, const std::string& checkpoint) {
    const auto device = run_device();
    validate_cuts(cuts);
    if (events.size() < 3 || epochs < 1) {
        throw std::invalid_argument("Training needs at least three events and one epoch");
    }
    std::vector<std::size_t> event_order(events.size());
    std::iota(event_order.begin(), event_order.end(), 0);
    std::mt19937 random(42);
    std::shuffle(event_order.begin(), event_order.end(), random);
    const auto split_size = std::max<std::size_t>(1, events.size() / 10);
    std::vector<EventSplit> splits(events.size(), EventSplit::train);

    std::vector<Graph> testing, validation, training;
    auto scale = torch::ones({3}, torch::kFloat32);
    bool has_positive = false, has_negative = false;
    for (std::size_t i = 0; i < event_order.size(); ++i) {
        const auto index = event_order[i];
        if (i < split_size) {
            splits[index] = EventSplit::test;
        } else if (i < 2 * split_size) {
            splits[index] = EventSplit::validation;
        }
        for (auto& graph : build_event(events[index], cuts)) {
            if (splits[index] == EventSplit::test) {
                testing.push_back(std::move(graph));
            } else if (splits[index] == EventSplit::validation) {
                validation.push_back(std::move(graph));
            } else if (graph.labels.ge(0).any().item<bool>()) {
                scale = torch::maximum(scale, graph.positions.abs().amax({0}));
                has_positive |= graph.labels.eq(1).any().item<bool>();
                has_negative |= graph.labels.eq(0).any().item<bool>();
                training.push_back(std::move(graph));
            }
        }
    }
    if (!has_positive || !has_negative) {
        throw std::invalid_argument("Training split must contain both candidate edge labels");
    }

    torch::manual_seed(42);
    EdgeGNN model(cuts, scale);
    model.to(device);
    torch::optim::AdamW optimizer(model.parameters(), torch::optim::AdamWOptions(0.001));
    torch::nn::BCEWithLogitsLoss loss_fn;
    std::cout << "Device: " << device << "\nGraphs: train=" << training.size()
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
    std::cout << "Threshold=" << threshold << ", test edge precision=" << precision
              << ", recall=" << recall << ", F1=" << f1 << '\n';

    torch::serialize::OutputArchive output, weights;
    model.to(torch::kCPU);
    model.save(weights);
    output.write("model", weights);
    output.write("max_distance", torch::tensor(cuts.max_distance, torch::kFloat64));
    output.write("max_gap", torch::tensor(cuts.max_gap, torch::kInt32));
    output.write("threshold", torch::tensor(threshold, torch::kFloat64));
    output.save_to(checkpoint);
    return splits;
}

} // namespace cee_tpc
