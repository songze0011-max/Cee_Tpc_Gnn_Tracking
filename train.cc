#include "src/EventIO.hh"

#include <iostream>
#include <stdexcept>
#include <utility>

namespace fs = std::filesystem;

int main(int argc, char** argv) try {
    if (argc < 3 || argc > 7) {
        std::cerr << "Usage: train HITS.csv MODEL.pt [MAX_RADIUS [MAX_NEIGHBORS [EPOCHS [EVENT_SPLIT.csv]]]]\n";
        return 2;
    }
    const fs::path input = argv[1], model = argv[2];
    const auto input_path = fs::weakly_canonical(input), model_path = fs::weakly_canonical(model);
    if (input_path == model_path) {
        throw std::invalid_argument("The checkpoint path must differ from the hits CSV");
    }
    if (argc == 7) {
        const auto split_path = fs::weakly_canonical(argv[6]);
        if (split_path == input_path || split_path == model_path) {
            throw std::invalid_argument("The event split path must differ from the hits and checkpoint paths");
        }
    }
    cee_tpc::GraphConfig graph_config;
    if (argc >= 4) {
        graph_config.radius = std::stod(argv[3]);
    }
    if (argc >= 5) {
        graph_config.max_neighbors = std::stoi(argv[4]);
    }
    const int epochs = argc >= 6 ? std::stoi(argv[5]) : 20;
    std::vector<std::vector<cee_tpc::Hit>> events;
    std::vector<cee_tpc::detail::EventKey> event_keys;
    cee_tpc::detail::read_events(input, true, [&](const auto& key, auto& hits) {
        event_keys.push_back(key);
        events.push_back(std::move(hits));
    });
    cee_tpc::detail::write_output(model, [&](const auto& temp) {
        const auto splits = cee_tpc::train(events, graph_config, epochs, temp);
        if (argc == 7) {
            cee_tpc::detail::write_event_splits(argv[6], event_keys, splits);
        }
    });
    std::cout << "Checkpoint: " << model << '\n';
    if (argc == 7) {
        std::cout << "Event splits: " << argv[6] << '\n';
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
