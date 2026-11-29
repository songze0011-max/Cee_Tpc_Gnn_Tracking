#include "src/EventIO.hh"

#include <iostream>
#include <stdexcept>
#include <utility>

namespace fs = std::filesystem;

int main(int argc, char** argv) try {
    if (argc < 4 || argc > 7) {
        std::cerr << "Usage: train HITS.csv MODEL.pt MAX_DISTANCE [MAX_GAP] [EPOCHS] [EVENT_SPLIT.csv]\n";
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
    const cee_tpc::GraphCuts cuts{std::stod(argv[3]), argc >= 5 ? std::stoi(argv[4]) : 2};
    const int epochs = argc >= 6 ? std::stoi(argv[5]) : 20;
    std::vector<std::vector<cee_tpc::Hit>> events;
    std::vector<cee_tpc::detail::EventKey> event_keys;
    cee_tpc::detail::read_events(input, true, [&](const auto& key, auto& hits) {
        event_keys.push_back(key);
        events.push_back(std::move(hits));
    });
    cee_tpc::detail::write_output(model, [&](const auto& temp) {
        const auto splits = cee_tpc::train(events, cuts, epochs, temp);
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
