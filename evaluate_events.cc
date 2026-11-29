#include "src/EventIO.hh"

#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace fs = std::filesystem;

int main(int argc, char** argv) try {
    if (argc < 4 || argc > 5) {
        std::cerr << "Usage: evaluate_events HITS.csv MODEL.pt OUTPUT.csv [EDGE_THRESHOLD | --edge-scores]\n";
        return 2;
    }
    const fs::path input = argv[1], checkpoint = argv[2], output = argv[3];
    if (const auto path = fs::weakly_canonical(output);
        path == fs::weakly_canonical(input) || path == fs::weakly_canonical(checkpoint)) {
        throw std::invalid_argument("The output CSV path must differ from both inputs");
    }
    std::optional<double> threshold;
    const bool dump_scores = argc == 5 && std::string_view(argv[4]) == "--edge-scores";
    if (argc == 5 && !dump_scores) {
        const std::string value = argv[4];
        std::size_t end;
        threshold = std::stod(value, &end);
        if (end != value.size()) {
            throw std::invalid_argument("Invalid edge threshold: " + value);
        }
    }
    const cee_tpc::TrackFinder finder(checkpoint.string(), threshold);
    cee_tpc::detail::write_output(output, [&](const auto& temp) {
        std::ofstream predictions(temp);
        predictions.exceptions(std::ios::failbit | std::ios::badbit);
        if (dump_scores) {
            predictions.precision(std::numeric_limits<float>::max_digits10);
            predictions << "event_id,sector,source_hit_id,target_hit_id,score\n";
        } else {
            predictions << "event_id,sector,hit_id,reco_track_id\n";
        }
        cee_tpc::detail::read_events(input, false, [&](const auto& event, const auto& hits) {
            if (dump_scores) {
                for (const auto& edge : finder.score_edges(hits)) {
                    predictions << event.id << ',' << edge.sector << ',' << edge.source_hit_id << ','
                                << edge.target_hit_id << ',' << edge.score << '\n';
                }
                return;
            }
            std::unordered_map<int, int> next_id;
            std::unordered_map<std::int64_t, int> assignments;
            for (const auto& track : finder.find_tracks(hits)) {
                const int track_id = next_id[track.sector]++;
                for (const auto hit_id : track.hit_ids) {
                    assignments.emplace(hit_id, track_id);
                }
            }
            for (const auto& hit : hits) {
                const auto found = assignments.find(hit.hit_id);
                predictions << event.id << ',' << hit.sector << ',' << hit.hit_id << ','
                            << (found == assignments.end() ? -1 : found->second) << '\n';
            }
        });
        predictions.close();
    });
    std::cout << (dump_scores ? "Edge scores: " : "Predictions: ") << output << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
