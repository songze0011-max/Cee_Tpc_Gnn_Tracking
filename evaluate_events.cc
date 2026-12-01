#include "src/EventIO.hh"

#include <chrono>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace fs = std::filesystem;

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void write_tracks(std::ostream& predictions, std::int64_t event_id, const std::vector<cee_tpc::Hit>& hits,
                  const std::vector<cee_tpc::Track>& tracks) {
    std::unordered_map<int, int> next_id;
    std::unordered_map<std::int64_t, int> assignments;
    for (const auto& track : tracks) {
        const int track_id = next_id[track.sector]++;
        for (const auto hit_id : track.hit_ids) {
            assignments.emplace(hit_id, track_id);
        }
    }
    for (const auto& hit : hits) {
        const auto found = assignments.find(hit.hit_id);
        predictions << event_id << ',' << hit.sector << ',' << hit.hit_id << ','
                    << (found == assignments.end() ? -1 : found->second) << '\n';
    }
}

} // namespace

int main(int argc, char** argv) try {
    if (argc < 4) {
        std::cerr << "Usage: evaluate_events HITS.csv MODEL.pt OUTPUT.csv "
                     "[[EDGE_THRESHOLD] [--timings TIMINGS.csv] | --edge-scores]\n";
        return 2;
    }
    const fs::path input = argv[1], checkpoint = argv[2], output = argv[3];
    const auto input_path = fs::weakly_canonical(input), checkpoint_path = fs::weakly_canonical(checkpoint),
               output_path = fs::weakly_canonical(output);
    if (output_path == input_path || output_path == checkpoint_path) {
        throw std::invalid_argument("The output CSV path must differ from both inputs");
    }
    std::optional<double> threshold;
    std::optional<fs::path> timing_output;
    bool dump_scores = false;
    for (int i = 4; i < argc; ++i) {
        const std::string value = argv[i];
        if (value == "--timings") {
            if (timing_output || ++i == argc || std::string_view(argv[i]).empty() ||
                std::string_view(argv[i]).starts_with("--")) {
                throw std::invalid_argument("Specify --timings once, followed by a CSV path");
            }
            timing_output = argv[i];
        } else if (value == "--edge-scores" && !dump_scores) {
            dump_scores = true;
        } else if (!threshold && !value.starts_with("--")) {
            std::size_t end;
            threshold = std::stod(value, &end);
            if (end != value.size()) {
                throw std::invalid_argument("Invalid edge threshold: " + value);
            }
        } else {
            throw std::invalid_argument("Unexpected argument: " + value);
        }
    }
    if (dump_scores && (threshold || timing_output)) {
        throw std::invalid_argument("--edge-scores cannot be combined with a threshold or --timings");
    }
    if (timing_output) {
        const auto path = fs::weakly_canonical(*timing_output);
        if (path == input_path || path == checkpoint_path || path == output_path || fs::is_directory(path)) {
            throw std::invalid_argument("The timing CSV needs a separate file path from both inputs and predictions");
        }
    }

    const auto timestamp = [&] { return timing_output ? Clock::now() : Clock::time_point{}; };
    const auto load_start = timestamp();
    const cee_tpc::TrackFinder finder(checkpoint.string(), threshold);
    const auto model_load_ms = timing_output ? elapsed_ms(load_start) : 0.0;
    double csv_read_ms = 0, prediction_write_ms = 0;
    const auto evaluate = [&](const std::string& predictions_temp, const std::string* timings_temp) {
        std::ofstream timing_csv;
        if (timings_temp) {
            timing_csv.exceptions(std::ios::failbit | std::ios::badbit);
            timing_csv.open(*timings_temp);
            timing_csv.precision(std::numeric_limits<double>::max_digits10);
            timing_csv << "event_id,n_hits,total_ms,graph_build_ms,gnn_ms,components_ms,"
                          "result_copy_wait_ms,track_assembly_ms\n";
        }
        const auto open_start = timestamp();
        std::ofstream predictions(predictions_temp);
        predictions.exceptions(std::ios::failbit | std::ios::badbit);
        if (dump_scores) {
            predictions.precision(std::numeric_limits<float>::max_digits10);
            predictions << "event_id,sector,source_hit_id,target_hit_id,score\n";
        } else {
            predictions << "event_id,sector,hit_id,reco_track_id\n";
        }
        if (timings_temp) {
            prediction_write_ms += elapsed_ms(open_start);
        }
        auto read_start = timestamp();
        cee_tpc::detail::read_events(input, false, [&](const auto& event, const auto& hits) {
            if (dump_scores) {
                for (const auto& edge : finder.score_edges(hits)) {
                    predictions << event.id << ',' << edge.sector << ',' << edge.source_hit_id << ','
                                << edge.target_hit_id << ',' << edge.score << '\n';
                }
                return;
            }
            if (!timings_temp) {
                write_tracks(predictions, event.id, hits, finder.find_tracks(hits));
                return;
            }
            csv_read_ms += elapsed_ms(read_start);
            cee_tpc::TrackFindingTimings timings;
            {
                const auto tracks = finder.find_tracks(hits, timings);
                const auto write_start = Clock::now();
                write_tracks(predictions, event.id, hits, tracks);
                prediction_write_ms += elapsed_ms(write_start);
            }
            timing_csv << event.id << ',' << hits.size() << ',' << timings.total_ms << ','
                       << timings.graph_build_ms << ',' << timings.gnn_ms << ',' << timings.components_ms << ','
                       << timings.result_copy_wait_ms << ',' << timings.track_assembly_ms << '\n';
            read_start = Clock::now();
        });
        if (timings_temp) {
            csv_read_ms += elapsed_ms(read_start);
        }
        const auto close_start = timestamp();
        predictions.close();
        if (timings_temp) {
            prediction_write_ms += elapsed_ms(close_start);
            timing_csv.close();
        }
    };

    if (timing_output) {
        cee_tpc::detail::write_output(*timing_output, [&](const auto& timings_temp) {
            cee_tpc::detail::write_output(output, [&](const auto& predictions_temp) {
                evaluate(predictions_temp, &timings_temp);
            });
        });
        std::cout << "Timings: " << *timing_output << '\n'
                  << "model_load_ms=" << model_load_ms << " csv_read_ms=" << csv_read_ms
                  << " prediction_write_ms=" << prediction_write_ms << '\n';
    } else {
        cee_tpc::detail::write_output(output, [&](const auto& temp) { evaluate(temp, nullptr); });
    }
    std::cout << (dump_scores ? "Edge scores: " : "Predictions: ") << output << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
