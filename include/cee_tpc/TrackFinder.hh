#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cee_tpc {

struct Hit {
    std::int64_t hit_id;
    int sector;
    int row;
    std::array<float, 3> position;
    std::int64_t mc_track_id = -1;
};

struct GraphConfig {
    double radius = 1.0;
    int max_neighbors = 16;
};

struct Track {
    int sector;
    std::vector<std::int64_t> hit_ids;
};

struct ScoredEdge {
    int sector;
    std::int64_t source_hit_id, target_hit_id;
    float score;
};

struct TrackFindingTimings {
    // Wall-clock time for the entire track finder and for mixed CPU/GPU graph building.
    double total_ms = 0;
    double graph_build_ms = 0;
    // CUDA stream intervals summed across sectors, or wall-clock time in the CPU build.
    double gnn_ms = 0;
    double components_ms = 0;
    // Wall-clock time. Copy wait may include outstanding GPU computation.
    double result_copy_wait_ms = 0;
    double track_assembly_ms = 0;
};

enum class EventSplit { train, validation, test };

// Returns the split of each input event in input order.
std::vector<EventSplit> train(const std::vector<std::vector<Hit>>& events, GraphConfig graph_config,
                              int epochs, const std::string& checkpoint);

class TrackFinder {
public:
    explicit TrackFinder(const std::string& checkpoint, std::optional<double> threshold_override = std::nullopt);
    ~TrackFinder();

    // Pass all hits from one event. Each returned track belongs to one sector.
    std::vector<Track> find_tracks(const std::vector<Hit>& event_hits) const;
    // Overwrites timings with the measurements for this event.
    std::vector<Track> find_tracks(const std::vector<Hit>& event_hits, TrackFindingTimings& timings) const;
    std::vector<ScoredEdge> score_edges(const std::vector<Hit>& event_hits) const;

private:
    std::vector<Track> find_tracks_impl(const std::vector<Hit>& event_hits, TrackFindingTimings* timings) const;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cee_tpc
