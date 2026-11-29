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

struct GraphCuts {
    double max_distance;
    int max_gap = 2;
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

enum class EventSplit { train, validation, test };

// Returns the split of each input event in input order.
std::vector<EventSplit> train(const std::vector<std::vector<Hit>>& events, GraphCuts cuts,
                              int epochs, const std::string& checkpoint);

class TrackFinder {
public:
    explicit TrackFinder(const std::string& checkpoint, std::optional<double> threshold_override = std::nullopt);
    ~TrackFinder();

    // Pass all hits from one event. Each returned track belongs to one sector.
    std::vector<Track> find_tracks(const std::vector<Hit>& event_hits) const;
    std::vector<ScoredEdge> score_edges(const std::vector<Hit>& event_hits) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cee_tpc
