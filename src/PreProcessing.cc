#include "TrackingInternal.hh"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <map>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace cee_tpc::detail {

void validate_cuts(GraphCuts cuts) {
    if (cuts.max_gap < 1 || !std::isfinite(cuts.max_distance) || cuts.max_distance <= 0) {
        throw std::invalid_argument("max-gap and max-distance must be positive");
    }
}

std::vector<Graph> build_event(const std::vector<Hit>& hits, GraphCuts cuts) {
    std::map<int, std::vector<const Hit*>> sectors;
    std::unordered_set<std::int64_t> hit_ids;
    for (const auto& hit : hits) {
        if (hit.sector < 0 || hit.row < 0 || !hit_ids.insert(hit.hit_id).second ||
            !std::all_of(hit.position.begin(), hit.position.end(), [](float x) { return std::isfinite(x); })) {
            throw std::invalid_argument("Invalid hit IDs, positions or rows in event");
        }
        sectors[hit.sector].push_back(&hit);
    }

    std::vector<Graph> result;
    for (const auto& [sector, sector_hits] : sectors) {
        Graph graph;
        graph.sector = sector;
        std::map<int, std::vector<std::int64_t>> rows;
        std::vector<float> positions, features, labels;
        std::vector<std::int64_t> sources, targets;
        for (const auto* hit : sector_hits) {
            rows[hit->row].push_back(static_cast<std::int64_t>(graph.hit_ids.size()));
            graph.hit_ids.push_back(hit->hit_id);
            positions.insert(positions.end(), hit->position.begin(), hit->position.end());
        }
        for (auto row = rows.begin(); row != rows.end(); ++row) {
            // ponytail: compare one pad-row pair at a time. Use a spatial index if occupancy warrants it.
            for (auto next = std::next(row); next != rows.end() && next->first - row->first <= cuts.max_gap; ++next) {
                for (auto src : row->second) {
                    for (auto dst : next->second) {
                        const auto& a = *sector_hits[src];
                        const auto& b = *sector_hits[dst];
                        const auto dx = b.position[0] - a.position[0];
                        const auto dy = b.position[1] - a.position[1];
                        const auto dz = b.position[2] - a.position[2];
                        const auto distance = std::hypot(dx, dy, dz);
                        if (distance <= 0 || distance > cuts.max_distance) {
                            continue;
                        }
                        sources.push_back(src);
                        targets.push_back(dst);
                        features.insert(features.end(), {dx, dy, dz, distance, static_cast<float>(b.row - a.row)});
                        const bool known = a.mc_track_id >= 0 && b.mc_track_id >= 0;
                        labels.push_back(known ? static_cast<float>(a.mc_track_id == b.mc_track_id) : -1.0f);
                    }
                }
            }
        }
        graph.positions = torch::tensor(positions, torch::kFloat32).reshape({-1, 3});
        graph.edges = torch::stack({torch::tensor(sources, torch::kInt64),
                                    torch::tensor(targets, torch::kInt64)});
        graph.features = torch::tensor(features, torch::kFloat32).reshape({-1, 5});
        graph.labels = torch::tensor(labels, torch::kFloat32);
        result.push_back(std::move(graph));
    }
    return result;
}

} // namespace cee_tpc::detail
