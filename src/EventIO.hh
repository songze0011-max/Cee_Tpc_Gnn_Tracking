#pragma once

#include "cee_tpc/TrackFinder.hh"

#include <filesystem>
#include <functional>

namespace cee_tpc::detail {

struct EventKey {
    std::int64_t id;
    std::string source_file, source_entry;
};

using EventHandler = std::function<void(const EventKey&, std::vector<Hit>&)>;
using OutputWriter = std::function<void(const std::string&)>;

void read_events(const std::filesystem::path& path, bool truth, const EventHandler& on_event);
void write_event_splits(const std::filesystem::path& path, const std::vector<EventKey>& events,
                        const std::vector<EventSplit>& splits);
void write_output(const std::filesystem::path& output, const OutputWriter& write);

} // namespace cee_tpc::detail
