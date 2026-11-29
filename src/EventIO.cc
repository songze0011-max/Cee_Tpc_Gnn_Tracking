#include "EventIO.hh"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <unistd.h>

namespace fs = std::filesystem;

namespace cee_tpc::detail {
namespace {

std::vector<std::string> csv_row(std::istream& input) {
    std::vector<std::string> row;
    std::string field;
    bool quoted = false, read = false;
    for (char c; input.get(c);) {
        read = true;
        if (c == '"') {
            if (quoted && input.peek() == '"') {
                field += static_cast<char>(input.get());
            } else {
                quoted = !quoted;
            }
        } else if (!quoted && (c == ',' || c == '\n')) {
            row.push_back(std::exchange(field, {}));
            if (c == '\n') {
                return row;
            }
        } else if (quoted || c != '\r') {
            field += c;
        }
    }
    if (quoted) {
        throw std::invalid_argument("Unclosed quote in hit CSV");
    }
    if (read) {
        row.push_back(std::move(field));
    }
    return row;
}

} // namespace

void read_events(const fs::path& path, bool truth, const EventHandler& on_event) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Cannot open hit CSV: " + path.string());
    }
    const auto header = csv_row(input);
    const auto column = [&](const std::string& name) {
        const auto match = std::find(header.begin(), header.end(), name);
        if (match == header.end()) {
            throw std::invalid_argument("Missing hit CSV column: " + name);
        }
        return static_cast<std::size_t>(match - header.begin());
    };
    const auto event_col = column("event_id"), sector = column("sector"), id = column("hit_id"),
               row = column("layer"), x = column("x"), y = column("y"), z = column("z");
    const auto mc = truth ? column("mc_track_id") : 0;
    const auto source_file = std::find(header.begin(), header.end(), "source_file") - header.begin();
    const auto source_entry = std::find(header.begin(), header.end(), "source_entry") - header.begin();
    std::unordered_set<std::int64_t> seen;
    std::optional<EventKey> event;
    std::vector<cee_tpc::Hit> hits;
    for (auto record = csv_row(input); !record.empty(); record = csv_row(input)) {
        if (record.size() != header.size()) {
            throw std::invalid_argument("Invalid hit CSV row length");
        }
        const auto current = std::stoll(record[event_col]);
        const auto field = [&](std::size_t index) -> std::string_view {
            return index < record.size() ? std::string_view(record[index]) : std::string_view{};
        };
        if (!event || event->id != current) {
            if (event) {
                on_event(*event, hits);
                hits.clear();
            }
            if (!seen.insert(current).second) {
                throw std::invalid_argument("Rows for the same event must be contiguous");
            }
            event = EventKey{current, std::string(field(source_file)), std::string(field(source_entry))};
        } else if (event->source_file != field(source_file) || event->source_entry != field(source_entry)) {
            throw std::invalid_argument("Inconsistent source fields in event " + std::to_string(current));
        }
        hits.push_back({std::stoll(record[id]), std::stoi(record[sector]), std::stoi(record[row]),
                        {std::stof(record[x]), std::stof(record[y]), std::stof(record[z])},
                        truth && !record[mc].empty() ? std::stoll(record[mc]) : -1});
    }
    if (!input.eof()) {
        throw std::runtime_error("Could not finish reading hit CSV");
    }
    if (event) {
        on_event(*event, hits);
    }
}

void write_event_splits(const fs::path& path, const std::vector<EventKey>& events,
                        const std::vector<EventSplit>& splits) {
    write_output(path, [&](const auto& temp) {
        std::ofstream output(temp);
        output.exceptions(std::ios::failbit | std::ios::badbit);
        const auto field = [&](std::string_view value) {
            output << '"';
            for (char c : value) {
                if (c == '"') {
                    output << '"';
                }
                output << c;
            }
            output << '"';
        };
        output << "event_id,source_file,source_entry,split\n";
        constexpr const char* names[] = {"train", "validation", "test"};
        for (std::size_t i = 0; i < events.size(); ++i) {
            output << events[i].id << ',';
            field(events[i].source_file);
            output << ',';
            field(events[i].source_entry);
            output << ',' << names[static_cast<int>(splits[i])] << '\n';
        }
        output.close();
    });
}

void write_output(const fs::path& output, const OutputWriter& write) {
    auto temp = output.string() + ".XXXXXX";
    const auto fd = mkstemp(temp.data());
    if (fd < 0) {
        throw std::runtime_error("Cannot create temporary output for " + output.string());
    }
    close(fd);
    try {
        write(temp);
        fs::rename(temp, output);
    } catch (...) {
        std::error_code error;
        fs::remove(temp, error);
        throw;
    }
}

} // namespace cee_tpc::detail
