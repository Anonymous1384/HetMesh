#pragma once

#include <hetmesh/program.hpp>

#include <map>
#include <set>
#include <tuple>

namespace hetmesh {

struct RegionId {
    uint32_t route_id;
    uint16_t chunk_idx;
    uint16_t region_tag;

    bool operator<(const RegionId& other) const {
        return std::tie(route_id, chunk_idx, region_tag) <
               std::tie(other.route_id, other.chunk_idx, other.region_tag);
    }
};

class CompletionTracker {
    std::set<RegionId> pending_;
    std::map<uint32_t, size_t> remaining_;

public:
    explicit CompletionTracker(const std::vector<RegionRequirement>& required) {
        for (const auto& r : required) {
            const auto kind = r.kind;
            if ((kind == RegionKind::PAYLOAD && r.region_tag != 0) ||
                (kind == RegionKind::COMPANION_SCALE && r.region_tag != 1) ||
                (kind == RegionKind::MIRRORED_HBM && r.region_tag < 2) ||
                kind > RegionKind::MIRRORED_HBM) {
                throw std::invalid_argument("invalid region tag");
            }
            if (!pending_.insert({r.route_id, r.chunk_idx, r.region_tag}).second) {
                throw std::invalid_argument("duplicate required region");
            }
            ++remaining_[r.route_id];
        }
    }

    bool mark_visible(RegionId id) {
        if (!pending_.erase(id)) throw std::logic_error("unknown or repeated visibility");
        return --remaining_.at(id.route_id) == 0;
    }

    bool ready(uint32_t route_id) const {
        auto it = remaining_.find(route_id);
        if (it == remaining_.end()) throw std::invalid_argument("unknown route");
        return it->second == 0;
    }
};

}  // namespace hetmesh
