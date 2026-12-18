#pragma once

#include <hetmesh/program.hpp>

#include <map>
#include <set>
#include <utility>

namespace hetmesh {

class AdmissionController {
    AdmissionConfig config_;
    std::set<std::pair<uint32_t, uint32_t>> pending_;
    std::map<uint32_t, uint32_t> active_;
    std::set<uint32_t> registered_;
    bool started_ = false;

public:
    explicit AdmissionController(AdmissionConfig config = {}) : config_(config) {
        config_.validate();
    }

    void register_edge(uint32_t phase, uint32_t edge_id) {
        if (started_) throw std::logic_error("admission already started");
        if (!registered_.insert(edge_id).second) throw std::invalid_argument("duplicate edge");
        pending_.emplace(phase, edge_id);
    }

    std::vector<uint32_t> admit_ready() {
        started_ = true;
        std::vector<uint32_t> result;
        while (!pending_.empty()) {
            const auto [phase, edge] = *pending_.begin();
            if (config_.policy == AdmissionPolicy::WINDOW &&
                active_.size() >= config_.window_size) break;
            if (config_.policy == AdmissionPolicy::PHASE_BARRIER && !active_.empty() &&
                active_.begin()->second != phase) break;
            active_.emplace(edge, phase);
            pending_.erase(pending_.begin());
            result.push_back(edge);
        }
        return result;
    }

    bool active(uint32_t edge_id) const { return active_.count(edge_id) != 0; }

    void complete_edge(uint32_t edge_id) {
        if (!active_.erase(edge_id)) throw std::logic_error("edge is not active");
    }
};

}  // namespace hetmesh
