#include "completion.hpp"
#include "transport/wire.hpp"

#include <limits>
#include <map>
#include <set>
#include <utility>

namespace hetmesh {

uint32_t ImmTag::encode() const {
    if (kind > 3 || channel_id > 63 || op_seq > 63 || slot_id > 127 || chunk_idx > 2047) {
        throw std::invalid_argument("immediate field out of range");
    }
    return (kind << 30) | (channel_id << 24) | (op_seq << 18) | (slot_id << 11) | chunk_idx;
}

ImmTag ImmTag::decode(uint32_t bits) {
    return {bits >> 30, (bits >> 24) & 63, (bits >> 18) & 63, (bits >> 11) & 127, bits & 2047};
}

namespace {

using Regions = std::vector<RegionRequirement>;

bool send_pool(HopKind kind) {
    return kind == HopKind::LOCAL_RELAY || kind == HopKind::CONVERT_PACK;
}

void check_rect(size_t offset, size_t pitch, const CopyRectSpec& rect) {
    const auto limit = std::numeric_limits<size_t>::max();
    if (!rect.width || !rect.height || pitch < rect.width || offset > limit - rect.width ||
        rect.height - 1 > (limit - offset - rect.width) / pitch) {
        throw std::invalid_argument("invalid rectangle geometry");
    }
}

size_t packed_bytes(const TiledTransferOp& op) {
    size_t bytes = 0;
    for (const auto& rect : op.rects) {
        check_rect(rect.src_offset, rect.src_pitch, rect);
        check_rect(rect.dst_offset, rect.dst_pitch, rect);
        if (rect.height > (op.tile_bytes - bytes) / rect.width) {
            throw std::invalid_argument("rectangles exceed tile capacity");
        }
        bytes += rect.height * rect.width;
    }
    if (!bytes) throw std::invalid_argument("empty tile");
    return bytes;
}

// Explicit requirements may add mirrors or spell out the default regions.
Regions destination_regions(const TransferProgram& program) {
    Regions all;
    auto add = [&](uint32_t route, uint32_t count, bool scale, const Regions& extra) {
        std::set<std::pair<uint16_t, uint16_t>> tags;
        for (const auto& r : extra) {
            if (r.route_id != route || r.chunk_idx >= count) {
                throw std::invalid_argument("region outside operation");
            }
            tags.emplace(r.chunk_idx, r.region_tag);
            all.push_back(r);
        }
        for (uint16_t i = 0; i < count; ++i) {
            if (!tags.count({i, 0})) all.push_back({route, i, RegionKind::PAYLOAD});
            if (scale && !tags.count({i, 1}))
                all.push_back({route, i, RegionKind::COMPANION_SCALE});
        }
    };
    std::set<uint32_t> producers;
    std::set<uint32_t> scaled;
    for (const auto& op : program.staged_hops) {
        if (op.depends_on_op) producers.insert(*op.depends_on_op);
        if (op.requires_scale) scaled.insert(op.route_id);
    }
    for (const auto& op : program.staged_hops) {
        if (!producers.count(op.op_id)) {
            add(op.route_id, op.chunk_count, scaled.count(op.route_id), op.required_regions);
        } else if (!op.required_regions.empty()) {
            throw std::invalid_argument("only destination hops declare visible regions");
        }
    }
    for (const auto& op : program.tiled_transfers) {
        add(op.route_id, op.tile_count, false, op.required_regions);
    }
    return all;
}

} // namespace

void TransferProgram::validate(const EndpointConfig& config, bool bind_addresses) const {
    config.validate();
    admission.validate();
    std::set<uint32_t> ids;
    std::map<int32_t, unsigned> peer_ops;
    std::map<uint32_t, uint32_t> phases;
    std::map<std::pair<uint32_t, int32_t>, uint16_t> lanes;
    auto check = [&](const auto& op) {
        if (!ids.insert(op.op_id).second) throw std::invalid_argument("duplicate operation ID");
        if (op.peer_rank < 0 || ++peer_ops[op.peer_rank] > 64) {
            throw std::invalid_argument("invalid peer or exhausted peer sequence space");
        }
        if (op.lane_id >= config.qp_lanes_per_peer ||
            lanes.emplace(std::make_pair(op.edge_id, op.peer_rank), op.lane_id).first->second !=
                op.lane_id) {
            throw std::invalid_argument("inconsistent edge lane");
        }
        if (phases.emplace(op.edge_id, op.phase).first->second != op.phase) {
            throw std::invalid_argument("inconsistent edge phase");
        }
    };
    for (const auto& op : registered_writes) {
        check(op);
        if (!op.byte_length || (!bind_addresses && (!op.local_addr || !op.remote_addr)) ||
            op.byte_length > UINTPTR_MAX - op.local_addr ||
            op.byte_length > UINT64_MAX - op.remote_addr) {
            throw std::invalid_argument("invalid registered write range");
        }
    }
    for (const auto& op : tiled_transfers) {
        check(op);
        if (!op.tile_bytes || op.tile_bytes > config.staging_slot_bytes || !op.wr_chunk_bytes ||
            !op.pipeline_depth || !op.tile_count || op.tile_count > 2048 ||
            op.tile_bytes > SIZE_MAX / op.tile_count) {
            throw std::invalid_argument("invalid tiled transfer");
        }
        packed_bytes(op);
    }
    std::map<uint32_t, const StagedHopOp*> hops;
    std::map<uint32_t, uint32_t> children;
    for (const auto& op : staged_hops) {
        check(op);
        if (!op.total_bytes || !op.chunk_bytes || op.chunk_bytes > config.staging_slot_bytes ||
            op.chunk_count != 1 + (op.total_bytes - 1) / op.chunk_bytes || op.chunk_count > 2048 ||
            !op.fanout_readers || op.hop_kind < HopKind::LOCAL_RELAY ||
            op.hop_kind > HopKind::CONVERT_UNPACK) {
            throw std::invalid_argument("invalid staged hop");
        }
        hops.emplace(op.op_id, &op);
        if (op.depends_on_op) ++children[*op.depends_on_op];
    }

    // A chunk holds its producer slot until every consumer has read it.
    // All edges in that dependency tree must be admissible together.
    std::set<std::pair<uint32_t, uint32_t>> order;
    for (auto [edge, phase] : phases) order.emplace(phase, edge);
    std::map<uint32_t, uint32_t> position;
    for (auto entry : order) position.emplace(entry.second, position.size());
    std::map<uint32_t, std::set<uint32_t>> edges;
    std::map<std::pair<uint32_t, bool>, uint32_t> capacity;
    std::map<std::tuple<uint32_t, bool, int32_t>, uint32_t> per_peer;
    for (const auto& op : staged_hops) {
        if (children.count(op.op_id) && children.at(op.op_id) != op.fanout_readers) {
            throw std::invalid_argument("reader count differs from downstream hops");
        }
        const auto* root = &op;
        size_t distance = 0;
        while (root->depends_on_op) {
            auto parent = hops.find(*root->depends_on_op);
            if (parent == hops.end() || ++distance >= hops.size()) {
                throw std::invalid_argument("missing or cyclic staged dependency");
            }
            root = parent->second;
            if (root->chunk_count != op.chunk_count) {
                throw std::invalid_argument("incompatible chunk boundaries");
            }
            if (admission.policy == AdmissionPolicy::PHASE_BARRIER && root->phase != op.phase) {
                throw std::invalid_argument("slot dependency crosses a phase barrier");
            }
        }
        auto& span = edges[root->op_id];
        span.insert(position.at(op.edge_id));
        if (admission.policy == AdmissionPolicy::WINDOW &&
            *span.rbegin() - *span.begin() >= admission.window_size) {
            throw std::invalid_argument("slot dependency cannot fit admission window");
        }
        const bool send = send_pool(op.hop_kind);
        if (++capacity[{root->op_id, send}] >
                (send ? config.send_pool_slots : config.recv_pool_slots) ||
            ++per_peer[{root->op_id, send, op.peer_rank}] > config.max_slots_per_peer) {
            throw std::invalid_argument("one chunk cannot fit its staging pools");
        }
    }
    (void)CompletionTracker(destination_regions(*this));
}

} // namespace hetmesh
