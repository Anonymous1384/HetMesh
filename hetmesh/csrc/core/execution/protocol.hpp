#pragma once

#include <hetmesh/endpoint.hpp>
#include "admission.hpp"
#include "memory/registration.hpp"
#include "memory/staging.hpp"
#include "channel.hpp"
#include "copy_worker.hpp"

#include <algorithm>
#include <optional>
#include <set>

namespace hetmesh {

using Msg = ControlMsgType;

inline void require(bool valid, const char* why) {
    if (!valid) throw std::invalid_argument(why);
}

struct PreparedOp {
    uint32_t id;
    uint32_t edge;
    uint32_t phase;
    PeerHandle peer;
    uint16_t lane;
    PrimitiveKind kind;
    OpBinding binding;
    uint32_t count;
    size_t stride;
    size_t total;
    uint32_t depth;
    const TiledTransferOp* tile = nullptr;
    const StagedHopOp* stage = nullptr;

    bool local() const { return stage && stage->hop_kind != HopKind::FABRIC_RDMA; }

    bool direct() const { return kind == PrimitiveKind::REGISTERED_WRITE; }

    bool sends() const { return binding.direction == Direction::SEND; }

    RemoteMemoryDesc remote{};
    const RegisteredWriteOp* registration = nullptr;
    std::vector<RdmaSge> segments{};
    std::vector<MrRecord> registrations{};
    uint32_t sequence = 0;
    ChannelRoute route{};
    std::shared_ptr<Channel> lease{};
};

using BatchKey = std::tuple<uint32_t, PeerHandle, uint16_t>;

class PreparedTransfer {
public:
    std::map<PeerHandle, ChannelRoute> routes;
    StagingPools* storage = nullptr;
    RuntimeProgram input;
    std::vector<PreparedOp> work;
    std::map<PeerHandle, RemoteMemoryDesc> remote;
    std::map<BatchKey, std::vector<RdmaScatterWrite>> direct;
    std::set<PeerHandle> credit_peers;
    std::vector<std::pair<PeerHandle, Signal>> next_receives;
    std::optional<uint64_t> last_step;
    bool failed = false;
};

enum class Phase { IDLE, GRANTED, PACKING, POSTING, SENT, UNPACKING, DONE };

struct Chunk {
    Phase phase = Phase::IDLE;
    CreditMsg credit{};
    std::optional<uint16_t> slot;
    HmEvent event = nullptr;
    CopyWorker::Ticket copy;
    const PreparedOp* op = nullptr;
    uint32_t index = 0;
    size_t posted = 0;
    size_t pending = 0;
    bool granted = false;
    bool returned = false;
};

struct Task {
    const PreparedOp& op;
    std::vector<Chunk> chunks;
    uint32_t next = 0;
    uint32_t live = 0;
    uint32_t wire_done = 0;
    uint32_t done = 0;

    explicit Task(const PreparedOp& w) : op(w), chunks(w.count) {}
};

// Scanned in (phase, edge, operation) order, once per progress iteration.
struct WindowCursor {
    struct Cursor {
        uint32_t ahead = 0;
        std::optional<uint32_t> last;
    };

    Cursor tx, rx;
    bool packed_prefix = true;
};

enum class Admission { WAIT, PACK_ONLY, ACTIVE };

// The transport supplies completions and executes copies. All ownership,
// eligibility and retirement decisions live here and require no device SDK.
class Protocol {
    AdmissionController admission;
    std::map<uint32_t, Task*> by_id;
    std::map<std::pair<PeerHandle, uint32_t>, Task*> by_wire;
    std::map<uint32_t, uint32_t> edges;
    std::vector<uint32_t> order;
    StagingPools* pools;

    void finish(Task& task, Chunk& c);
    void sent(Task& task, Chunk& c);

public:
    PreparedTransfer& plan;
    const uint64_t seq;
    std::vector<Task> tasks;
    size_t remaining = 0;
    size_t tile_writes = 0;
    const bool tiled_window;

    Protocol(PreparedTransfer& program, uint64_t step, StagingPools* storage);
    Protocol(PreparedTransfer& program, uint64_t step, StagingPools& storage)
        : Protocol(program, step, &storage) {}
    Protocol(const Protocol&) = delete;
    Protocol& operator=(const Protocol&) = delete;

    void retire_edges();
    Admission eligibility(const Task& task, WindowCursor& cursor) const;
    bool launch(Task& task);
    void complete_event(Task& task, Chunk& c);
    void on_credit(PeerHandle peer, ControlMsgType type, uint64_t step, const CreditMsg& credit);
    Task* on_signal(PeerHandle peer, Signal signal);
    void direct_posted(PeerHandle peer, uint32_t tag);

    // Commit the cursor only after the transport accepts the batch.
    void posted(Task& task, Chunk& c, size_t count, size_t offset, size_t total) {
        if (task.op.tile) tile_writes += count;
        c.pending += count;
        c.posted = offset;
        if (offset == total) c.phase = Phase::SENT;
    }

    size_t budget(const PreparedOp& op, size_t depth, size_t capacity) const {
        if (!op.tile) return capacity;
        return tile_writes >= depth ? 0 : std::min(capacity, depth - tile_writes);
    }

    size_t bytes(const PreparedOp& w, uint32_t i) const {
        if (w.tile) return w.total / w.count;
        return std::min(w.stride, w.total - i * w.stride);
    }

    uint32_t tag(const PreparedOp& w, uint32_t i, const Chunk& c) const {
        return ImmTag{static_cast<uint32_t>(w.kind), w.route.remote_id, w.sequence,
                      c.credit.slot_id, i}
            .encode();
    }

    // Inline driver calls keep the polling path free of action lists.
    template <class Driver> void progress(Driver& driver) {
        retire_edges();
        WindowCursor cursor;
        for (auto& task : tasks) {
            const auto& w = task.op;
            if (task.done == w.count) continue;
            driver.complete_events(task);
            if (task.done == w.count || task.wire_done == w.count) continue;
            const auto mode = eligibility(task, cursor);
            if (mode == Admission::WAIT) continue;
            if (w.direct()) {
                if (w.sends() && task.chunks[0].phase == Phase::IDLE) driver.post_direct(w);
                continue;
            }
            while (task.next < w.count && task.live < w.depth && launch(task)) {
                driver.start(task, task.next++);
            }
            if (w.sends() && task.next < w.count) cursor.packed_prefix = false;
            if (mode == Admission::PACK_ONLY) continue;
            for (uint32_t i = 0; i < task.next; ++i) {
                const auto& c = task.chunks[i];
                if (c.phase == Phase::POSTING && c.granted) driver.post(task, i);
            }
        }
    }
};

} // namespace hetmesh
