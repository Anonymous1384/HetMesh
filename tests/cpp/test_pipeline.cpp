#include "check.hpp"
#include "execution/protocol.hpp"
#include <hetmesh/hetmesh.hpp>

#include <atomic>
#include <thread>

using namespace hetmesh;

static void codec() {
    CHECK((ImmTag{3, 63, 63, 127, 2047}.encode() == UINT32_MAX));
    for (uint32_t raw : {0u, 1u, 0x72531492u, UINT32_MAX}) {
        CHECK(ImmTag::decode(raw).encode() == raw);
    }
    EXPECT_ERROR(std::invalid_argument, (ImmTag{4, 0, 0, 0, 0}.encode()));
    EXPECT_ERROR(std::invalid_argument, (ImmTag{0, 64, 0, 0, 0}.encode()));
    EXPECT_ERROR(std::invalid_argument, (ImmTag{0, 0, 64, 0, 0}.encode()));
    EXPECT_ERROR(std::invalid_argument, (ImmTag{0, 0, 0, 128, 0}.encode()));
    EXPECT_ERROR(std::invalid_argument, (ImmTag{0, 0, 0, 0, 2048}.encode()));
}

static RegisteredWriteOp direct(uint32_t id, uint32_t phase) {
    return {id, 0, 1, 4096, 8192, 9, 512, 100 + id, phase, id};
}

static StagedHopOp stage(uint32_t id, HopKind kind, uint32_t count = 1) {
    StagedHopOp op;
    op.op_id = id;
    op.route_id = 3;
    op.peer_rank = 0;
    op.hop_kind = kind;
    op.chunk_count = count;
    op.chunk_bytes = 64;
    op.total_bytes = count * 64 - 11;
    return op;
}

// Test driver for the production scheduler. Only device I/O is replaced:
// launches and doorbells are recorded, completions arrive explicitly.
struct Driver {
    Protocol& protocol;
    std::vector<uint32_t> starts{};
    std::vector<uint32_t> posts{};

    void poll() { protocol.progress(*this); }

    void complete_events(Task&) {}

    void start(Task& task, uint32_t) { starts.push_back(task.op.id); }

    void post_direct(const PreparedOp& op) {
        posts.push_back(op.id);
        protocol.direct_posted(op.peer, protocol.tag(op, 0, {}));
    }

    void post(Task& task, uint32_t i) {
        auto& c = task.chunks[i];
        const auto& op = task.op;
        auto available = protocol.budget(op, 4, 512);
        if (!available) return;
        auto total = protocol.bytes(op, i);
        auto size = op.tile ? op.tile->wr_chunk_bytes : total;
        auto count = std::min(available, 1 + (total - c.posted - 1) / size);
        posts.push_back(op.id);
        protocol.posted(task, c, count, std::min(total, c.posted + count * size), total);
    }
};

static PreparedOp operation(uint32_t id, PrimitiveKind kind, Direction direction,
                            uint32_t count = 1, size_t stride = 64) {
    PreparedOp op{id, id, 0, id, 1, kind, {}, count, stride, count * stride, 4};
    op.binding.direction = direction;
    op.route = {id, 15, 1, 15, 1};
    return op;
}

static Signal completion(const Protocol& protocol, const Task& task, uint32_t index = 0) {
    return {task.op.lane, protocol.tag(task.op, index, task.chunks[index]), !task.op.sends(), task.op.route.local_epoch};
}

static CreditMsg grant(const PreparedOp& op, uint16_t i = 0) {
    return {op.id, i, i, 17, 4096, 23};
}

static void registered_writes() {
    PreparedTransfer plan;
    plan.input.program.admission = {AdmissionPolicy::PHASE_BARRIER, 0};
    plan.work = {operation(1, PrimitiveKind::REGISTERED_WRITE, Direction::SEND),
                 operation(2, PrimitiveKind::REGISTERED_WRITE, Direction::RECEIVE)};
    plan.work[1].phase = 1;
    plan.next_receives.reserve(1);
    StagingPools pools(EndpointConfig{});
    Protocol p(plan, 7, pools);
    Driver io{p};
    io.poll();
    CHECK(io.posts == std::vector<uint32_t>{1});
    CHECK(!pools.send.leased_slots() && !pools.receive.leased_slots());
    auto tx = completion(p, p.tasks[0]);
    CHECK(ImmTag::decode(tx.tag).channel_id == 15);
    CHECK(ImmTag::decode(tx.tag).kind == 0);
    EXPECT_ERROR(std::invalid_argument, p.on_signal(1, {0, tx.tag, false, 1}));
    EXPECT_ERROR(std::invalid_argument, p.on_signal(1, {1, tx.tag ^ (1u << 24), false, 1}));
    CHECK(!p.on_signal(1, tx));
    EXPECT_ERROR(std::invalid_argument, p.on_signal(1, tx));
    io.poll();
    auto& rx = p.tasks[1];
    CHECK(p.on_signal(2, completion(p, rx)) == &rx);
    CHECK(p.remaining == 1);
    CHECK(!p.on_signal(2, completion(p, rx)) && plan.next_receives.size() == 1);
    p.complete_event(rx, rx.chunks[0]);
    CHECK(!p.remaining);
}

static void relay_pipeline() {
    EndpointConfig config;
    config.recv_pool_slots = 2;
    StagingPools pools(config);
    PreparedTransfer plan;
    auto incoming = stage(1, HopKind::FABRIC_RDMA, 3);
    auto relay = stage(2, HopKind::LOCAL_RELAY, 3);
    relay.depends_on_op = 1;
    for (auto* hop : {&incoming, &relay}) {
        auto w = operation(hop->op_id, PrimitiveKind::STAGED_TRANSFER, Direction::RECEIVE, 3);
        w.stage = hop;
        w.total = hop->total_bytes;
        plan.work.push_back(w);
    }
    Protocol p(plan, 1, pools);
    Driver io{p};
    io.poll();
    auto& rx = p.tasks[0];
    auto& local = p.tasks[1];
    CHECK(rx.next == 2 && !local.next && pools.receive.leased_slots() == 2);
    CHECK(p.bytes(rx.op, 2) == 53);
    auto receive = [&](uint16_t i) {
        auto& c = rx.chunks[i];
        c.credit.slot_id = c.slot.value();
        auto signal = completion(p, rx, i);
        CHECK(p.on_signal(rx.op.peer, signal) == &rx);
        EXPECT_ERROR(std::invalid_argument, p.on_signal(rx.op.peer, signal));
        return signal;
    };
    auto delayed = receive(1);
    io.poll();
    CHECK(rx.next == 2 && !local.next);
    p.complete_event(rx, rx.chunks[1]);
    io.poll();
    CHECK(rx.next == 3 && rx.chunks[2].slot == 1 && !local.next);
    EXPECT_ERROR(std::invalid_argument, p.on_signal(rx.op.peer, delayed));
    receive(0);
    p.complete_event(rx, rx.chunks[0]);
    io.poll();
    CHECK(local.next == 2 && pools.receive.leased_slots() == 1);
    receive(2);
    p.complete_event(rx, rx.chunks[2]);
    io.poll();
    CHECK(local.next == 3 && !pools.receive.leased_slots());
    for (auto& c : local.chunks) p.complete_event(local, c);
    CHECK(!p.remaining);
}

static void staged_credits() {
    constexpr size_t mib = 1 << 20;
    EndpointConfig config;
    config.max_slots_per_peer = 8;
    StagingPools pools(config);
    PreparedTransfer plan;
    auto op = operation(1, PrimitiveKind::STAGED_TRANSFER, Direction::SEND, 64, mib);
    op.depth = 8;
    plan.work.push_back(op);
    plan.remote[1] = {4096, 8 * mib, 23};
    Protocol p(plan, 9, pools);
    Driver io{p};
    auto& tx = p.tasks.front();
    io.poll();
    CHECK(!tx.next);
    EXPECT_ERROR(std::invalid_argument, p.on_credit(1, Msg::CREDIT_GRANT, 8, grant(op)));
    for (uint16_t first = 0; first < 64; first += 8) {
        for (uint16_t i = first; i < first + 8; ++i) {
            auto g = grant(op, i);
            g.slot_id = i % 8;
            g.generation = first / 8;
            g.remote_addr += g.slot_id * mib;
            p.on_credit(1, Msg::CREDIT_GRANT, 9, g);
            EXPECT_ERROR(std::invalid_argument, p.on_credit(1, Msg::CREDIT_GRANT, 9, g));
        }
        io.poll();
        CHECK(tx.live == 8 && pools.send.leased_slots() == 8);
        for (uint16_t i = first; i < first + 8; ++i) p.complete_event(tx, tx.chunks[i]);
        io.poll();
        for (int i = first + 7; i >= first; --i) {
            auto& c = tx.chunks[i];
            auto signal = completion(p, tx, i);
            auto stale = c.credit;
            ++stale.generation;
            EXPECT_ERROR(std::invalid_argument, p.on_credit(1, Msg::CREDIT_RETURN, 9, stale));
            if (i % 2) {
                p.on_credit(1, Msg::CREDIT_RETURN, 9, c.credit);
                CHECK(c.slot.has_value());
                p.on_signal(1, signal);
            } else {
                p.on_signal(1, signal);
                CHECK(!c.slot && c.phase == Phase::SENT);
                p.on_credit(1, Msg::CREDIT_RETURN, 9, c.credit);
            }
            CHECK(c.phase == Phase::DONE);
            EXPECT_ERROR(std::invalid_argument, p.on_credit(1, Msg::CREDIT_RETURN, 9, c.credit));
        }
    }
    CHECK(io.posts.size() == 64 && !p.remaining && !pools.send.leased_slots());
}

static void converted_fanout() {
    PreparedTransfer plan;
    auto pack = stage(1, HopKind::CONVERT_PACK);
    pack.fanout_readers = 2;
    pack.requires_scale = true;
    auto a = stage(2, HopKind::LOCAL_FANOUT);
    a.depends_on_op = 1;
    a.required_regions = {{3, 0, RegionKind::MIRRORED_HBM, 2}};
    auto b = a;
    b.op_id = 3;
    b.route_id = 4;
    b.required_regions.clear();
    plan.input.program.staged_hops = {pack, a, b};
    plan.input.program.validate();
    StagingPools pools(EndpointConfig{});
    for (const auto& hop : plan.input.program.staged_hops) {
        auto w = operation(hop.op_id, PrimitiveKind::STAGED_TRANSFER, Direction::RECEIVE);
        w.stage = &hop;
        plan.work.push_back(w);
    }
    Protocol p(plan, 0, pools);
    Driver io{p};
    io.poll();
    CHECK(io.starts == std::vector<uint32_t>{1});
    p.complete_event(p.tasks[0], p.tasks[0].chunks[0]);
    io.poll();
    CHECK(io.starts == std::vector<uint32_t>{1, 2, 3});
    for (int i : {2, 1}) {
        auto& task = p.tasks[i];
        p.complete_event(task, task.chunks[0]);
        EXPECT_ERROR(std::invalid_argument, p.complete_event(task, task.chunks[0]));
    }
    CHECK(!p.remaining);
}

static void tiled_window() {
    constexpr size_t mib = 1 << 20;
    TiledTransferOp tile;
    tile.wr_chunk_bytes = mib;
    tile.tile_bytes = 7 * mib;
    tile.pipeline_depth = 4;
    PreparedTransfer plan;
    plan.input.program.admission = {AdmissionPolicy::WINDOW, 1};
    for (uint32_t i = 0; i < 5; ++i) {
        auto direction = i % 2 ? Direction::RECEIVE : Direction::SEND;
        auto w = operation(i, PrimitiveKind::TILED_TRANSFER, direction, 1, tile.tile_bytes);
        w.tile = &tile;
        plan.work.push_back(w);
        plan.input.program.tiled_transfers.push_back(tile);
        plan.remote[i] = {4096, tile.tile_bytes, 23};
    }
    StagingPools pools(EndpointConfig{});
    Protocol p(plan, 0, pools);
    Driver io{p};
    io.poll();
    CHECK(io.starts == std::vector<uint32_t>{0, 1, 2});
    auto& first = p.tasks[0];
    auto& second = p.tasks[2];
    p.complete_event(first, first.chunks[0]);
    p.complete_event(second, second.chunks[0]);
    io.poll();
    CHECK(io.posts.empty());
    for (auto& task : p.tasks) {
        if (task.op.sends()) p.on_credit(task.op.peer, Msg::CREDIT_GRANT, 0, grant(task.op));
    }
    io.poll();
    CHECK(io.posts == std::vector<uint32_t>{0});
    CHECK(p.tile_writes == 4 && first.chunks[0].posted == 4 * mib);
    auto rx = [&](Task& task) {
        task.chunks[0].credit.slot_id = task.chunks[0].slot.value();
        CHECK(p.on_signal(task.op.peer, completion(p, task)) == &task);
    };
    rx(p.tasks[1]);
    io.poll();
    CHECK(p.tasks[3].live == 1 && second.chunks[0].posted == 0);
    CHECK(pools.receive.leased_slots() == 2);
    for (uint32_t index : {0, 2, 4}) {
        auto& task = p.tasks[index];
        auto& c = task.chunks[0];
        if (index == 4) p.complete_event(task, c);
        io.poll();
        CHECK(c.pending == 4);
        for (int i = 0; i < 4; ++i) p.on_signal(index, completion(p, task));
        CHECK(!task.wire_done);
        io.poll();
        CHECK(c.pending == 3 && c.phase == Phase::SENT);
        for (int i = 0; i < 3; ++i) p.on_signal(index, completion(p, task));
        CHECK(task.wire_done == 1 && !c.slot && !task.done);
        io.poll();
        p.on_credit(index, Msg::CREDIT_RETURN, 0, c.credit);
    }
    rx(p.tasks[3]);
    for (int i : {1, 3}) p.complete_event(p.tasks[i], p.tasks[i].chunks[0]);
    CHECK(!p.remaining && !p.tile_writes && !pools.receive.leased_slots());
}

static void tile_depth() {
    EndpointConfig config;
    config.pipeline_depth = 4;
    StagingPools pools(config);
    PreparedTransfer plan;
    plan.input.program.admission = {AdmissionPolicy::WINDOW, 1};
    TiledTransferOp tile;
    tile.tile_bytes = tile.wr_chunk_bytes = 64;
    tile.pipeline_depth = 4;
    for (uint32_t peer : {0, 1}) {
        tile.tile_count = peer ? 1 : 5;
        auto w = operation(peer, PrimitiveKind::TILED_TRANSFER, Direction::SEND, tile.tile_count);
        plan.input.program.tiled_transfers.push_back(tile);
        plan.work.push_back(w);
        plan.remote[peer] = {4096, 4096, 23};
    }
    for (auto& w : plan.work) w.tile = &plan.input.program.tiled_transfers[w.peer];

    Protocol p(plan, 0, pools);
    Driver io{p};
    auto& current = p.tasks[0];
    auto& next = p.tasks[1];
    io.poll();
    CHECK(current.live == 4 && current.next == 4 && !next.live);
    for (auto& task : p.tasks) {
        for (uint16_t i = 0; i < task.op.count; ++i)
            p.on_credit(task.op.peer, Msg::CREDIT_GRANT, 0, grant(task.op, i));
    }
    for (uint32_t i = 0; i < 4; ++i) p.complete_event(current, current.chunks[i]);
    io.poll();
    CHECK(p.tile_writes == 4 && io.posts.size() == 4);
    auto retire = [&](Task& task, uint32_t i) {
        p.on_signal(task.op.peer, completion(p, task, i));
        p.on_credit(task.op.peer, Msg::CREDIT_RETURN, 0, task.chunks[i].credit);
    };
    retire(current, 2);
    io.poll();
    CHECK(current.next == 5 && next.live == 1);
    p.complete_event(next, next.chunks[0]);
    p.complete_event(current, current.chunks[4]);
    io.poll();
    CHECK(io.posts.back() == 0 && next.chunks[0].pending == 0);
    for (auto i : {4, 0, 3, 1}) retire(current, i);
    io.poll();
    CHECK(io.posts.back() == 1);
    retire(next, 0);
    CHECK(!p.remaining && !pools.send.leased_slots());
}

static void invalid_programs() {
    TransferProgram p;
    auto a = stage(1, HopKind::CONVERT_PACK, 3);
    auto b = stage(2, HopKind::FABRIC_RDMA, 3);
    b.depends_on_op = 1;
    b.edge_id = 1;
    b.phase = 1;
    p.staged_hops = {a, b};
    p.admission = {AdmissionPolicy::PHASE_BARRIER, 0};
    EXPECT_ERROR(std::invalid_argument, p.validate());
    p.admission = {AdmissionPolicy::WINDOW, 1};
    EXPECT_ERROR(std::invalid_argument, p.validate());
    p.admission = {AdmissionPolicy::WINDOW, 2};
    p.validate();
    p.staged_hops[0].depends_on_op = 2;
    EXPECT_ERROR(std::invalid_argument, p.validate());
    p.staged_hops[0].depends_on_op.reset();
    p.staged_hops[1].chunk_bytes = 0;
    EXPECT_ERROR(std::invalid_argument, p.validate());
    p.staged_hops.clear();
    p.registered_writes = {direct(2, 0)};
    EXPECT_ERROR(std::invalid_argument, p.validate());
}

static void shared_slots() {
    for (uint32_t peers : {1, 8, 32, 64}) {
        SharedStagingPool pool(0, PoolClass::RECEIVE, 8, 256, 2);
        std::vector<std::pair<uint32_t, uint16_t>> leases;
        for (int round = 0; round < 3; ++round) {
            for (uint32_t peer = 0; peer < peers; ++peer) {
                auto id = pool.try_lease_slot(peer);
                if (id) leases.emplace_back(peer, *id);
                CHECK(pool.leased_slots() <= pool.total_slots());
            }
        }
        CHECK(leases.size() == std::min(2u * peers, 8u));
        auto* first = pool.slot_data(0, 0);
        CHECK(pool.slot_data(leases[1].first, 1) == first + pool.slot_bytes());
        EXPECT_ERROR(std::logic_error, pool.slot_data(1, 0));
        EXPECT_ERROR(std::logic_error, pool.lease_slot(0));
        EXPECT_ERROR(std::logic_error, pool.release_slot(1, 0));
        for (auto lease : leases) pool.release_slot(lease.first, lease.second);
        EXPECT_ERROR(std::logic_error, pool.release_slot(0, 0));
        CHECK(pool.lease_slot(0) == 0);
        CHECK(pool.slot_data(0, 0) == first);
    }
}

static void endpoint_sharing() {
    EndpointConfig config;
    config.max_slots_per_peer = 1;
    auto endpoint = TransferEndpoint::get_or_create_default(config);
    std::weak_ptr<TransferEndpoint> weak = endpoint;
    const PeerKey identity{"peer", 1, 10};
    std::atomic<bool> start{false};
    std::vector<PeerHandle> handles(16);
    std::vector<std::thread> threads;
    for (size_t i = 0; i < handles.size(); ++i) {
        threads.emplace_back([&, i] {
            while (!start.load()) std::this_thread::yield();
            auto shared = TransferEndpoint::get_or_create_default(config);
            CHECK(shared == endpoint);
            handles[i] = shared->connect_peer(identity);
        });
    }
    start.store(true);
    for (auto& thread : threads) thread.join();
    CHECK(endpoint->peer_count() == 1);
    for (auto handle : handles) CHECK(handle == handles[0]);
    auto other = endpoint->connect_peer({"peer", 2, 10});
    CHECK(other != handles[0]);
    CHECK(endpoint->connect_peer({"peer", 1, 11}) != handles[0]);
    CHECK(endpoint->peer(handles[0]) == identity);
    auto distinct = config;
    distinct.device_id = 1;
    EXPECT_ERROR(std::invalid_argument, TransferEndpoint::get_or_create_default(distinct));
    auto isolated = TransferEndpoint::create(distinct);
    endpoint->mr_cache().register_allocation({4096, 32, 0, 0, 1});
    CHECK(!isolated->mr_cache().lookup(4096, 32, 0, 0, 1));
    CHECK(isolated->send_pool().device_id() == 1);
    std::vector<std::shared_ptr<CommGroup>> groups;
    for (int i = 0; i < 64; ++i) groups.push_back(endpoint->create_group({other, handles[0]}));
    EXPECT_ERROR(std::logic_error, endpoint->create_group({other}));
    CHECK(groups[8]->peer_handle(0) == other);
    EXPECT_ERROR(std::invalid_argument, groups[8]->peer_handle(2));

    const auto epoch = groups[8]->route(0).local_epoch;
    groups[8]->close();
    groups[8].reset();
    groups[8] = endpoint->create_group({other});
    CHECK(groups[8]->route(0).local_id == 8 && groups[8]->route(0).local_epoch == epoch + 1);
    EXPECT_ERROR(std::logic_error, groups[8]->prepare(RuntimeProgram{}));
    EXPECT_ERROR(std::invalid_argument, groups[8]->prepare_stages({}));
    EXPECT_ERROR(std::logic_error, groups[8]->execute(0));
    groups.clear();
    endpoint.reset();
    CHECK(weak.expired());
}

static void work_handles() {
    Work complete;
    CHECK(complete.ready());
    complete.wait();
    std::promise<void> promise;
    Work pending(promise.get_future());
    CHECK(!pending.ready());
    promise.set_exception(std::make_exception_ptr(std::runtime_error("failed")));
    CHECK(pending.ready());
    EXPECT_ERROR(std::runtime_error, pending.wait());
}

int main() {
    codec();
    registered_writes();
    relay_pipeline();
    staged_credits();
    converted_fanout();
    tiled_window();
    tile_depth();
    invalid_programs();
    shared_slots();
    endpoint_sharing();
    work_handles();
}
