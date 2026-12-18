#include <hetmesh/hetmesh.hpp>
#include "check.hpp"
#include "execution/copy_worker.hpp"
#include "execution/progress.hpp"
#include "execution/channel.hpp"
#include "memory/registration.hpp"
#include "memory/staging.hpp"
#include "transport/control.hpp"

#include <algorithm>
#include <future>
#include <thread>

using namespace hetmesh;
using namespace std::chrono_literals;

namespace {
using Clock = std::chrono::steady_clock;
using Endpoint = std::shared_ptr<TransferEndpoint>;
using Group = std::shared_ptr<CommGroup>;

template <class F> void parallel(size_t n, F run) {
    std::vector<std::future<void>> jobs;
    for (size_t i = 0; i < n; ++i)
        jobs.push_back(std::async(std::launch::async, run, i));
    for (auto& job : jobs)
        job.get();
}

std::vector<Group> group(std::vector<Endpoint> eps) {
    TcpRendezvous root("127.0.0.1", 0, true);
    std::vector<Group> result(eps.size());
    parallel(eps.size(), [&](uint32_t i) {
        TcpRendezvous client("127.0.0.1", root.bound_port());
        result[i] = eps[i]->create_group(i ? client : root, {"execution", i, uint32_t(eps.size())},
                                         Clock::now() + 3s);
    });
    return result;
}

struct Buffer {
    std::shared_ptr<Bytes> bytes;
    explicit Buffer(uint8_t value, size_t size = 32)
        : bytes(std::make_shared<Bytes>(size, value)) {}
    BufferView view() { return {bytes->data(), bytes->size()}; }
    Work send(Group& g, int peer, uint64_t tag = 0) { return g->isend(peer, view(), bytes, tag); }
    Work recv(Group& g, int peer, uint64_t tag = 0) { return g->irecv(peer, view(), bytes, tag); }
};

void duplex() {
    auto g = group({TransferEndpoint::create({}), TransferEndpoint::create({})});
    Buffer a(7, 200003), b(8), x(0, 200003), y(0);
    auto first = a.send(g[0], 1);
    CHECK(!first.is_completed());
    auto second = b.send(g[1], 0);
    auto rx = x.recv(g[1], 0);
    auto ry = y.recv(g[0], 1);
    parallel(8, [&](size_t i) {
        Work work[] = {first, second, rx, ry};
        work[i % 4].wait(3000);
        CHECK(work[i % 4].is_completed() && !work[i % 4].exception());
    });
    CHECK(*x.bytes == *a.bytes && *y.bytes == *b.bytes);
    parallel(2, [&](size_t i) {
        if (i)
            g[1]->send(0, b.view(), b.bytes, 5, 2000);
        else
            g[0]->recv(1, y.view(), y.bytes, 5, 2000);
    });
    parallel(2, [&](size_t i) { g[i]->close(); });
}

void identical_tags() {
    auto a = TransferEndpoint::create({}), b = TransferEndpoint::create({});
    auto first = group({a, b}), second = group({a, b});
    Buffer one(1), two(2), x(0), y(0);
    auto s = one.send(first[0], 1, 42);
    auto t = two.send(second[0], 1, 42);
    y.recv(second[1], 0, 42).wait(2000);
    CHECK(!s.ready());
    x.recv(first[1], 0, 42).wait(2000);
    s.wait(2000);
    t.wait(2000);
    CHECK(*x.bytes == *one.bytes && *y.bytes == *two.bytes);
    CHECK(a->peer_connection_count() == 1 && b->peer_connection_count() == 1);
}

void unordered_tags() {
    auto g = group({TransferEndpoint::create({}), TransferEndpoint::create({})});
    Buffer a(3), b(4), x(0), y(0);
    auto rx = x.recv(g[1], 0, 1);
    auto second = b.send(g[0], 1, 2);
    auto first = a.send(g[0], 1, 1);
    rx.wait(2000);
    first.wait(2000);
    CHECK(!second.ready());
    auto ry = y.recv(g[1], 0, 2);
    second.wait(2000);
    ry.wait(2000);
    CHECK(*x.bytes == *a.bytes && *y.bytes == *b.bytes);
    auto s1 = a.send(g[0], 1, 5), s2 = b.send(g[0], 1, 5);
    auto r1 = y.recv(g[1], 0, 5), r2 = x.recv(g[1], 0, 5);
    for (auto work : {s1, s2, r1, r2})
        work.wait(2000);
    CHECK(*y.bytes == *a.bytes && *x.bytes == *b.bytes);
}

void scoped_barriers() {
    auto a = TransferEndpoint::create({}), b = TransferEndpoint::create({}),
         c = TransferEndpoint::create({});
    auto pair = group({a, b}), triple = group({b, c, a});
    auto pending = std::async(std::launch::async, [&] { pair[0]->barrier(3000); });
    parallel(3, [&](size_t i) { triple[i]->barrier(2000); });
    CHECK(pending.wait_for(10ms) == std::future_status::timeout);
    pair[1]->barrier(2000);
    pending.get();
    parallel(3, [&](size_t i) { triple[i]->barrier(2000); });
}

void owner_and_copy_worker() {
    Progress progress;
    unsigned visits = 0;
    parallel(6, [&](size_t) {
        for (int i = 0; i < 100; ++i) {
            Progress::Guard turn(progress, Clock::now() + 2s);
            CHECK(turn.acquired);
            ++visits;
        }
    });
    CHECK(visits == 600);
    CopyWorker worker;
    CopyWorker::Ticket ticket;
    auto caller = std::this_thread::get_id();
    std::thread::id executed;
    auto job = [&] { executed = std::this_thread::get_id(); };
    worker.submit(ticket, HM_PATH_D2D, HM_PATH_D2D, 128 << 10, job);
    CHECK(!worker.started() && caller == executed);
    worker.submit(ticket, 0, HM_PATH_D2D, 64 << 10, job);
    CHECK(!worker.started() && caller == executed);
    worker.submit(ticket, 0, HM_PATH_D2D, (64 << 10) + 1, job);
    while (!ticket.ready())
        std::this_thread::yield();
    CHECK(worker.started() && caller != executed);
    CopyWorker::Ticket failed;
    worker.submit(failed, 0, HM_PATH_D2H, 1 << 20, [] { throw std::runtime_error("copy error"); });
    while (failed.busy)
        std::this_thread::yield();
    EXPECT_ERROR(std::runtime_error, failed.ready());
}

void backpressure() {
    ControlListener listener("127.0.0.1", 0);
    ControlChannel tx("127.0.0.1", listener.bound_port());
    auto rx = listener.accept();
    ControlFrame frame{ControlMsgType::HELLO, 3, 0, Bytes(1 << 19, 9)};
    while (frame.seq < 100 && tx.try_send_frame(frame))
        ++frame.seq;
    CHECK(frame.seq > 0 && frame.seq < 100 && !tx.flush());
    rx.send_frame(ControlMsgType::SYNC_BARRIER, 4, 17, {});
    CHECK(tx.recv_group(4, 1000).seq == 17);
    auto reader = std::async(std::launch::async, [&] {
        for (unsigned i = 0; i < frame.seq; ++i) {
            auto f = rx.recv_frame(3000);
            CHECK(f.seq == i && f.payload == frame.payload);
        }
    });
    auto end = Clock::now() + 3s;
    while (!tx.flush())
        CHECK(Clock::now() < end);
    reader.get();
}

void fairness_and_generation() {
    SharedStagingPool pool(0, PoolClass::SEND, 4, 256, 2);
    auto x = pool.lease_slot(5, 0);
    auto y = pool.lease_slot(5, 0);
    CHECK(!pool.try_lease_slot(5, 1));
    EXPECT_ERROR(std::logic_error, pool.release_slot(5, x, 1));
    pool.release_slot(5, x, 0);
    CHECK(!pool.try_lease_slot(5, 0));
    CHECK(pool.lease_slot(5, 1) == x);
    pool.release_slot(5, y, 0);
    CHECK(pool.lease_slot(5, 0) == y);
    MrCache cache;
    AllocationKey key{4096, 128, 0, 0, 1, 7};
    int address = 0;
    auto a = std::shared_ptr<void>(&address, [](void*) {});
    auto b = std::shared_ptr<void>(&address, [](void*) {});
    cache.register_allocation(key, 1, 2, {}, a);
    CHECK(cache.lookup_record(4100, 24, 0, 0, 1, a, 7)->rkey == 2);
    CHECK(!cache.lookup_record(4100, 24, 0, 0, 1, b, 7));
    cache.register_allocation(key, 3, 4, {}, b);
    CHECK(!cache.lookup_record(4100, 24, 0, 0, 1, b, 8));
    auto next = key;
    ++next.owner_generation;
    cache.register_allocation(next, 5, 6, {}, b);
    CHECK(cache.lookup_record(4096, 128, 0, 0, 1, b, 8)->rkey == 6);
    EXPECT_ERROR(std::invalid_argument, cache.evict_allocation(key));
}

void independent_completion_slots() {
    ChannelRoute route{3, 1, 7, 2, 8};
    auto channel = std::make_shared<Channel>(route);
    ChannelMux mux(3, 4);
    mux.attach(channel, 4);
    auto tx = mux.track(route, 0, ImmTag{0, 2, 5, ImmTag::P2P_SLOT, 0}.encode());
    mux.rx(ImmTag{0, 1, 4, ImmTag::P2P_SLOT, 0}.encode(), 0);
    mux.rx(ImmTag{0, 1, 0, 0, 0}.encode(), 0);
    mux.tx(tx, 0);
    std::vector<Signal> signals;
    mux.collect(route, signals);
    CHECK(signals.size() == 1 && signals[0].received);
    CHECK(mux.take_p2p(route, 4, false) && mux.take_p2p(route, 5, true));
    CHECK(!mux.take_p2p(route, 5, true));
}

void failure_isolation() {
    auto a = TransferEndpoint::create({}), b = TransferEndpoint::create({}),
         c = TransferEndpoint::create({});
    auto bad = group({a, b}), healthy = group({a, b}), other = group({a, c});
    Buffer data(5), short_buffer(0, 3), out(0);
    auto send = data.send(bad[0], 1);
    auto recv = short_buffer.recv(bad[1], 0);
    EXPECT_ERROR(std::runtime_error, recv.wait(2000));
    EXPECT_ERROR(std::runtime_error, send.wait(2000));
    CHECK(send.exception() && recv.exception());
    auto ok = data.send(healthy[0], 1);
    out.recv(healthy[1], 0).wait(2000);
    ok.wait(2000);
    CHECK(*out.bytes == *data.bytes);
    auto disconnect = out.recv(other[0], 1);
    other[1].reset();
    c.reset();
    EXPECT_ERROR(std::runtime_error, disconnect.wait(2000));
    CHECK(bool(disconnect.exception()));
    parallel(2, [&](size_t i) { healthy[i]->barrier(2000); });
}
} // namespace

int main() {
    duplex();
    identical_tags();
    unordered_tags();
    scoped_barriers();
    owner_and_copy_worker();
    backpressure();
    fairness_and_generation();
    independent_completion_slots();
    failure_isolation();
}
