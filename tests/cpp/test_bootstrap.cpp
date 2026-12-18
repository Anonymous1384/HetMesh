#include <hetmesh/hetmesh.hpp>
#include "check.hpp"
#include "transport/control.hpp"

#include <condition_variable>
#include <future>
#include <thread>
#include <sys/wait.h>
#include <unistd.h>

using namespace hetmesh;
using namespace std::chrono_literals;

namespace {
using Endpoint = std::shared_ptr<TransferEndpoint>;

Deadline end() {
    return std::chrono::steady_clock::now() + 3s;
}

template <class F> void parallel(unsigned count, F run) {
    std::vector<std::future<void>> tasks;
    for (unsigned i = 0; i < count; ++i)
        tasks.push_back(std::async(std::launch::async, run, i));
    for (auto& task : tasks)
        task.get();
}

void check_pair(ChannelRoute a, ChannelRoute b) {
    CHECK(a.local_id == b.remote_id && a.remote_id == b.local_id);
    CHECK(a.local_epoch == b.remote_epoch && a.remote_epoch == b.local_epoch);
}

class Store final : public BootstrapStore {
    std::map<std::string, Bytes> data;
    std::mutex mutex;
    std::condition_variable changed;

public:
    void set(const std::string& key, const Bytes& value) override {
        std::lock_guard<std::mutex> lock(mutex);
        CHECK(data.emplace(key, value).second);
        changed.notify_all();
    }
    void wait(const std::vector<std::string>& keys, Deadline deadline) override {
        std::unique_lock<std::mutex> lock(mutex);
        CHECK(changed.wait_until(lock, deadline, [&] {
            for (const auto& k : keys)
                if (!data.count(k)) return false;
            return true;
        }));
    }
    Bytes get(const std::string& key, Deadline) override {
        std::lock_guard<std::mutex> lock(mutex);
        return data.at(key);
    }
};

void unilateral_simultaneous_and_concurrent_connect() {
    for (int order : {0, 1}) {
        auto a = TransferEndpoint::create({}), b = TransferEndpoint::create({});
        if ((a->local_descriptor().endpoint_id < b->local_descriptor().endpoint_id) != bool(order))
            std::swap(a, b);
        auto d = b->local_descriptor();
        auto wrong = d;
        ++wrong.incarnation;
        EXPECT_ERROR(std::runtime_error, a->connect(wrong, end()));
        auto peer = a->connect(d, end());
        CHECK(b->peer_connection_count() == 1);
        CHECK(a->connect(d, end()) == peer);
        EXPECT_ERROR(std::invalid_argument, a->connect(wrong, end()));
        CHECK(a->peer_connection_count() == 1);
        auto local = a->local_descriptor();
        CHECK(encode(decode_endpoint(encode(local))) == encode(local));
        auto bytes = encode(local);
        bytes.pop_back();
        EXPECT_ERROR(std::invalid_argument, decode_endpoint(bytes));
    }
    Endpoint ep[] = {TransferEndpoint::create({}), TransferEndpoint::create({})};
    std::promise<void> start;
    auto ready = start.get_future().share();
    parallel(12, [&](unsigned i) {
        auto& d = ep[1 - i % 2]->local_descriptor();
        if (i == 11) start.set_value();
        ready.wait();
        CHECK(ep[i % 2]->connect(d, end()) == 0);
    });
    for (auto& e : ep)
        CHECK(e->peer_connection_count() == 1 && e->peer_count() == 1);
}

void session_open_duplicate_reopen_timeout() {
    Endpoint ep[] = {TransferEndpoint::create({}), TransferEndpoint::create({})};
    PeerHandle peers[] = {ep[0]->connect(ep[1]->local_descriptor(), end()),
                          ep[1]->connect(ep[0]->local_descriptor(), end())};
    std::shared_ptr<PeerSession> session[2];
    auto open = [&](unsigned i) { session[i] = ep[i]->open_session(peers[i], "weights", end()); };
    auto close = [&](unsigned i) { session[i]->close(); };
    parallel(2, open);
    check_pair(session[0]->route(), session[1]->route());
    auto epoch = session[0]->route().local_epoch;
    EXPECT_ERROR(std::logic_error, ep[0]->open_session(peers[0], "weights", end()));
    auto data = std::make_shared<Bytes>(32);
    auto lease = session[0]->export_region({data->data(), 32}, RegionAccess::REMOTE_WRITE, data);
    auto read = session[0]->export_region({data->data(), 32}, RegionAccess::READ_ONLY, data);
    auto gen = lease.generation();
    CHECK(lease.writable_slice(gen, 8, 24).data == data->data() + 8);
    EXPECT_ERROR(std::invalid_argument, lease.writable_slice(gen, 8, 25));
    EXPECT_ERROR(std::logic_error, lease.writable_slice(gen + 1, 0, 1));
    EXPECT_ERROR(std::logic_error, read.writable_slice(read.generation(), 0, 1));
    EXPECT_ERROR(std::logic_error, session[1]->prepare_write(lease, gen, 0, 1));
    parallel(2, close);
    CHECK(!lease.valid());
    EXPECT_ERROR(std::logic_error, lease.writable_slice(gen, 0, 1));
    auto timeout = [&](unsigned i) {
        EXPECT_ERROR(
            std::runtime_error,
            ep[i]->open_session(peers[i], "weights", std::chrono::steady_clock::now() + 15ms));
    };
    timeout(0);
    timeout(1);
    parallel(2, open);
    check_pair(session[0]->route(), session[1]->route());
    CHECK(session[0]->route().local_epoch > epoch);
    auto fresh = session[0]->export_region({data->data(), 32}, RegionAccess::REMOTE_WRITE, data);
    EXPECT_ERROR(std::logic_error, fresh.writable_slice(gen, 0, 1));
    parallel(2, close);

    std::shared_ptr<PeerSession> others[4];
    parallel(4, [&](unsigned i) {
        others[i] = ep[i % 2]->open_session(peers[i % 2], std::to_string(i / 2), end());
    });
    for (int i : {0, 2})
        check_pair(others[i]->route(), others[i + 1]->route());
    parallel(4, [&](unsigned i) { others[i]->close(); });
}

void two_processes_sharing_one_gpu() {
    TcpRendezvous root("127.0.0.1", 0, true);
    auto pid = fork();
    CHECK(pid >= 0);
    {
        auto ep = TransferEndpoint::acquire();
        auto local = ep->local_descriptor();
        TcpRendezvous client("127.0.0.1", root.bound_port());
        auto all =
            (pid ? root : client).all_gather({"pair", pid ? 0u : 1u, 2}, encode(local), end());
        auto remote = decode_endpoint(all[pid ? 1 : 0]);
        CHECK(local.device_id == 0 && remote.device_id == 0);
        CHECK(local.endpoint_id != remote.endpoint_id && local.control_port != remote.control_port);
        auto peer = ep->connect(remote, end());
        ep->open_session(peer, "cross-process", end())->close();
    }
    if (!pid) _exit(0);
    int status;
    CHECK(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

void lazy_endpoint_zero_alloc() {
    EndpointConfig config;
    configure_endpoint({}, config);
    auto ep = TransferEndpoint::acquire();
    CHECK(TransferEndpoint::acquire(config) == ep);
    CHECK(!ep->activated() && !ep->has_staging() && !ep->peer_connection_count());
    config.mtu = 2048;
    EXPECT_ERROR(std::invalid_argument, TransferEndpoint::acquire(config));
    config.device_id = 1;
    EXPECT_ERROR(std::invalid_argument, configure_endpoint({}, config));
    ep->local_descriptor();
    CHECK(ep->activated() && !ep->has_staging());
    ControlChannel stalled("127.0.0.1", ep->local_descriptor().control_port);
    auto start = std::chrono::steady_clock::now();
    ep.reset();
    CHECK(std::chrono::steady_clock::now() - start < 1s);
}

void overlapping_groups_peer_reuse() {
    Endpoint ep[] = {TransferEndpoint::create({}), TransferEndpoint::create({}),
                     TransferEndpoint::create({})};
    TcpRendezvous root("127.0.0.1", 0, true);
    TcpRendezvous client("127.0.0.1", root.bound_port());
    std::shared_ptr<CommGroup> first[2], second[3];
    // Occupy one local slot to force genuinely asymmetric routes.
    auto peer = ep[0]->connect(ep[1]->local_descriptor(), end());
    auto held = ep[0]->create_group(std::vector<ChannelRoute>{{peer, 0, 1, 63, 1}});
    parallel(2, [&](unsigned i) {
        first[i] = ep[i]->create_group(i ? client : root, {"first", i, 2}, end());
    });
    auto a = first[0]->route(1);
    CHECK(a.local_id != a.remote_id);
    check_pair(a, first[1]->route(0));
    Store store;
    StoreRendezvous rv(store);
    parallel(3, [&](unsigned i) { second[i] = ep[i]->create_group(rv, {"second", i, 3}, end()); });
    CHECK(second[0]->peer_handle(1) == peer);
    CHECK(second[0]->route(1).local_id != a.local_id);
    for (unsigned i = 0; i < 3; ++i) {
        CHECK(ep[i]->peer_connection_count() == 2);
        for (unsigned j = i + 1; j < 3; ++j)
            check_pair(second[i]->route(j), second[j]->route(i));
    }
    parallel(3, [&](unsigned i) { second[i]->close(); });
    parallel(2, [&](unsigned i) { first[i]->close(); });
    held->close();
}

void sparse_callback_and_external_coordinator() {
    Endpoint ep[] = {TransferEndpoint::create({}), TransferEndpoint::create({}),
                     TransferEndpoint::create({})};
    TcpRendezvous root("127.0.0.1", 0, true);
    std::shared_ptr<CommGroup> groups[3];
    parallel(4, [&](unsigned i) {
        if (i == 3) return root.serve("sparse", 3, end());
        TcpRendezvous client("127.0.0.1", root.bound_port());
        unsigned calls = 0;
        CallbackRendezvous rv([&](auto& round, auto& bytes, Deadline deadline) {
            ++calls;
            return client.all_gather(round, bytes, deadline);
        });
        groups[i] = ep[i]->create_group(rv, {"sparse", i, 3}, end(), false);
        CHECK(calls == 1 && ep[i]->peer_connection_count() == 0);
    });
    parallel(2, [&](unsigned i) {
        RuntimeProgram p;
        auto& op = p.program.registered_writes.emplace_back();
        op.peer_rank = 1 - i;
        op.byte_length = 128;
        groups[i]->prepare(p);
        CHECK(ep[i]->peer_connection_count() == 1 && !ep[i]->has_staging());
        EXPECT_ERROR(std::logic_error, groups[i]->route(2));
    });
    check_pair(groups[0]->route(1), groups[1]->route(0));
    CHECK(ep[2]->peer_connection_count() == 0);
    parallel(3, [&](unsigned i) { groups[i]->close(); });
}
} // namespace

int main() {
    two_processes_sharing_one_gpu();
    lazy_endpoint_zero_alloc();
    unilateral_simultaneous_and_concurrent_connect();
    session_open_duplicate_reopen_timeout();
    overlapping_groups_peer_reuse();
    sparse_callback_and_external_coordinator();
}
