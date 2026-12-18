#include "check.hpp"
#include "transport/control.hpp"

#include <algorithm>
#include <cstring>
#include <future>
#include <thread>

using namespace hetmesh;
using Type = ControlMsgType;

static void codecs() {
    RemoteMemoryDesc desc{0x0102030405060708ull, uint64_t(1) << 35, 0xfedcba98u};
    auto wire = encode(desc);
    CHECK(wire.size() == 24 && wire[0] == 8 && wire[7] == 1 && wire[16] == 0x98);
    auto mr = decode_memory(wire);
    CHECK(mr.addr == desc.addr && mr.bytes == desc.bytes && mr.rkey == desc.rkey);
    EXPECT_ERROR(std::invalid_argument, decode_credit(wire));
    IpcMemoryDesc ipc{};
    ipc.handle.bytes[63] = 213;
    ipc.offset = uint64_t(1) << 34;
    ipc.bytes = 5000;
    auto device = decode_ipc(encode(ipc));
    CHECK(device.handle.bytes[63] == 213 && device.offset == ipc.offset && device.bytes == 5000);
    QpLaneInfo lane{300, 400, 500, {}, 1, 5, 123};
    lane.gid[0] = 42;
    lane.gid[15] = 187;
    auto remote = decode_lane(encode(lane));
    CHECK(remote.lid == 300 && remote.qpn == 400 && remote.psn == 500 && remote.is_global == 1);
    CHECK(remote.lane_id == 123 && remote.active_mtu == 5 &&
          !std::memcmp(lane.gid, remote.gid, 16));
}

static void loopback() {
    ControlListener listener("127.0.0.1", 0);
    CHECK(listener.bound_port() != 0 && !listener.try_accept());
    EXPECT_ERROR(std::runtime_error, listener.accept(2));
    ControlChannel client("127.0.0.1", listener.bound_port());
    auto server = listener.accept(1000);
    CHECK(client.peer_address() == "127.0.0.1:" + std::to_string(listener.bound_port()));
    CHECK(!server.try_recv_frame());
    EXPECT_ERROR(std::runtime_error, server.recv_frame(2));
    CreditMsg grant{17, 3, 5, UINT64_MAX, 0x10000, 67};
    client.send_frame(Type::HELLO, 7, 0, {1, 2, 3});
    client.send_frame(Type::CREDIT_GRANT, 8, UINT64_MAX, encode(grant));
    auto frame = server.recv_group(8, 1000);
    CHECK(frame.msg_type == Type::CREDIT_GRANT && frame.channel_id == 8 && frame.seq == UINT64_MAX);
    auto credit = decode_credit(frame.payload);
    CHECK(credit.op_id == 17 && credit.slot_id == 3 && credit.flags == 5);
    CHECK(credit.generation == UINT64_MAX && credit.remote_addr == 0x10000 &&
          credit.remote_rkey == 67);
    server.send_frame(Type::CREDIT_RETURN, 8, frame.seq, frame.payload);
    auto ack = client.recv_frame(1000);
    CHECK(ack.msg_type == Type::CREDIT_RETURN && ack.payload == frame.payload);
    CHECK(!server.try_recv_frame(8));
    auto hello = server.try_recv_frame(7);
    CHECK(hello && hello->payload == Payload{1, 2, 3});
    client.send_frame(Type::SYNC_BARRIER, 0, 0, {});
    CHECK(server.recv_frame(1000).payload.empty());
    EXPECT_ERROR(std::invalid_argument,
                 client.send_frame(Type::HELLO, 0, 0, Payload((1 << 20) + 1)));
    client.close();
    client.close();
    EXPECT_ERROR(std::runtime_error, server.recv_frame(1000));
}

static void independent_group_receivers() {
    ControlListener listener("127.0.0.1", 0);
    ControlChannel tx("127.0.0.1", listener.bound_port());
    auto rx = listener.accept();
    auto slow = std::async(std::launch::async, [&] { return rx.recv_group(3, 2000); });
    tx.send_frame(Type::CREDIT_GRANT, 2, 19, {});
    CHECK(rx.recv_group(2, 500).seq == 19);
    tx.send_frame(Type::SYNC_BARRIER, 3, 91, {});
    CHECK(slow.get().seq == 91);

    tx.send_frame(Type::CREDIT_GRANT, 2, 24, {});
    tx.send_frame(Type::CREDIT_RETURN, 2, 23, {});
    CHECK(!rx.try_recv_credit(2, 22));
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    std::optional<ControlFrame> current;
    while (!current && std::chrono::steady_clock::now() < until)
        current = rx.try_recv_credit(2, 23);
    CHECK(current.has_value());
    CHECK(current->msg_type == Type::CREDIT_RETURN && current->seq == 23);
    CHECK(rx.recv_group(2, 1000).seq == 24);
}

static void concurrent_frames() {
    ControlListener listener("127.0.0.1", 0);
    ControlChannel tx("127.0.0.1", listener.bound_port());
    auto rx = listener.accept();
    auto send = [&](uint16_t group) {
        for (uint64_t i = 0; i < 24; ++i) {
            tx.send_frame(Type::MR_DESC, group, i, Payload(32768 + i, static_cast<uint8_t>(group)));
        }
    };
    std::thread a(send, 2), b(send, 3);
    uint64_t count[4]{};
    for (unsigned i = 0; i < 48; ++i) {
        auto frame = rx.recv_frame(3000);
        CHECK(frame.channel_id == 2 || frame.channel_id == 3);
        CHECK(frame.seq == count[frame.channel_id]++);
        CHECK(frame.payload.size() == 32768 + frame.seq);
        CHECK(std::all_of(frame.payload.begin(), frame.payload.end(),
                          [&](uint8_t x) { return x == frame.channel_id; }));
    }
    a.join();
    b.join();
    CHECK(count[2] == 24 && count[3] == 24);
}

int main() {
    codecs();
    loopback();
    concurrent_frames();
    independent_group_receivers();
}
