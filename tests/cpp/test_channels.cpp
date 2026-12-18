#include "check.hpp"
#include "endpoint/channel_table.hpp"
#include "execution/protocol.hpp"
#include "transport/control.hpp"
#include <hetmesh/comm_group.hpp>

#include <chrono>
#include <thread>

using namespace hetmesh;

namespace {
using Group = std::shared_ptr<CommGroup>;

struct Link {
    ControlListener listener{"127.0.0.1", 0};
    ControlChannel a{"127.0.0.1", listener.bound_port()};
    ControlChannel b = listener.accept();
};

ChannelRoute reverse(ChannelRoute r, PeerHandle peer) {
    return {peer, r.remote_id, r.remote_epoch, r.local_id, r.local_epoch};
}

PreparedTransfer direct(ChannelRoute r, Direction direction) {
    PreparedTransfer plan;
    plan.routes.emplace(r.peer, r);
    PreparedOp op{42, 7, 0, r.peer, 2, PrimitiveKind::REGISTERED_WRITE, {}, 1, 64, 64, 1};
    op.route = r;
    op.binding.direction = direction;
    plan.work.push_back(op);
    return plan;
}

void overlapping_groups_asymmetric_ids() {
    auto ep = TransferEndpoint::create({});
    for (int i = 0; i < 3; ++i) ep->connect_peer({std::to_string(i), 1, 1});
    auto ab = ep->create_group(std::vector<ChannelRoute>{{0, 0, 1, 5, 8}, {1, 2, 4, 6, 3}});
    auto bc = ep->create_group(std::vector<ChannelRoute>{{1, 0, 1, 4, 2}, {2, 0, 1, 5, 8}});
    auto ac = ep->create_group(std::vector<ChannelRoute>{{0, 1, 1, 4, 9}, {2, 3, 2, 6, 7}});
    CHECK(ab->route(0).local_id == bc->route(1).local_id);
    CHECK(ab->route(1).local_id != bc->route(0).local_id);
    CHECK(ac->route(1).local_id != bc->route(1).local_id);
    Link link;
    StagingPools pools(EndpointConfig{});
    for (const auto& g : {ab, bc, ac}) {
        for (int rank : {0, 1}) {
            auto r = g->route(rank);
            auto target = reverse(r, 17);
            auto tx = direct(r, Direction::SEND);
            auto rx = direct(target, Direction::RECEIVE);
            Protocol sender(tx, 9, pools), receiver(rx, 9, pools);
            const auto tag = sender.tag(tx.work.front(), 0, {});
            CHECK(ImmTag::decode(tag).channel_id == target.local_id);
            CHECK(receiver.on_signal(17, {2, tag, true, target.local_epoch}) == &receiver.tasks[0]);
            EXPECT_ERROR(std::invalid_argument,
                         receiver.on_signal(17, {2, tag, true, target.local_epoch - 1}));
            link.a.send_credit(Msg::CREDIT_GRANT, r, 9, {42, 0, 0, 10, 4096, 7});
            CHECK(!link.b.try_recv_frame(r.local_id));
            auto frame = link.b.recv_group(target.local_id, 1000);
            CHECK(frame.epoch == target.local_epoch && frame.credit->op_id == 42);
        }
    }
}

void same_members_different_groups() {
    auto ep = TransferEndpoint::create({});
    auto peer = ep->connect_peer({"same", 1, 1});
    auto a = ep->create_group({peer});
    auto b = ep->create_group({peer});
    CHECK(a->group_uid() != b->group_uid());
    CHECK(a->route(0).local_id != b->route(0).local_id);
    StagingPools pools(EndpointConfig{});
    auto p = direct(a->route(0), Direction::RECEIVE);
    auto q = direct(b->route(0), Direction::RECEIVE);
    Protocol first(p, 1, pools), second(q, 1, pools);
    auto tag = first.tag(p.work.front(), 0, {});
    Signal arrival{2, tag, true, a->route(0).local_epoch};
    EXPECT_ERROR(std::invalid_argument, second.on_signal(peer, arrival));
    CHECK(first.on_signal(peer, arrival) == &first.tasks[0]);
    CHECK(second.tasks[0].chunks[0].phase == Phase::IDLE);
}

void reversed_rank_mapping() {
    auto ep = TransferEndpoint::create({});
    auto a = ep->connect_peer({"first", 1, 1}), b = ep->connect_peer({"second", 1, 1});
    auto extra = ep->create_group({b});
    auto normal = ep->create_group({a, b});
    auto reversed = ep->create_group({b, a});
    CHECK(normal->route(0).peer == reversed->route(1).peer);
    CHECK(normal->route(1).peer == reversed->route(0).peer);
    CHECK(reversed->route(0).local_id == 2 && reversed->route(1).local_id == 1);
    CHECK(ep->channel_route(a, reversed->group_uid()).local_id == 1);
    EXPECT_ERROR(std::invalid_argument, ep->create_group({a, a}));
}

void more_than_64_peers_per_peer_channels() {
    auto ep = TransferEndpoint::create({});
    std::vector<Group> groups;
    for (unsigned i = 0; i < 80; ++i) {
        auto peer = ep->connect_peer({std::to_string(i), 1, 1});
        groups.push_back(ep->create_group({peer}));
        CHECK(groups.back()->route(0).local_id == 0);
    }
    for (unsigned i = 1; i < 64; ++i) groups.push_back(ep->create_group({0}));
    EXPECT_ERROR(std::logic_error, ep->create_group({0}));
    CHECK(ep->create_group({79})->route(0).local_id == 1);
}

void group_slot_recycling_and_quarantine() {
    auto ep = TransferEndpoint::create({});
    auto peer = ep->connect_peer({"peer", 1, 1});
    auto first = ep->create_group({peer});
    auto r = first->route(0);
    first->close();
    EXPECT_ERROR(std::logic_error, first->execute(0));
    EXPECT_ERROR(std::logic_error, ep->create_group(std::vector<ChannelRoute>{r}));
    auto replacement = ep->create_group({peer});
    CHECK(replacement->route(0).local_epoch == r.local_epoch + 1);
    replacement.reset();
    auto after = ep->create_group({peer});
    CHECK(after->route(0).local_id != r.local_id);

    auto timed = ep->create_group({peer});
    auto expired = timed->route(0);
    EXPECT_ERROR(std::runtime_error, timed->close(0));
    EXPECT_ERROR(std::logic_error, timed->prepare(RuntimeProgram{}));
    CHECK(ep->create_group({peer})->route(0).local_id != expired.local_id);

    ChannelTable table;
    auto c = table.claim(peer, 8);
    c->use_lane(2);
    c->begin_close();
    c->drain();
    c->begin_fencing();
    CHECK(!c->retire());
    table.release(*c);
    CHECK(table.quarantined(0) && c->state() == ChannelState::QUARANTINED);
    CHECK(table.claim(peer, 9)->route.local_id == 1);
}

void multi_lane_retirement() {
    ChannelTable table;
    ChannelRoute route{2, 0, 7, 5, 13};
    auto c = table.claim(2, 1, &route);
    ChannelMux mux(2, 8);
    mux.attach(c, 8);
    for (auto lane : {0, 2, 3}) c->use_lane(lane);
    CHECK(c->used_lanes() == 13);
    c->begin_close();
    EXPECT_ERROR(std::logic_error, c->claim());
    c->drain();
    c->begin_fencing();
    EXPECT_ERROR(std::logic_error, c->observe_close({12, 7, 13}));
    EXPECT_ERROR(std::logic_error, c->observe_close({13, 6, 13}));
    EXPECT_ERROR(std::logic_error, c->observe_close({13, 7, 5}));
    const auto tx = ImmTag{ImmTag::RETIRE_FENCE, 5, 0, 0, 0}.encode();
    const auto rx = ImmTag{ImmTag::RETIRE_FENCE, 0, 0, 0, 0}.encode();
    for (uint16_t lane : {3, 0, 2}) {
        mux.tx(mux.track(route, lane, tx), lane);
        if (lane != 2) mux.rx(rx, lane);
    }
    mux.collect_fences(*c);
    CHECK(!c->retire());
    Link link;
    Channel peer(reverse(route, 5));
    for (auto lane : {0, 2, 3}) peer.use_lane(lane);
    link.a.send_frame(Msg::CHANNEL_CLOSE, peer.route.remote_id, peer.route.remote_epoch,
                      encode(peer.close_message()));
    auto frame = link.b.recv_group(route.local_id, 1000);
    CHECK(frame.msg_type == Msg::CHANNEL_CLOSE && frame.seq == route.local_epoch);
    c->observe_close(decode_close(frame.payload));
    CHECK(!c->retire());
    mux.rx(rx, 2);
    mux.collect_fences(*c);
    CHECK(c->retire());
    table.release(*c);
    auto next = table.claim(2, 2);
    CHECK(next->route.local_epoch == 8 && next->route.local_id == 0);
    mux.attach(next, 8);
    std::vector<Signal> signals;
    EXPECT_ERROR(std::logic_error, mux.collect(route, signals));
    EXPECT_ERROR(std::logic_error, mux.track(route, 0, tx));
    mux.collect(next->route, signals);
    CHECK(signals.empty());
}

void interleaved_cq_and_control_demux() {
    ChannelRoute a{3, 1, 11, 9, 20}, b{3, 9, 23, 1, 21};
    ChannelMux mux(3, 2);
    mux.attach(std::make_shared<Channel>(a), 2);
    mux.attach(std::make_shared<Channel>(b), 2);
    const auto a_tag = ImmTag{0, 9, 4, 1, 2}.encode();
    const auto b_tag = ImmTag{0, 1, 4, 1, 2}.encode();
    auto x = mux.track(a, 2, a_tag);
    auto y = mux.track(b, 3, b_tag);
    CHECK(x > UINT32_MAX && y > UINT32_MAX && x != y);
    EXPECT_ERROR(std::logic_error, mux.track(a, 2, a_tag));
    EXPECT_ERROR(std::logic_error, mux.pending.take(x & UINT32_MAX));
    mux.rx(a_tag, 3);
    mux.tx(y, 3);
    auto z = mux.track(a, 2, a_tag);
    CHECK((z & UINT32_MAX) == (y & UINT32_MAX) && z != y);
    EXPECT_ERROR(std::logic_error, mux.tx(y, 3));
    mux.tx(x, 2);
    mux.rx(b_tag, 2);
    mux.tx(z, 2);
    std::vector<Signal> result;
    mux.collect(b, result);
    CHECK(result.size() == 2 && !result[0].received && result[1].received);
    for (auto signal : result) CHECK(signal.tag == a_tag && signal.epoch == 23 && signal.lane == 3);
    mux.collect(a, result);
    CHECK(result.size() == 3 && result.back().received);
    for (auto signal : result) CHECK(signal.tag == b_tag && signal.epoch == 11 && signal.lane == 2);
    CHECK(mux.pending.available() == 2);
    auto bad = mux.track(a, 2, a_tag);
    EXPECT_ERROR(std::logic_error, mux.tx(bad, 3));
    EXPECT_ERROR(std::logic_error, mux.track(a, 2, b_tag));
    Link link;
    link.a.send_credit(Msg::CREDIT_RETURN, a, 4, {7, 1, 0, 8, 0, 0});
    link.a.send_credit(Msg::CREDIT_GRANT, b, 4, {7, 1, 0, 9, 0, 0});
    auto read = [&](ChannelRoute r) {
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(1);
        while (std::chrono::steady_clock::now() < end) {
            if (auto msg = link.b.try_recv_credit(r, 4)) return msg->msg_type;
        }
        throw std::logic_error("missing credit");
    };
    CHECK(read(reverse(b, 1)) == Msg::CREDIT_GRANT);
    CHECK(read(reverse(a, 1)) == Msg::CREDIT_RETURN);
    link.a.send_credit(Msg::CREDIT_RETURN, a, 4, {7, 1, 0, 8, 0, 0});
    auto stale = reverse(a, 1);
    ++stale.local_epoch;
    EXPECT_ERROR(std::runtime_error, read(stale));
}

void operation_slots() {
    Channel c({0, 0, 1, 0, 1});
    c.bind_prepared(0, 0);
    c.bind_prepared(0, 0);
    EXPECT_ERROR(std::logic_error, c.reserve_fixed(0));
    for (uint16_t i = 1; i < 64; ++i) CHECK(c.claim() == i);
    EXPECT_ERROR(std::logic_error, c.claim());
    EXPECT_ERROR(std::logic_error, c.release(0));
    c.release(7);
    EXPECT_ERROR(std::logic_error, c.release(7));
    EXPECT_ERROR(std::logic_error, c.reserve_fixed(1));
    CHECK(c.claim() == 7);
    c.begin_close();
    c.drain();
    EXPECT_ERROR(std::logic_error, c.begin_fencing());
}
} // namespace

int main() {
    overlapping_groups_asymmetric_ids();
    same_members_different_groups();
    reversed_rank_mapping();
    more_than_64_peers_per_peer_channels();
    group_slot_recycling_and_quarantine();
    multi_lane_retirement();
    interleaved_cq_and_control_demux();
    operation_slots();
}
