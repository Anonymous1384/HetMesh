#include "execution/progress.hpp"
#include "execution/channel.hpp"

#include <set>

namespace hetmesh {

static std::atomic<GroupUid> next_uid{1};

static GroupExecution& execution(TransferEndpoint& endpoint) {
    return endpoint.pipeline();
}

std::shared_ptr<CommGroup> create_group(Rendezvous& rv, const GroupSpec& spec, Deadline end,
                                        bool eager) {
    return TransferEndpoint::acquire()->create_group(rv, spec, end, eager);
}

std::shared_ptr<CommGroup> TransferEndpoint::create_group(Rendezvous& rv, const GroupSpec& spec,
                                                          Deadline end, bool eager) {
    // No slot exists until the per-peer exchange. Each pair has its own namespace.
    auto local =
        encode(GroupDescriptor{local_descriptor(), spec.rank, endpoint_control, 0, random_nonce()});
    auto all = rv.all_gather(spec, local, end);
    if (all.size() != spec.size || spec.rank >= spec.size || all[spec.rank] != local)
        throw std::invalid_argument("inconsistent group membership");
    std::set<EndpointId> seen;
    std::vector<EndpointDescriptor> members;
    GroupUid nonce = 0;
    for (uint32_t i = 0; i < spec.size; ++i) {
        auto d = decode_group(all[i]);
        if (d.group_rank != i || !seen.insert(d.endpoint.endpoint_id).second)
            throw std::invalid_argument("duplicate endpoint or invalid group rank");
        if (!i) nonce = d.nonce;
        members.push_back(std::move(d.endpoint));
    }
    auto group = std::shared_ptr<CommGroup>(
        new CommGroup(shared_from_this(), std::move(members), spec.rank, nonce));
    if (eager)
        for (uint32_t i = 0; i < spec.size; ++i)
            if (i != spec.rank) group->ensure_rank(i, end);
    return group;
}

CommGroup::CommGroup(std::shared_ptr<TransferEndpoint> ep, std::vector<EndpointDescriptor> members,
                     uint32_t self, GroupUid nonce)
    : members_(std::move(members)), self_(self), nonce_(nonce), endpoint_(std::move(ep)),
      uid_(next_uid++), channels_(members_.size()) {}

void CommGroup::ensure_rank(uint32_t rank, Deadline end) {
    if (rank >= members_.size()) throw std::invalid_argument("invalid group rank");
    if (channels_[rank]) return;
    if (rank == self_) {
        auto self = endpoint_->connect_peer(
            {"self", members_[rank].incarnation, members_[rank].compat_hash});
        channels_[rank] = endpoint_->claim_channel(self, uid_, nullptr);
        return;
    }
    auto peer = endpoint_->connect(members_[rank], end);
    channels_[rank] = endpoint_->negotiate(peer, uid_, "group/" + std::to_string(nonce_), end);
}

void CommGroup::ensure_peers(const TransferProgram& program, Deadline end) {
    program.validate(endpoint_->config(), true);
    std::set<uint32_t> ranks;
    for (auto& op : program.registered_writes)
        ranks.insert(op.peer_rank);
    for (auto& op : program.staged_hops)
        ranks.insert(op.peer_rank);
    for (auto& op : program.tiled_transfers)
        ranks.insert(op.peer_rank);
    for (auto rank : ranks)
        ensure_rank(rank, end);
}

CommGroup::CommGroup(std::shared_ptr<TransferEndpoint> ep, std::vector<PeerHandle> ranks)
    : endpoint_(std::move(ep)) {
    bind(ranks, {});
}

CommGroup::CommGroup(std::shared_ptr<TransferEndpoint> ep, std::vector<ChannelRoute> routes)
    : endpoint_(std::move(ep)) {
    bind({}, routes);
}

void CommGroup::bind(const std::vector<PeerHandle>& ranks,
                     const std::vector<ChannelRoute>& routes) {
    uid_ = next_uid++;
    size_t count = routes.empty() ? ranks.size() : routes.size();
    if (!endpoint_ || !count) throw std::invalid_argument("missing endpoint or peers");
    channels_.reserve(count);
    std::set<PeerHandle> seen;
    try {
        for (size_t i = 0; i < count; ++i) {
            auto peer = routes.empty() ? ranks[i] : routes[i].peer;
            if (!seen.insert(peer).second) throw std::invalid_argument("duplicate peer binding");
            channels_.push_back(
                endpoint_->claim_channel(peer, uid_, routes.empty() ? nullptr : &routes[i]));
        }
    } catch (...) {
        for (auto& c : channels_)
            c->retire_unused();
        release_channels();
        throw;
    }
}

CommGroup::~CommGroup() {
    if (!released_) release_channels();
}

void CommGroup::release_channels() {
    for (auto& c : channels_)
        if (c) endpoint_->release_channel(*c);
    released_ = true;
}

const ChannelRoute& CommGroup::route(int32_t rank) const {
    if (rank < 0 || size_t(rank) >= channels_.size())
        throw std::invalid_argument("unbound peer rank");
    if (!channels_[rank]) throw std::logic_error("peer channel not opened");
    return channels_[rank]->route;
}

PeerHandle CommGroup::peer_handle(int32_t rank) const {
    return route(rank).peer;
}

Work CommGroup::isend(int32_t rank, BufferView src, std::shared_ptr<void> owner, uint64_t tag) {
    check_active();
    route(rank);
    return endpoint_->progress().submit(endpoint_, channels_[rank], ControlMsgType::RTS, src,
                                        std::move(owner), tag);
}

Work CommGroup::irecv(int32_t rank, BufferView dst, std::shared_ptr<void> owner, uint64_t tag) {
    check_active();
    route(rank);
    return endpoint_->progress().submit(endpoint_, channels_[rank], ControlMsgType::CTS, dst,
                                        std::move(owner), tag);
}

void CommGroup::send(int32_t rank, BufferView src, std::shared_ptr<void> owner, uint64_t tag,
                     int timeout) {
    isend(rank, src, std::move(owner), tag).wait(timeout);
}
void CommGroup::recv(int32_t rank, BufferView dst, std::shared_ptr<void> owner, uint64_t tag,
                     int timeout) {
    irecv(rank, dst, std::move(owner), tag).wait(timeout);
}

void CommGroup::barrier(int timeout) {
    std::lock_guard<std::timed_mutex> lock(mutex_);
    check_active();
    auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout);
    std::vector<Work> pending;
    auto seq = ++barrier_seq_;
    for (uint32_t i = 0; i < channels_.size(); ++i) {
        if (!members_.empty()) {
            if (i == self_) continue;
            ensure_rank(i, end);
        }
        pending.push_back(endpoint_->progress().submit(endpoint_, channels_[i],
                                                       ControlMsgType::BARRIER, {}, {}, seq));
    }
    for (auto& work : pending)
        work.wait(remaining_ms(end));
}

void CommGroup::check_active() const {
    if (closing_) throw std::logic_error("group closing");
}

void CommGroup::close(int timeout_ms) {
    if (timeout_ms < 0) throw std::invalid_argument("negative close timeout");
    auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    if (closing_.exchange(true)) throw std::logic_error("group already closing");
    std::unique_lock<std::timed_mutex> lock(mutex_, std::defer_lock);
    if (!lock.try_lock_until(end)) throw std::runtime_error("channel drain timeout");
    try {
        if (!timeout_ms) throw std::runtime_error("channel drain timeout");
        // execute holds the same mutex through its final CQE and device event.
        std::vector<std::shared_ptr<Channel>> connected;
        for (size_t i = 0; i < channels_.size(); ++i) {
            auto& c = channels_[i];
            if (!c) continue;
            endpoint_->progress().drain(*c, end);
            if (members_.empty() ? !endpoint_->activated() || !endpoint_->pipeline_ : i == self_)
                c->retire_unused();
            else
                connected.push_back(c);
        }
        endpoint_->retire(connected, end);
    } catch (...) {
        for (auto& channel : channels_)
            if (channel) channel->quarantine();
        release_channels();
        throw;
    }
    release_channels();
    prepared_.clear();
    host_ops_.clear();
}

void CommGroup::prepare_host(const RuntimeProgram& input) {
    std::vector<HostOp> ops;
    auto bind = [&](int32_t rank, uint32_t id, size_t bytes) {
        route(rank);
        const auto& b = input.bindings.at(id);
        auto view = b.direction == Direction::SEND ? b.src : b.dst;
        if (view.device || !view.owner || !view.data || view.bytes < bytes ||
            (view.readonly && b.direction == Direction::RECEIVE) || b.transform ||
            !b.scatter.empty() || !b.mirrors.empty())
            throw std::invalid_argument("expected a contiguous, owned host buffer");
        view.bytes = bytes;
        ops.push_back({rank, id, b.direction, std::move(view)});
    };
    if (!input.program.tiled_transfers.empty())
        throw std::invalid_argument("tiled transfers require a device endpoint");
    for (auto& op : input.program.registered_writes)
        bind(op.peer_rank, op.op_id, op.byte_length);
    for (auto& op : input.program.staged_hops) {
        if (op.hop_kind != HopKind::FABRIC_RDMA || op.depends_on_op || op.requires_scale)
            throw std::invalid_argument("host groups support independent payload transfers only");
        bind(op.peer_rank, op.op_id, op.total_bytes);
    }
    host_ops_ = std::move(ops);
}

void CommGroup::prepare(const RuntimeProgram& input, int timeout) {
    std::lock_guard<std::timed_mutex> lock(mutex_);
    check_active();
    if (!members_.empty()) {
        auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout);
        ensure_peers(input.program, end);
        timeout = remaining_ms(end);
        if (!endpoint_->pipeline_ && input.bindings.empty()) {
            host_ops_.clear();
            return;
        }
    }
    if (!endpoint_->pipeline_ && endpoint_->activated()) {
        input.program.validate(endpoint_->config(), true);
        return prepare_host(input);
    }
    auto& engine = execution(*endpoint_);
    for (auto& c : channels_)
        if (c) c->clear_fixed();
    prepared_.clear();
    prepared_ = {engine.prepare(channels_, input, endpoint_->mr_cache(), timeout)};
}

void CommGroup::prepare_stages(const std::vector<RuntimeProgram>& stages, int timeout) {
    std::lock_guard<std::timed_mutex> lock(mutex_);
    check_active();
    if (stages.empty() || endpoint_->config().qp_lanes_per_peer != 1)
        throw std::invalid_argument("staged replay requires one lane and a nonempty schedule");
    if (!members_.empty()) {
        auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout);
        for (auto& stage : stages)
            ensure_peers(stage.program, end);
        timeout = remaining_ms(end);
    }
    std::vector<std::shared_ptr<PreparedTransfer>> plans;
    plans.reserve(stages.size());
    for (auto& c : channels_)
        if (c) c->clear_fixed();
    prepared_.clear();
    for (const auto& stage : stages) {
        if (!stage.program.registered_writes.empty() || !stage.program.tiled_transfers.empty())
            throw std::invalid_argument("expected staged transfers");
        plans.push_back(
            execution(*endpoint_).prepare(channels_, stage, endpoint_->mr_cache(), timeout));
    }
    prepared_ = std::move(plans);
}

void CommGroup::execute_stage(size_t index, uint64_t step, int timeout) {
    std::lock_guard<std::timed_mutex> lock(mutex_);
    check_active();
    execution(*endpoint_).execute(*prepared_.at(index), step, timeout);
}

void CommGroup::execute(uint64_t step, int timeout) {
    std::lock_guard<std::timed_mutex> lock(mutex_);
    check_active();
    if (!host_ops_.empty()) {
        auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout);
        std::vector<Work> pending;
        for (auto& op : host_ops_) {
            auto post = op.direction == Direction::SEND ? &CommGroup::isend : &CommGroup::irecv;
            pending.push_back((this->*post)(op.rank, op.view, op.view.owner, op.tag));
        }
        for (auto& work : pending)
            work.wait(remaining_ms(end));
        return;
    }
    if (prepared_.size() != 1) throw std::logic_error("expected one prepared transfer");
    execution(*endpoint_).execute(*prepared_.front(), step, timeout);
}

} // namespace hetmesh
