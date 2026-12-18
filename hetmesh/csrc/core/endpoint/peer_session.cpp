#include <hetmesh/session.hpp>
#include "execution/progress.hpp"
#include "execution/channel.hpp"
#include "memory/registration.hpp"

namespace hetmesh {

std::shared_ptr<PeerSession> TransferEndpoint::open_session(PeerHandle peer, const std::string& key,
                                                            Deadline end) {
    if (key.empty() || key.size() > 1024) throw std::invalid_argument("invalid session key");
    auto channel = negotiate(peer, random_nonce(), "session/" + key, end);
    return std::shared_ptr<PeerSession>(new PeerSession(shared_from_this(), std::move(channel)));
}

PeerSession::PeerSession(std::shared_ptr<TransferEndpoint> ep, std::shared_ptr<Channel> channel)
    : endpoint_(std::move(ep)), channel_(std::move(channel)) {}

PeerSession::~PeerSession() {
    if (!released_) release();
}

void PeerSession::release() {
    endpoint_->release_channel(
        *channel_, in_flight_ && channel_->state() != ChannelState::RETIRED ? prepared_ : nullptr);
    released_ = true;
    prepared_.reset();
}

const ChannelRoute& PeerSession::route() const {
    return channel_->route;
}

Work PeerSession::isend(BufferView src, std::shared_ptr<void> owner, uint64_t tag) {
    return endpoint_->progress().submit(endpoint_, channel_, ControlMsgType::RTS, src,
                                        std::move(owner), tag);
}

Work PeerSession::irecv(BufferView dst, std::shared_ptr<void> owner, uint64_t tag) {
    return endpoint_->progress().submit(endpoint_, channel_, ControlMsgType::CTS, dst,
                                        std::move(owner), tag);
}

void PeerSession::send(BufferView src, std::shared_ptr<void> owner, uint64_t tag, int timeout) {
    isend(src, std::move(owner), tag).wait(timeout);
}

void PeerSession::recv(BufferView dst, std::shared_ptr<void> owner, uint64_t tag, int timeout) {
    irecv(dst, std::move(owner), tag).wait(timeout);
}

void PeerSession::close(int timeout) {
    if (timeout < 0) throw std::invalid_argument("negative close timeout");
    auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout);
    std::unique_lock<std::timed_mutex> lock(mutex_, std::defer_lock);
    if (!lock.try_lock_until(end)) throw std::runtime_error("session drain timeout");
    if (released_) throw std::logic_error("session already closed");
    try {
        endpoint_->progress().drain(*channel_, end);
        endpoint_->retire({channel_}, end);
    } catch (...) {
        release();
        throw;
    }
    release();
}

ExportedRegion::ExportedRegion(BufferView view, RegionAccess access, uint64_t generation,
                               std::shared_ptr<void> owner, const std::shared_ptr<Channel>& channel)
    : view_(view), access_(access), generation_(generation), owner_(std::move(owner)),
      channel_(channel) {}

bool ExportedRegion::valid() const {
    auto c = channel_.lock();
    return c && c->state() == ChannelState::ACTIVE;
}

BufferView ExportedRegion::writable_slice(uint64_t generation, size_t offset, size_t length) const {
    if (!valid() || generation != generation_ || access_ != RegionAccess::REMOTE_WRITE)
        throw std::logic_error("invalid write lease");
    if (!length || offset > view_.bytes || length > view_.bytes - offset)
        throw std::invalid_argument("write outside exported region");
    return {static_cast<std::byte*>(view_.data) + offset, length};
}

ExportedRegion PeerSession::export_region(BufferView view, RegionAccess access,
                                          std::shared_ptr<void> owner) {
    std::lock_guard<std::timed_mutex> lock(mutex_);
    if (released_) throw std::logic_error("closed session");
    if (!owner || !view.data || !view.bytes)
        throw std::invalid_argument("invalid region lifetime or size");
    static std::atomic<uint64_t> generation{1};
    return {view, access, generation++, std::move(owner), channel_};
}

void PeerSession::prepare_write(const ExportedRegion& region, uint64_t generation, size_t offset,
                                size_t length, int timeout) {
    if (region.channel_.lock() != channel_) throw std::logic_error("foreign region");
    prepare(region.writable_slice(generation, offset, length), Direction::RECEIVE, region.owner_,
            timeout);
}

void PeerSession::prepare_write(BufferView source, std::shared_ptr<void> owner, int timeout) {
    prepare(source, Direction::SEND, std::move(owner), timeout);
}

void PeerSession::prepare(BufferView view, Direction direction, std::shared_ptr<void> owner,
                          int timeout) {
    std::lock_guard<std::timed_mutex> lock(mutex_);
    if (released_) throw std::logic_error("closed session");
    if (!owner || !view.data || !view.bytes) throw std::invalid_argument("missing write buffer");
    RuntimeProgram op;
    op.program.registered_writes.emplace_back().byte_length = view.bytes;
    auto& binding = op.bindings[0];
    binding.direction = direction;
    (direction == Direction::SEND ? binding.src : binding.dst) = view;
    binding.owner_token = std::move(owner);
    GroupExecution& engine = endpoint_->pipeline();
    prepared_ = engine.prepare({channel_}, op, endpoint_->mr_cache(), timeout);
}

void PeerSession::execute(uint64_t step, int timeout) {
    std::lock_guard<std::timed_mutex> lock(mutex_);
    if (!prepared_) throw std::logic_error("no prepared write");
    GroupExecution& engine = endpoint_->pipeline();
    in_flight_ = true;
    engine.execute(*prepared_, step, timeout);
    in_flight_ = false;
}
} // namespace hetmesh
