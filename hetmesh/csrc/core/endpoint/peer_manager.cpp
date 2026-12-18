#include "peer_manager.hpp"
#include "execution/progress.hpp"

namespace hetmesh {
using Type = ControlMsgType;

PeerManager::PeerManager(TransferEndpoint& owner, EndpointDescriptor local)
    : owner_(owner), local_(std::move(local)), listener_(local_.control_host, 0) {
    local_.control_port = listener_.bound_port();
    worker_ = std::thread(&PeerManager::serve, this);
}

PeerManager::~PeerManager() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
        if (incoming_) incoming_->interrupt();
    }
    listener_.wake();
    worker_.join();
}

void PeerManager::serve() {
    // Posted work can complete even if the application has not entered wait yet.
    auto& progress = owner_.progress();
    for (;;) {
        auto socket = listener_.wait_accept(progress.pending() ? 1 : -1);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stopping_) return;
            if (socket) incoming_ = socket->share();
        }
        if (!socket) {
            progress.drive(std::chrono::steady_clock::now());
            continue;
        }
        try {
            accept(*socket, std::chrono::steady_clock::now() + std::chrono::seconds(10));
        } catch (const std::exception&) {
            // Reject this handshake only. Registered waiters receive the original error.
            socket->interrupt();
        }
        std::lock_guard<std::mutex> lock(mutex_);
        incoming_.reset();
        if (stopping_) return;
    }
}

void PeerManager::validate(const EndpointDescriptor& d) const {
    if (d.endpoint_id == local_.endpoint_id || d.compat_hash != local_.compat_hash)
        throw std::invalid_argument("self or incompatible endpoint");
    auto it = links_.find(d.endpoint_id);
    if (it != links_.end() && it->second->remote.incarnation != d.incarnation)
        throw std::invalid_argument("stale endpoint incarnation");
}

void PeerManager::fail(const Link& link, Status expected) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (link->status != expected) return;
    link->error = std::current_exception();
    link->status = Status::FAILED;
    links_.erase(link->remote.endpoint_id);
    changed_.notify_all();
}

void PeerManager::install(const Link& link, ControlChannel& socket, Deadline end, uint64_t nonce,
                          bool incoming) {
    const auto& d = link->remote;
    std::string id(reinterpret_cast<const char*>(d.endpoint_id.data()), d.endpoint_id.size());
    auto handle = owner_.connect_peer({id, d.incarnation, d.compat_hash});
    if (owner_.pipeline_) owner_.pipeline_->connect(handle, socket.share(), remaining_ms(end));
    if (!incoming) {
        auto ack = socket.recv_group(endpoint_control, remaining_ms(end));
        if (ack.msg_type != Type::SYNC_BARRIER || ack.seq != nonce)
            throw std::runtime_error("invalid connection confirmation");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (incoming)
        socket.send_frame({Type::SYNC_BARRIER, endpoint_control, nonce, {}}, remaining_ms(end));
    link->handle = handle;
    link->control = socket.share();
    connected_.emplace(handle, link);
    link->status = Status::READY;
    changed_.notify_all();
}

void PeerManager::accept(ControlChannel& socket, Deadline end) {
    auto hello = socket.recv_frame(remaining_ms(end));
    if (hello.msg_type != Type::HELLO || hello.channel_id != endpoint_control ||
        hello.seq != local_.incarnation)
        throw std::runtime_error("invalid endpoint hello");
    auto remote = decode_endpoint(hello.payload);
    auto reply = [&](Type type) {
        socket.send_frame({type, endpoint_control, hello.seq, encode(local_)}, remaining_ms(end));
    };
    Link link;
    {
        std::unique_lock<std::mutex> lock(mutex_);
        validate(remote);
        auto& entry = links_[remote.endpoint_id];
        if (entry &&
            (entry->status != Status::DIALING || local_.endpoint_id < remote.endpoint_id)) {
            lock.unlock();
            reply(Type::PEER_DUPLICATE);
            return;
        }
        if (!entry) entry = std::make_shared<Entry>(remote, Status::ACCEPTING);
        entry->status = Status::ACCEPTING;
        link = entry;
    }
    try {
        reply(Type::SYNC_BARRIER);
        install(link, socket, end, hello.seq, true);
    } catch (...) {
        fail(link, Status::ACCEPTING);
        throw;
    }
}

PeerHandle PeerManager::connect(const EndpointDescriptor& remote, Deadline end) {
    std::unique_lock<std::mutex> lock(mutex_);
    validate(remote);
    auto& entry = links_[remote.endpoint_id];
    bool dial = !entry;
    if (dial) entry = std::make_shared<Entry>(remote, Status::DIALING);
    Link link = entry;
    if (dial) {
        lock.unlock();
        try {
            ControlChannel socket(remote.control_host, remote.control_port, remaining_ms(end));
            auto nonce = remote.incarnation;
            socket.send_frame({Type::HELLO, endpoint_control, nonce, encode(local_)},
                              remaining_ms(end));
            auto reply = socket.recv_group(endpoint_control, remaining_ms(end));
            auto d = decode_endpoint(reply.payload);
            if (reply.seq != nonce || d.endpoint_id != remote.endpoint_id ||
                d.incarnation != nonce || d.compat_hash != remote.compat_hash)
                throw std::runtime_error("endpoint identity mismatch");
            if (reply.msg_type == Type::SYNC_BARRIER)
                install(link, socket, end, nonce, false);
            else if (reply.msg_type != Type::PEER_DUPLICATE ||
                     local_.endpoint_id < remote.endpoint_id)
                throw std::runtime_error("connection rejected");
        } catch (...) {
            fail(link, Status::DIALING);
        }
        lock.lock();
    }
    if (!changed_.wait_until(lock, end,
                             [&] { return link->status == Status::READY || link->error; }))
        throw std::runtime_error("peer connection timeout");
    if (link->error) std::rethrow_exception(link->error);
    if (link->control->failed()) throw std::runtime_error("peer connection failed");
    return link->handle;
}

size_t PeerManager::count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t ready = 0;
    for (auto& item : connected_)
        ready += !item.second->control->failed();
    return ready;
}

ControlChannel PeerManager::control(PeerHandle peer) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return connected_.at(peer)->control->share();
}

SessionOffer PeerManager::exchange(PeerHandle peer, SessionOffer local, Deadline end) {
    auto socket = control(peer);
    auto send = [&](Type type) {
        int ms = remaining_ms(end);
        socket.send_frame({type, endpoint_control, uint64_t(ms), encode(local)}, ms);
    };
    send(Type::SESSION_OPEN);
    std::optional<SessionOffer> offer;
    for (;;) {
        auto frame = socket.recv_offer(local.key, end);
        if (!frame) {
            socket.send_frame({Type::SESSION_REJECT, endpoint_control, 0, encode(local)}, 0);
            throw std::runtime_error("session open timeout");
        }
        auto remote = decode_offer(frame->payload);
        if (frame->msg_type == Type::SESSION_OPEN) {
            local.reply_to = remote.nonce;
            offer = std::move(remote);
            send(Type::SESSION_ACCEPT);
        } else if (remote.reply_to == local.nonce) {
            if (frame->msg_type != Type::SESSION_ACCEPT)
                throw std::runtime_error("session rejected");
            if (offer && remote.nonce == offer->nonce) {
                if (remote.slot != offer->slot || remote.epoch != offer->epoch)
                    throw std::runtime_error("session route changed during open");
                return remote;
            }
        }
    }
}
} // namespace hetmesh
