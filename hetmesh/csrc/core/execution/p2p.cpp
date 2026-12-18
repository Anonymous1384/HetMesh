#include "progress.hpp"
#include "device/backend.hpp"
#include "endpoint/peer_manager.hpp"
#include "channel.hpp"
#include "transport/control.hpp"
#include <algorithm>

namespace hetmesh {
using Type = ControlMsgType;
using Clock = std::chrono::steady_clock;

struct Progress::Operation {
    std::shared_ptr<Channel> channel;
    ControlChannel socket;
    Type direction;
    uint64_t tag;
    BufferView view;
    std::shared_ptr<void> owner;
    std::promise<void> result;
    std::shared_future<void> done = result.get_future();
    std::shared_future<void> predecessor;
    std::unique_ptr<DeviceTransfer> device;
    RemoteMemoryDesc remote{};
    size_t offset = 0;
    bool announced = false, matched = false, aborting = false;

    Operation(TransferEndpoint& ep, std::shared_ptr<Channel> c, Type dir, BufferView v,
              std::shared_ptr<void> lifetime, uint64_t id)
        : channel(std::move(c)), socket(ep.control(channel->route.peer)), direction(dir), tag(id),
          view(v), owner(std::move(lifetime)) {
        if (ep.pipeline_ && dir != Type::BARRIER)
            device = ep.pipeline_->transfer(channel, v, owner, dir == Type::RTS, ep.mr_cache());
    }

    bool send(Type type, Payload payload = {}) {
        auto& r = channel->route;
        return socket.try_send_frame(
            {type, r.remote_id, tag, std::move(payload), {}, r.remote_epoch});
    }

    std::optional<ControlFrame> receive(Type type) {
        auto frame = socket.try_recv_message(channel->route, type, tag);
        if (frame && frame->msg_type == Type::ABORT)
            throw std::runtime_error("peer aborted channel");
        return frame;
    }

    // Backpressure on an error notification must not tear down other channels.
    bool abort() {
        if (socket.failed()) return true;
        try {
            if (!aborting) aborting = send(Type::ABORT);
            return aborting && socket.flush();
        } catch (const std::runtime_error&) {
            socket.interrupt();
            return true;
        }
    }

    bool advance() {
        if (channel->state() != ChannelState::ACTIVE) throw std::runtime_error("inactive channel");
        if (predecessor.valid() &&
            predecessor.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
            return false;
        bool drained = socket.flush();
        if (direction == Type::BARRIER) {
            if (!announced) announced = send(Type::BARRIER);
            if (!matched) matched = bool(receive(Type::BARRIER));
            return announced && matched && socket.flush();
        }
        bool tx = direction == Type::RTS;
        if (tx && !announced) {
            announced = send(
                Type::RTS, encode(device ? device->offer(0) : RemoteMemoryDesc{0, view.bytes, 0}));
            if (!announced) return false;
        }
        if (!matched) {
            auto f = receive(tx ? Type::CTS : Type::RTS);
            if (!f) return false;
            remote = decode_memory(f->payload);
            if ((!tx || !device) && remote.bytes != view.bytes)
                throw std::runtime_error("P2P length mismatch");
            matched = true;
        }
        if (!tx && !announced) {
            auto desc =
                device ? device->offer(remote.reserved) : RemoteMemoryDesc{0, view.bytes, 0};
            if (!desc.bytes) return false;
            announced = send(Type::CTS, encode(desc));
            if (!announced) return false;
        }
        if (device) {
            receive(Type::ABORT);
            auto status = device->poll(remote);
            if (status == DeviceTransfer::Status::NEXT) {
                if (tx)
                    matched = false;
                else
                    announced = false;
            }
            return status == DeviceTransfer::Status::COMPLETE;
        }

        // TCP payloads are exclusive to host endpoints. Limit each turn so a
        // full socket or a large message cannot prevent another tag advancing.
        auto* data = static_cast<uint8_t*>(view.data);
        if (tx) {
            if (!drained) return false;
            auto n = std::min<size_t>(64 << 10, view.bytes - offset);
            if (n && send(Type::DATA, {data + offset, data + offset + n})) offset += n;
            return offset == view.bytes && socket.flush();
        }
        auto f = receive(Type::DATA);
        if (!f) return false;
        if (f->payload.empty() || f->payload.size() > view.bytes - offset)
            throw std::runtime_error("invalid P2P payload");
        std::copy(f->payload.begin(), f->payload.end(), data + offset);
        offset += f->payload.size();
        return offset == view.bytes;
    }
};

Progress::Progress() = default;
Progress::~Progress() = default;

bool Progress::acquire(Deadline end) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (owned_) {
        auto before = epoch_;
        ++waiters_;
        auto available = [&] { return !owned_ && epoch_ != before; };
        if (end == Deadline::max())
            changed_.wait(lock, available);
        else
            changed_.wait_until(lock, end, available);
        --waiters_;
        if (!available()) return false;
    }
    owned_ = true;
    return true;
}

void Progress::release() {
    std::lock_guard<std::mutex> lock(mutex_);
    owned_ = false;
    ++epoch_;
    if (waiters_) changed_.notify_all();
}

void Progress::drive(Deadline end) {
    Guard turn(*this, end);
    if (turn.acquired) poll();
}

Work Progress::submit(const std::shared_ptr<TransferEndpoint>& ep,
                      const std::shared_ptr<Channel>& c, Type dir, BufferView view,
                      std::shared_ptr<void> owner, uint64_t tag) {
    if (dir != Type::BARRIER && (!view.data || !view.bytes || !owner))
        throw std::invalid_argument("missing P2P buffer or owner");
    if (view.device && !ep->pipeline_)
        throw std::invalid_argument("device buffer requires a hardware endpoint");
    if (dir == Type::CTS && view.readonly) throw std::invalid_argument("read-only receive buffer");
    Guard turn(*this, Deadline::max());
    check();
    if (c->state() != ChannelState::ACTIVE) throw std::logic_error("inactive channel");
    std::shared_future<void> prior;
    for (auto& op : pending_)
        if (op.channel == c && op.direction == dir && op.tag == tag) prior = op.done;
    try {
        pending_.emplace_back(*ep, c, dir, view, std::move(owner), tag);
    } catch (const DeviceFailure&) {
        fail();
        throw;
    }
    auto& op = pending_.back();
    op.predecessor = std::move(prior);
    Work work(op.done, [ep](Deadline end) { ep->progress().drive(end); });
    bool wake = !pending();
    poll();
    if (wake && pending()) ep->activate().wake();
    return work;
}

void Progress::poll() {
    for (auto it = pending_.begin(); it != pending_.end();) {
        if (it->done.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            if (it->abort())
                it = pending_.erase(it);
            else
                ++it;
            continue;
        }
        try {
            check();
            if (!it->advance()) {
                ++it;
                continue;
            }
            it->result.set_value();
        } catch (...) {
            it->result.set_exception(std::current_exception());
            if (it->channel->state() == ChannelState::ACTIVE) {
                it->channel->quarantine();
                if (!it->abort()) {
                    ++it;
                    continue;
                }
            }
        }
        it = pending_.erase(it);
    }
    active_ = !pending_.empty();
}

void Progress::drain(const Channel& channel, Deadline end) {
    while (pending()) {
        Guard turn(*this, end);
        if (!turn.acquired || Clock::now() >= end) throw std::runtime_error("P2P drain timeout");
        poll();
        if (std::none_of(pending_.begin(), pending_.end(),
                         [&](auto& op) { return op.channel.get() == &channel; }))
            return;
    }
}

void Progress::cancel(const Channel& c) {
    Guard turn(*this, Deadline::max());
    for (auto it = pending_.begin(); it != pending_.end();) {
        if (it->channel.get() != &c) {
            ++it;
            continue;
        }
        if (it->done.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            if (c.state() == ChannelState::ACTIVE) it->abort();
            it->result.set_exception(std::make_exception_ptr(std::runtime_error("channel closed")));
        }
        it = pending_.erase(it);
    }
    active_ = !pending_.empty();
}
} // namespace hetmesh
