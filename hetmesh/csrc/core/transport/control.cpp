#include "control.hpp"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/eventfd.h>

#include <unistd.h>

#include <algorithm>
#include <shared_mutex>
#include <chrono>
#include <cstring>
#include <vector>
#include <mutex>
#include <stdexcept>
#include <system_error>

namespace hetmesh {
namespace {

constexpr uint32_t magic = 0x31434d48;
constexpr size_t header_bytes = 20;
constexpr size_t max_payload = 1 << 20;
using Clock = std::chrono::steady_clock;

template <class T> void put(Payload& data, T value) {
    for (size_t i = 0; i < sizeof(T); ++i) {
        data.push_back(static_cast<uint8_t>(value));
        value >>= 8;
    }
}

template <class T> T read_le(const Payload& data, size_t pos) {
    T value = 0;
    for (size_t i = 0; i < sizeof(T); ++i)
        value |= static_cast<T>(data[pos + i]) << (8 * i);
    return value;
}

void validate_type(ControlMsgType type) {
    if (type < ControlMsgType::HELLO || type > ControlMsgType::ABORT) {
        throw std::invalid_argument("unknown control message");
    }
}

void require_size(const Payload& data, size_t bytes) {
    if (data.size() != bytes) throw std::invalid_argument("incorrect message size");
}

void check(int result, const char* op) {
    if (result < 0) throw std::system_error(errno, std::generic_category(), op);
}

struct Socket {
    int fd;
    ~Socket() {
        if (fd >= 0) ::close(fd);
    }
    int release() {
        int result = fd;
        fd = -1;
        return result;
    }
};

Clock::time_point deadline(int ms) {
    if (ms < 0) throw std::invalid_argument("negative timeout");
    return Clock::now() + std::chrono::milliseconds(ms);
}

bool wait_for(int fd, short events, Clock::time_point end) {
    pollfd item{fd, events, 0};
    while (Clock::now() < end) {
        auto ms = std::chrono::ceil<std::chrono::milliseconds>(end - Clock::now()).count();
        int rc = ::poll(&item, 1, static_cast<int>(std::max<int64_t>(0, ms)));
        if (rc < 0 && errno == EINTR) continue;
        check(rc, "poll");
        return rc != 0;
    }
    return false;
}

int open_socket(const std::string& host, uint16_t port, bool listener, int timeout_ms) {
    addrinfo hints{}, *raw = nullptr;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = listener ? AI_PASSIVE : 0;
    int rc = getaddrinfo(host.empty() ? nullptr : host.c_str(), std::to_string(port).c_str(),
                         &hints, &raw);
    if (rc) throw std::runtime_error(gai_strerror(rc));
    std::unique_ptr<addrinfo, decltype(&freeaddrinfo)> info(raw, freeaddrinfo);
    Socket socket{::socket(raw->ai_family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0)};
    check(socket.fd, "socket");
    if (listener) {
        const int yes = 1;
        check(setsockopt(socket.fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes)), "SO_REUSEADDR");
        check(bind(socket.fd, raw->ai_addr, raw->ai_addrlen), "bind");
    } else {
        const auto end = deadline(timeout_ms);
        rc = connect(socket.fd, raw->ai_addr, raw->ai_addrlen);
        if (rc < 0 && errno != EINPROGRESS) check(rc, "connect");
        if (rc < 0) {
            if (!wait_for(socket.fd, POLLOUT, end)) throw std::runtime_error("connect timeout");
            int error = 0;
            socklen_t size = sizeof(error);
            check(getsockopt(socket.fd, SOL_SOCKET, SO_ERROR, &error, &size), "SO_ERROR");
            if (error) throw std::system_error(error, std::generic_category(), "connect");
        }
    }
    return socket.release();
}

} // namespace

Payload encode(const ChannelClose& close) {
    Payload out;
    put(out, close.local_epoch);
    put(out, close.remote_epoch);
    put(out, close.lane_mask);
    return out;
}

ChannelClose decode_close(const Payload& p) {
    require_size(p, 24);
    return {read_le<uint64_t>(p, 0), read_le<uint64_t>(p, 8), read_le<uint64_t>(p, 16)};
}

Payload encode(const RemoteMemoryDesc& m) {
    Payload out;
    put(out, m.addr);
    put(out, m.bytes);
    put(out, m.rkey);
    put(out, m.reserved);
    return out;
}

Payload encode(const IpcMemoryDesc& m) {
    Payload out(m.handle.bytes, m.handle.bytes + HM_IPC_HANDLE_SIZE);
    put(out, m.offset);
    put(out, m.bytes);
    return out;
}

static void put_credit(Payload& out, const CreditMsg& m) {
    put(out, m.op_id);
    put(out, m.slot_id);
    put(out, m.flags);
    put(out, m.generation);
    put(out, m.remote_addr);
    put(out, m.remote_rkey);
    put(out, m.reserved);
}

Payload encode(const CreditMsg& m) {
    Payload out;
    put_credit(out, m);
    return out;
}

Payload encode(const QpLaneInfo& m) {
    Payload out;
    put(out, m.lid);
    put(out, m.qpn);
    put(out, m.psn);
    out.insert(out.end(), m.gid, m.gid + 16);
    put(out, m.is_global);
    put(out, m.active_mtu);
    put(out, m.lane_id);
    return out;
}

RemoteMemoryDesc decode_memory(const Payload& p) {
    require_size(p, 24);
    return {read_le<uint64_t>(p, 0), read_le<uint64_t>(p, 8), read_le<uint32_t>(p, 16),
            read_le<uint32_t>(p, 20)};
}

IpcMemoryDesc decode_ipc(const Payload& p) {
    require_size(p, 80);
    IpcMemoryDesc m{};
    std::memcpy(m.handle.bytes, p.data(), 64);
    m.offset = read_le<uint64_t>(p, 64);
    m.bytes = read_le<uint64_t>(p, 72);
    return m;
}

static CreditMsg credit_at(const Payload& p, size_t pos) {
    return {read_le<uint32_t>(p, pos),      read_le<uint16_t>(p, pos + 4),
            read_le<uint16_t>(p, pos + 6),  read_le<uint64_t>(p, pos + 8),
            read_le<uint64_t>(p, pos + 16), read_le<uint32_t>(p, pos + 24),
            read_le<uint32_t>(p, pos + 28)};
}

CreditMsg decode_credit(const Payload& p) {
    require_size(p, 32);
    return credit_at(p, 0);
}

QpLaneInfo decode_lane(const Payload& p) {
    require_size(p, 32);
    QpLaneInfo m{
        read_le<uint32_t>(p, 0), read_le<uint32_t>(p, 4), read_le<uint32_t>(p, 8), {}, p[28], p[29],
        read_le<uint16_t>(p, 30)};
    std::memcpy(m.gid, p.data() + 12, 16);
    return m;
}

struct ControlChannel::State {
    explicit State(int fd) : socket{fd} {
        queued.reserve(512);
        partial.reserve(header_bytes + 40);
        outgoing.reserve(64 * 1024);
        const int yes = 1;
        check(setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes)), "TCP_NODELAY");
        sockaddr_storage peer{};
        socklen_t size = sizeof(peer);
        check(getpeername(fd, reinterpret_cast<sockaddr*>(&peer), &size), "getpeername");
        char host[NI_MAXHOST], port[NI_MAXSERV];
        int rc = getnameinfo(reinterpret_cast<sockaddr*>(&peer), size, host, sizeof(host), port,
                             sizeof(port), NI_NUMERICHOST | NI_NUMERICSERV);
        if (rc) throw std::runtime_error(gai_strerror(rc));
        address = std::string(host) + ":" + port;
    }

    Socket socket;
    std::atomic<bool> failed{false};
    std::string address;
    std::timed_mutex tx, rx;
    std::mutex closing;
    std::shared_mutex lifetime;
    std::vector<ControlFrame> queued;
    // Keep endpoint offers out of the credit queue. At most one OPEN and one
    // reply per key can be relevant, regardless of how often a key is retried.
    struct Pending {
        Deadline expires;
        ControlFrame frame;
    };
    std::map<std::pair<std::string, bool>, Pending> offers;

    void queue_offer(ControlFrame frame) {
        auto now = Clock::now();
        for (auto it = offers.begin(); it != offers.end();)
            if (it->second.expires <= now)
                it = offers.erase(it);
            else
                ++it;
        auto m = decode_offer(frame.payload);
        auto key = std::make_pair(m.key, frame.msg_type != ControlMsgType::SESSION_OPEN);
        if (frame.msg_type == ControlMsgType::SESSION_REJECT) {
            offers.erase({m.key, false});
            offers.erase(key);
            return;
        }
        if (offers.size() >= 128 && !offers.count(key))
            throw std::overflow_error("too many pending session offers");
        auto ttl = std::chrono::milliseconds(std::min<uint64_t>(frame.seq, INT32_MAX));
        offers.insert_or_assign(key, Pending{now + ttl, std::move(frame)});
    }
    // The cursor can stop in either a header or a payload. Only TX owns it.
    Payload outgoing;
    std::atomic<bool> has_outgoing{false};
    size_t sent = 0;
    static constexpr size_t queue_limit = 4 << 20;

    bool flush() {
        if (failed) throw std::runtime_error("control connection failed");
        while (sent < outgoing.size()) {
            auto n = send(socket.fd, outgoing.data() + sent, outgoing.size() - sent, MSG_NOSIGNAL);
            if (n < 0 && errno == EINTR) continue;
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return false;
            if (n < 0) failed = true;
            check(static_cast<int>(n), "control send");
            sent += n;
        }
        outgoing.clear();
        sent = 0;
        has_outgoing.store(false, std::memory_order_release);
        return true;
    }

    bool append(const ControlFrame& frame) {
        auto size =
            header_bytes +
            (frame.credit ? 40
                          : frame.payload.size() + (frame.msg_type >= ControlMsgType::RTS ? 8 : 0));
        if (size - header_bytes > max_payload) throw std::invalid_argument("payload too large");
        if (outgoing.size() + size > queue_limit) {
            if (outgoing.size() - sent + size > queue_limit) return false;
            outgoing.erase(outgoing.begin(), outgoing.begin() + sent);
            sent = 0;
        }
        has_outgoing.store(true, std::memory_order_release);
        put(outgoing, magic);
        put(outgoing, static_cast<uint16_t>(frame.msg_type));
        put(outgoing, frame.channel_id);
        put(outgoing, frame.seq);
        put(outgoing, static_cast<uint32_t>(size - header_bytes));
        if (frame.credit || frame.msg_type >= ControlMsgType::RTS) put(outgoing, frame.epoch);
        if (frame.credit)
            put_credit(outgoing, *frame.credit);
        else
            outgoing.insert(outgoing.end(), frame.payload.begin(), frame.payload.end());
        return true;
    }

    Payload partial;
    size_t target = header_bytes;

    std::optional<ControlFrame> read_one() {
        if (failed) throw std::runtime_error("control connection failed");
        while (partial.size() < target) {
            uint8_t block[8192];
            auto n = recv(socket.fd, block, std::min(sizeof(block), target - partial.size()), 0);
            if (n < 0 && errno == EINTR) continue;
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return std::nullopt;
            if (n <= 0) failed = true;
            check(static_cast<int>(n), "recv");
            if (!n) throw std::runtime_error("control connection closed");
            partial.insert(partial.end(), block, block + n);
            if (partial.size() == header_bytes) {
                if (read_le<uint32_t>(partial, 0) != magic)
                    throw std::runtime_error("bad frame magic");
                validate_type(static_cast<ControlMsgType>(read_le<uint16_t>(partial, 4)));
                auto length = read_le<uint32_t>(partial, 16);
                if (length > max_payload) throw std::runtime_error("control frame too large");
                target += length;
            }
        }
        ControlFrame frame{static_cast<ControlMsgType>(read_le<uint16_t>(partial, 4)),
                           read_le<uint16_t>(partial, 6),
                           read_le<uint64_t>(partial, 8),
                           {}};
        if ((frame.msg_type == ControlMsgType::CREDIT_GRANT ||
             frame.msg_type == ControlMsgType::CREDIT_RETURN) &&
            target == header_bytes + 40) {
            frame.epoch = read_le<uint64_t>(partial, header_bytes);
            frame.credit = credit_at(partial, header_bytes + 8);
        } else {
            size_t pos = header_bytes;
            if (frame.msg_type >= ControlMsgType::RTS) {
                if (target < header_bytes + 8) throw std::runtime_error("missing channel epoch");
                frame.epoch = read_le<uint64_t>(partial, pos);
                pos += 8;
            }
            frame.payload.assign(partial.begin() + pos, partial.end());
        }
        partial.clear();
        target = header_bytes;
        return frame;
    }
};

ControlChannel::ControlChannel(int fd) : state_(std::make_shared<State>(fd)) {}
ControlChannel::ControlChannel(const std::string& host, uint16_t port, int ms)
    : ControlChannel(open_socket(host, port, false, ms)) {}
ControlChannel::~ControlChannel() = default;
ControlChannel::ControlChannel(ControlChannel&&) noexcept = default;
ControlChannel& ControlChannel::operator=(ControlChannel&&) noexcept = default;

std::string ControlChannel::peer_address() const {
    return state_->address;
}

bool ControlChannel::failed() const {
    return state_->failed;
}

void ControlChannel::interrupt() const {
    std::lock_guard<std::mutex> guard(state_->closing);
    state_->failed = true;
    if (state_->socket.fd >= 0) shutdown(state_->socket.fd, SHUT_RDWR);
}

void ControlChannel::close() {
    std::lock_guard<std::mutex> guard(state_->closing);
    auto& fd = state_->socket.fd;
    if (fd < 0) return;
    state_->failed = true;
    shutdown(fd, SHUT_RDWR);
    std::unique_lock<std::shared_mutex> readers(state_->lifetime);
    std::lock_guard<std::timed_mutex> writers(state_->tx);
    ::close(fd);
    fd = -1;
}

void ControlChannel::send_frame(ControlMsgType type, uint16_t group, uint64_t seq,
                                const Payload& data) {
    send_frame({type, group, seq, data});
}

void ControlChannel::send_frame(const ControlFrame& frame, int timeout_ms) {
    validate_type(frame.msg_type);
    if (frame.payload.size() > max_payload) throw std::invalid_argument("payload too large");
    transmit(frame, timeout_ms);
}

void ControlChannel::send_credit(ControlMsgType type, const ChannelRoute& route, uint64_t seq,
                                 const CreditMsg& credit) {
    if (!try_send_frame({type, route.remote_id, seq, {}, credit, route.remote_epoch}))
        throw std::overflow_error("control credit queue exhausted");
}

bool ControlChannel::flush() {
    if (!state_->has_outgoing.load(std::memory_order_acquire) && !state_->failed)
        return true;
    std::unique_lock<std::timed_mutex> lock(state_->tx, std::try_to_lock);
    return lock && state_->flush();
}

bool ControlChannel::try_send_frame(const ControlFrame& frame) {
    validate_type(frame.msg_type);
    std::unique_lock<std::timed_mutex> lock(state_->tx, std::try_to_lock);
    if (!lock) return false;
    if (!state_->append(frame)) {
        state_->flush();
        return false;
    }
    state_->flush();
    return true;
}

void ControlChannel::transmit(const ControlFrame& frame, int timeout_ms) {
    auto end = deadline(timeout_ms);
    std::unique_lock<std::timed_mutex> lock(state_->tx, std::defer_lock);
    if (!lock.try_lock_until(end)) throw std::runtime_error("control writer timeout");
    auto drain = [&] {
        while (!state_->flush()) {
            if (wait_for(state_->socket.fd, POLLOUT, end)) continue;
            shutdown(state_->socket.fd, SHUT_RDWR);
            throw std::runtime_error("control send timeout");
        }
    };
    drain();
    state_->append(frame);
    drain();
}

std::optional<ControlFrame> ControlChannel::try_recv_message(const ChannelRoute& r,
                                                             ControlMsgType type, uint64_t tag) {
    auto frame = receive(r.local_id, 0, tag, nullptr, type);
    if (frame && frame->epoch != r.local_epoch) throw std::runtime_error("stale P2P epoch");
    return frame;
}

std::optional<ControlFrame> ControlChannel::receive(std::optional<uint16_t> group, int ms,
                                                    std::optional<uint64_t> step,
                                                    const std::string* key,
                                                    std::optional<ControlMsgType> type) {
    const auto end = deadline(ms);
    auto& s = *state_;
    auto match = [&](const ControlFrame& f) {
        if (group && f.channel_id != *group) return false;
        if (key) return decode_offer(f.payload).key == *key;
        if (type)
            return (f.msg_type == *type && f.seq == *step) || f.msg_type == ControlMsgType::ABORT;
        if (!step) return !group || f.msg_type < ControlMsgType::RTS;
        return f.seq == *step && (f.msg_type == ControlMsgType::CREDIT_GRANT ||
                                  f.msg_type == ControlMsgType::CREDIT_RETURN);
    };
    std::shared_lock<std::shared_mutex> reader(s.lifetime, std::defer_lock);
    if (ms)
        reader.lock();
    else if (!reader.try_lock())
        return std::nullopt;
    do {
        std::unique_lock<std::timed_mutex> lock(s.rx, std::defer_lock);
        if (ms) {
            if (!lock.try_lock_until(end)) return std::nullopt;
        } else if (!lock.try_lock())
            return std::nullopt;
        if (key) {
            for (bool reply : {false, true}) {
                auto it = s.offers.find({*key, reply});
                if (it == s.offers.end()) continue;
                auto pending = std::move(it->second);
                s.offers.erase(it);
                if (pending.expires > Clock::now()) return std::move(pending.frame);
            }
        }
        auto it = std::find_if(s.queued.begin(), s.queued.end(), match);
        if (it != s.queued.end()) {
            auto result = std::move(*it);
            s.queued.erase(it);
            return result;
        }
        for (unsigned i = 0; i < 64; ++i) {
            auto frame = s.read_one();
            if (!frame) break;
            if (match(*frame)) return frame;
            if (frame->channel_id == endpoint_control) {
                s.queue_offer(std::move(*frame));
                continue;
            }
            if ((frame->credit || frame->msg_type >= ControlMsgType::RTS) && s.queued.size() >= 512)
                throw std::overflow_error("control receive queue full");
            s.queued.push_back(std::move(*frame));
        }
        if (!ms) return std::nullopt;
        // Another reader can drain the socket into our queue while we wait.
        lock.unlock();
        wait_for(s.socket.fd, POLLIN, std::min(end, Clock::now() + std::chrono::milliseconds(1)));
    } while (Clock::now() < end);
    return std::nullopt;
}

std::optional<ControlFrame> ControlChannel::try_recv_credit(const ChannelRoute& route,
                                                            uint64_t step) {
    auto frame = receive(route.local_id, 0, step);
    if (frame && (!frame->credit || frame->epoch != route.local_epoch))
        throw std::runtime_error("stale or malformed channel credit");
    return frame;
}

std::optional<ControlFrame> ControlChannel::try_recv_credit(uint16_t group, uint64_t step) {
    return receive(group, 0, step);
}

std::optional<ControlFrame> ControlChannel::try_recv_frame() {
    return receive({}, 0);
}
std::optional<ControlFrame> ControlChannel::try_recv_frame(uint16_t group) {
    return receive(group, 0);
}

std::optional<ControlFrame> ControlChannel::recv_offer(const std::string& key, Deadline end) {
    return receive(endpoint_control, remaining_ms(end), {}, &key);
}

ControlFrame ControlChannel::recv_frame(int ms) {
    auto frame = receive({}, ms);
    if (!frame) throw std::runtime_error("control receive timeout");
    return std::move(*frame);
}

ControlFrame ControlChannel::recv_group(uint16_t group, int ms) {
    auto frame = receive(group, ms);
    if (!frame) throw std::runtime_error("group receive timeout");
    return std::move(*frame);
}

ControlListener::ControlListener(const std::string& host, uint16_t port, int backlog) {
    Socket socket{open_socket(host, port, true, 0)};
    check(listen(socket.fd, backlog), "listen");
    sockaddr_storage address{};
    socklen_t size = sizeof(address);
    check(getsockname(socket.fd, reinterpret_cast<sockaddr*>(&address), &size), "getsockname");
    port_ = address.ss_family == AF_INET
                ? ntohs(reinterpret_cast<sockaddr_in*>(&address)->sin_port)
                : ntohs(reinterpret_cast<sockaddr_in6*>(&address)->sin6_port);
    wake_fd_ = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    check(wake_fd_, "listener wakeup");
    fd_ = socket.release();
}

ControlListener::~ControlListener() {
    ::close(wake_fd_);
    ::close(fd_);
}

std::optional<ControlChannel> ControlListener::try_accept() {
    int peer = accept4(fd_, nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK);
    if (peer < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR))
        return std::nullopt;
    check(peer, "accept");
    return ControlChannel(peer);
}

void ControlListener::wake() {
    int rc;
    do {
        rc = eventfd_write(wake_fd_, 1);
    } while (rc < 0 && errno == EINTR);
    if (rc < 0 && errno != EAGAIN) check(rc, "listener wakeup");
}

std::optional<ControlChannel> ControlListener::wait_accept(int timeout) {
    pollfd items[] = {{fd_, POLLIN, 0}, {wake_fd_, POLLIN, 0}};
    int rc;
    do {
        rc = ::poll(items, 2, timeout);
    } while (rc < 0 && errno == EINTR);
    check(rc, "listener poll");
    if (items[1].revents) {
        eventfd_t count;
        do {
            rc = eventfd_read(wake_fd_, &count);
        } while (rc < 0 && errno == EINTR);
        check(rc, "listener notification");
    }
    if (items[0].revents) return try_accept();
    return std::nullopt;
}

ControlChannel ControlListener::accept(int ms) {
    const auto end = deadline(ms);
    do {
        auto channel = try_accept();
        if (channel) return std::move(*channel);
    } while (wait_for(fd_, POLLIN, end));
    throw std::runtime_error("control accept timeout");
}

} // namespace hetmesh
