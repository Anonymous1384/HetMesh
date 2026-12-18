#pragma once

#include "wire.hpp"
#include <hetmesh/endpoint.hpp>

#include <atomic>
#include <memory>
#include <optional>
#include <string>

namespace hetmesh {

class ControlChannel {
    struct State;
    std::shared_ptr<State> state_;
    explicit ControlChannel(std::shared_ptr<State> state) : state_(std::move(state)) {}
    explicit ControlChannel(int fd);
    friend class ControlListener;

public:
    ControlChannel(const std::string& host, uint16_t port, int timeout_ms = 10000);
    ~ControlChannel();
    ControlChannel(ControlChannel&&) noexcept;
    ControlChannel& operator=(ControlChannel&&) noexcept;
    void send_frame(const ControlFrame& frame, int timeout_ms = 10000);
    void send_frame(ControlMsgType type, uint16_t group, uint64_t seq, const Payload& payload);
    bool try_send_frame(const ControlFrame& frame);
    bool flush();
    std::optional<ControlFrame> try_recv_message(const ChannelRoute&, ControlMsgType, uint64_t tag);
    void send_credit(ControlMsgType type, const ChannelRoute& route, uint64_t seq,
                     const CreditMsg& credit);
    std::optional<ControlFrame> try_recv_credit(const ChannelRoute& route, uint64_t step);
    std::optional<ControlFrame> try_recv_frame();
    std::optional<ControlFrame> try_recv_frame(uint16_t group);
    std::optional<ControlFrame> try_recv_credit(uint16_t group, uint64_t step);
    std::optional<ControlFrame> recv_offer(const std::string& key, Deadline end);
    ControlFrame recv_frame(int timeout_ms);
    ControlFrame recv_group(uint16_t group, int timeout_ms);
    std::string peer_address() const;
    ControlChannel share() const { return ControlChannel(state_); }
    bool failed() const;
    void interrupt() const;
    void close();

private:
    void transmit(const ControlFrame& frame, int timeout_ms);
    std::optional<ControlFrame> receive(std::optional<uint16_t> group, int timeout_ms,
                                        std::optional<uint64_t> credit_step = {},
                                        const std::string* key = nullptr,
                                        std::optional<ControlMsgType> type = {});
};

class ControlListener {
    int fd_;
    uint16_t port_;
    int wake_fd_;

public:
    ControlListener(const std::string& host, uint16_t port, int backlog = 128);
    ~ControlListener();
    ControlListener(const ControlListener&) = delete;
    ControlListener& operator=(const ControlListener&) = delete;
    uint16_t bound_port() const { return port_; }
    void wake();
    std::optional<ControlChannel> wait_accept(int timeout_ms);
    std::optional<ControlChannel> try_accept();
    ControlChannel accept(int timeout_ms = 10000);
};

} // namespace hetmesh
