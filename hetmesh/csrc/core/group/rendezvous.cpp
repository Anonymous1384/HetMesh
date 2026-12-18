#include <hetmesh/rendezvous.hpp>
#include "transport/control.hpp"

namespace hetmesh {
namespace {
void validate(const BootstrapRound& round, Deadline end) {
    if (round.namespace_id.empty() || round.rank >= round.size)
        throw std::invalid_argument("invalid bootstrap round");
    remaining_ms(end);
}

Bytes round_key(const BootstrapRound& round) {
    auto key = round.namespace_id + "/" + std::to_string(round.size);
    return {key.begin(), key.end()};
}

Bytes receive(ControlChannel& peer, uint32_t rank, Deadline end) {
    auto f = peer.recv_frame(remaining_ms(end));
    if (f.msg_type != ControlMsgType::SYNC_BARRIER || f.seq != rank)
        throw std::runtime_error("unexpected bootstrap rank");
    return std::move(f.payload);
}
} // namespace

std::vector<Bytes> StoreRendezvous::all_gather(const BootstrapRound& round, const Bytes& local,
                                               Deadline end) {
    validate(round, end);
    std::vector<std::string> keys;
    for (uint32_t i = 0; i < round.size; ++i)
        keys.push_back(round.namespace_id + "/" + std::to_string(round.size) + "/" +
                       std::to_string(i));
    store_.set(keys[round.rank], local);
    store_.wait(keys, end);
    std::vector<Bytes> result;
    for (auto& key : keys)
        result.push_back(store_.get(key, end));
    return result;
}

std::vector<Bytes> CallbackRendezvous::all_gather(const BootstrapRound& round, const Bytes& local,
                                                  Deadline end) {
    validate(round, end);
    auto result = callback_(round, local, end);
    if (result.size() != round.size || result[round.rank] != local)
        throw std::invalid_argument("inconsistent bootstrap callback");
    return result;
}

struct TcpRendezvous::State {
    std::string host;
    uint16_t port;
    std::unique_ptr<ControlListener> listener;

    std::vector<Bytes> collect(const BootstrapRound& round, const Bytes* local, Deadline end) {
        if (!listener || round.rank != 0) throw std::logic_error("expected coordinator");
        auto key = round_key(round);
        std::vector<Bytes> result(round.size);
        std::vector<std::optional<ControlChannel>> peers(round.size);
        if (local) result[0] = *local;
        for (uint32_t i = local ? 1 : 0; i < round.size; ++i) {
            auto socket = listener->accept(remaining_ms(end));
            auto f = socket.recv_frame(remaining_ms(end));
            auto rank = f.seq;
            if (f.msg_type != ControlMsgType::HELLO || f.payload != key || rank >= round.size ||
                (local && !rank) || peers[rank])
                throw std::invalid_argument("invalid bootstrap participant");
            result[rank] = receive(socket, rank, end);
            peers[rank] = std::move(socket);
        }
        for (auto& peer : peers)
            if (peer) {
                for (uint32_t i = 0; i < round.size; ++i)
                    peer->send_frame({ControlMsgType::SYNC_BARRIER, 0, i, result[i]},
                                     remaining_ms(end));
            }
        return result;
    }
};

TcpRendezvous::TcpRendezvous(std::string host, uint16_t port, bool coordinator)
    : state_(new State{std::move(host), port, {}}) {
    if (coordinator) {
        state_->listener = std::make_unique<ControlListener>(state_->host, port);
        state_->port = state_->listener->bound_port();
    } else if (!port)
        throw std::invalid_argument("missing coordinator port");
}
TcpRendezvous::~TcpRendezvous() = default;
uint16_t TcpRendezvous::bound_port() const {
    return state_->port;
}

void TcpRendezvous::serve(const std::string& name, uint32_t size, Deadline end) {
    BootstrapRound round{name, 0, size};
    validate(round, end);
    state_->collect(round, nullptr, end);
}

std::vector<Bytes> TcpRendezvous::all_gather(const BootstrapRound& round, const Bytes& local,
                                             Deadline end) {
    validate(round, end);
    if (state_->listener) return state_->collect(round, &local, end);
    ControlChannel peer(state_->host, state_->port, remaining_ms(end));
    peer.send_frame({ControlMsgType::HELLO, 0, round.rank, round_key(round)}, remaining_ms(end));
    peer.send_frame({ControlMsgType::SYNC_BARRIER, 0, round.rank, local}, remaining_ms(end));
    std::vector<Bytes> result;
    for (uint32_t i = 0; i < round.size; ++i)
        result.push_back(receive(peer, i, end));
    return result;
}
} // namespace hetmesh
