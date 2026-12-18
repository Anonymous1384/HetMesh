#ifndef HETMESH_RENDEZVOUS_HPP
#define HETMESH_RENDEZVOUS_HPP

#include <chrono>
#include <functional>
#include <memory>
#include <utility>
#include <cstdint>
#include <string>
#include <vector>

namespace hetmesh {

using Bytes = std::vector<uint8_t>;
using Deadline = std::chrono::steady_clock::time_point;

struct BootstrapRound {
    std::string namespace_id;
    uint32_t rank;
    uint32_t size;
};

using GroupSpec = BootstrapRound;

class Rendezvous {
public:
    virtual ~Rendezvous() = default;
    // Results are indexed by rank within this round.
    virtual std::vector<Bytes> all_gather(const BootstrapRound& round, const Bytes& local,
                                          Deadline deadline) = 0;
};

class BootstrapStore {
public:
    virtual ~BootstrapStore() = default;
    virtual void set(const std::string& key, const Bytes& value) = 0;
    virtual Bytes get(const std::string& key, Deadline deadline) = 0;
    virtual void wait(const std::vector<std::string>& keys, Deadline deadline) = 0;
};

class StoreRendezvous final : public Rendezvous {
    BootstrapStore& store_;

public:
    explicit StoreRendezvous(BootstrapStore& store) : store_(store) {}
    std::vector<Bytes> all_gather(const BootstrapRound&, const Bytes&, Deadline) override;
};

class CallbackRendezvous final : public Rendezvous {
public:
    using Callback =
        std::function<std::vector<Bytes>(const BootstrapRound&, const Bytes&, Deadline)>;
    explicit CallbackRendezvous(Callback callback) : callback_(std::move(callback)) {}
    std::vector<Bytes> all_gather(const BootstrapRound&, const Bytes&, Deadline) override;

private:
    Callback callback_;
};

class TcpRendezvous final : public Rendezvous {
    struct State;
    std::unique_ptr<State> state_;

public:
    // Pass coordinator=true to bind the listener. Port zero selects an ephemeral port.
    TcpRendezvous(std::string host, uint16_t port, bool coordinator = false);
    ~TcpRendezvous() override;
    uint16_t bound_port() const;
    std::vector<Bytes> all_gather(const BootstrapRound&, const Bytes&, Deadline) override;
    void serve(const std::string& namespace_id, uint32_t size, Deadline deadline);
};

} // namespace hetmesh
#endif
