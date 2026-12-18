#ifndef HETMESH_COMM_GROUP_HPP
#define HETMESH_COMM_GROUP_HPP

#include <hetmesh/endpoint.hpp>
#include <hetmesh/program.hpp>
#include <atomic>
#include <hetmesh/work.hpp>

namespace hetmesh {

class PreparedTransfer;

// Ranks are group-local. Peer connections, allocation registrations and both
// bounded staging arenas are shared by every group on the endpoint.
class CommGroup {
public:
    CommGroup(std::shared_ptr<TransferEndpoint> endpoint, std::vector<PeerHandle> ranks);
    CommGroup(std::shared_ptr<TransferEndpoint> endpoint, std::vector<ChannelRoute> routes);
    ~CommGroup();
    CommGroup(const CommGroup&) = delete;
    CommGroup& operator=(const CommGroup&) = delete;

    uint64_t group_uid() const { return uid_; }
    uint64_t group_id() const { return uid_; }
    const ChannelRoute& route(int32_t rank) const;
    // Call on every participant. Destruction without close quarantines the leases.
    void close(int timeout_ms = 5000);
    PeerHandle peer_handle(int32_t rank) const;

    Work isend(int32_t peer_rank, BufferView src, std::shared_ptr<void> owner, uint64_t tag = 0);
    Work irecv(int32_t peer_rank, BufferView dst, std::shared_ptr<void> owner, uint64_t tag = 0);
    void send(int32_t peer_rank, BufferView src, std::shared_ptr<void> owner, uint64_t tag = 0,
              int timeout_ms = 30000);
    void recv(int32_t peer_rank, BufferView dst, std::shared_ptr<void> owner, uint64_t tag = 0,
              int timeout_ms = 30000);
    void barrier(int timeout_ms = 30000);

    // TCP-only rendezvous groups accept unbound routing metadata for peer setup.
    // Host groups replay contiguous transfers over the CPU P2P queues. Device groups reuse the
    // same registered bindings for monotonically increasing steps.
    void prepare(const RuntimeProgram& program, int timeout_ms = 10000);
    // Pre-negotiate a sequence of staged transfers over a single lane.
    // All peers must replay the same matching order and retain their buffers.
    void prepare_stages(const std::vector<RuntimeProgram>& stages, int timeout_ms = 10000);
    void execute_stage(size_t index, uint64_t step, int timeout_ms = 30000);
    void execute(uint64_t step, int timeout_ms = 30000);

private:
    friend class TransferEndpoint;
    CommGroup(std::shared_ptr<TransferEndpoint>, std::vector<EndpointDescriptor>, uint32_t,
              GroupUid);
    void ensure_peers(const TransferProgram&, Deadline);
    void ensure_rank(uint32_t, Deadline);
    std::vector<EndpointDescriptor> members_;
    uint32_t self_ = 0;
    uint64_t barrier_seq_ = 0;
    GroupUid nonce_ = 0;
    std::shared_ptr<TransferEndpoint> endpoint_;
    void bind(const std::vector<PeerHandle>& ranks, const std::vector<ChannelRoute>& routes);
    void check_active() const;
    void release_channels();
    uint64_t uid_;
    std::vector<std::shared_ptr<Channel>> channels_;
    std::atomic<bool> closing_{false};
    bool released_ = false;
    std::timed_mutex mutex_;
    struct HostOp {
        int32_t rank;
        uint32_t tag;
        Direction direction;
        BufferView view;
    };
    std::vector<HostOp> host_ops_;
    void prepare_host(const RuntimeProgram&);
    std::vector<std::shared_ptr<PreparedTransfer>> prepared_;
};

} // namespace hetmesh

#endif
