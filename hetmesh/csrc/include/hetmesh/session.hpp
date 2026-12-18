#ifndef HETMESH_SESSION_HPP
#define HETMESH_SESSION_HPP

#include <hetmesh/endpoint.hpp>
#include <hetmesh/program.hpp>
#include <hetmesh/work.hpp>

namespace hetmesh {

enum class RegionAccess { READ_ONLY, REMOTE_WRITE };

class ExportedRegion {
    friend class PeerSession;
    BufferView view_;
    RegionAccess access_;
    uint64_t generation_;
    std::shared_ptr<void> owner_;
    std::weak_ptr<Channel> channel_;
    ExportedRegion(BufferView, RegionAccess, uint64_t, std::shared_ptr<void>,
                   const std::shared_ptr<Channel>&);

public:
    size_t bytes() const { return view_.bytes; }
    RegionAccess access() const { return access_; }
    uint64_t generation() const { return generation_; }
    bool valid() const;
    BufferView writable_slice(uint64_t generation, size_t offset, size_t length) const;
};

class PeerSession {
    friend class TransferEndpoint;
    std::shared_ptr<TransferEndpoint> endpoint_;
    std::shared_ptr<Channel> channel_;
    std::timed_mutex mutex_;
    bool in_flight_ = false;
    std::shared_ptr<class PreparedTransfer> prepared_;
    bool released_ = false;
    PeerSession(std::shared_ptr<TransferEndpoint>, std::shared_ptr<Channel>);
    void release();

public:
    ~PeerSession();
    const ChannelRoute& route() const;
    Work isend(BufferView src, std::shared_ptr<void> owner, uint64_t tag = 0);
    Work irecv(BufferView dst, std::shared_ptr<void> owner, uint64_t tag = 0);
    void send(BufferView src, std::shared_ptr<void> owner, uint64_t tag = 0,
              int timeout_ms = 30000);
    void recv(BufferView dst, std::shared_ptr<void> owner, uint64_t tag = 0,
              int timeout_ms = 30000);
    ExportedRegion export_region(BufferView view, RegionAccess access, std::shared_ptr<void> owner);
    void prepare_write(const ExportedRegion& region, uint64_t generation, size_t offset,
                       size_t length, int timeout_ms = 10000);
    void prepare_write(BufferView source, std::shared_ptr<void> owner, int timeout_ms = 10000);
    void execute(uint64_t step, int timeout_ms = 30000);
    void close(int timeout_ms = 5000);

private:
    void prepare(BufferView, Direction, std::shared_ptr<void>, int);
};

} // namespace hetmesh
#endif
