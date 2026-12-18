#pragma once

#include <hetmesh/comm_group.hpp>
#include <hetmesh/rendezvous.hpp>

#include "transport/wire.hpp"
#include <condition_variable>
#include <list>

namespace hetmesh {

class ControlChannel;
class IpcTransport;

class DeviceTransfer {
public:
    virtual ~DeviceTransfer() = default;
    enum class Status { WAIT, NEXT, COMPLETE };
    virtual RemoteMemoryDesc offer(size_t limit) = 0;
    virtual Status poll(const RemoteMemoryDesc& remote) = 0;
};

// Only the owner mutates the pending queues or advances device operations.
class Progress {
    struct Operation;
    std::list<Operation> pending_;
    std::mutex mutex_;
    std::condition_variable changed_;
    bool owned_ = false;
    uint64_t epoch_ = 0;
    std::atomic<bool> active_{false};
    std::atomic<bool> failed_{false};
    std::atomic<unsigned> waiters_{0};
    bool acquire(Deadline);
    void release();

public:
    Progress();
    ~Progress();
    struct Guard {
        Progress& owner;
        bool acquired;
        Guard(Progress& p, Deadline end) : owner(p), acquired(p.acquire(end)) {}
        Guard(const Guard&) = delete;
        ~Guard() {
            if (acquired) owner.release();
        }
    };
    bool pending() const { return active_.load(); }
    bool contended() const { return waiters_.load() != 0; }
    void fail() { failed_ = true; }
    void check() const {
        if (failed_) throw std::runtime_error("endpoint device failed");
    }
    void drive(Deadline);
    void poll();
    Work submit(const std::shared_ptr<TransferEndpoint>&, const std::shared_ptr<Channel>&,
                ControlMsgType, BufferView, std::shared_ptr<void>, uint64_t);
    void cancel(const Channel&);
    void drain(const Channel&, Deadline);
};

// The CPU group library depends only on this interface, including under RTTI checks.
class GroupExecution {
public:
    virtual ~GroupExecution() = default;
    virtual ControlChannel control(PeerHandle) = 0;
    virtual std::unique_ptr<DeviceTransfer> transfer(const std::shared_ptr<Channel>&, BufferView,
                                                     const std::shared_ptr<void>&, bool,
                                                     MrCache&) = 0;
    virtual void connect(PeerHandle, ControlChannel, int timeout_ms) = 0;
    virtual std::shared_ptr<StagingPools> staging() const = 0;
    virtual std::shared_ptr<PreparedTransfer>
    prepare(const std::vector<std::shared_ptr<Channel>>& channels, const RuntimeProgram& input,
            MrCache& cache, int timeout_ms) = 0;
    virtual void retire(const std::vector<std::shared_ptr<Channel>>& channels, Deadline end) = 0;
    virtual void execute(PreparedTransfer& plan, uint64_t step, int timeout_ms) = 0;
};

class PipelineEngine final : public GroupExecution {
public:
    struct State;
    ~PipelineEngine() override;
    const HmCapabilities& capabilities() const;
    HmContext context() const;
    IpcTransport& ipc();
    // Connect each pair concurrently at the two endpoints, before prepare().
    void connect(PeerHandle peer, ControlChannel channel, int timeout_ms = 10000) override;
    void export_ipc(PeerHandle peer, uint16_t group, uint64_t seq, BufferView view);
    BufferView import_ipc(PeerHandle peer, uint16_t group, uint64_t seq, int timeout_ms = 10000);

private:
    friend class TransferEndpoint;
    ControlChannel control(PeerHandle) override;
    std::unique_ptr<DeviceTransfer> transfer(const std::shared_ptr<Channel>&, BufferView,
                                             const std::shared_ptr<void>&, bool, MrCache&) override;
    std::shared_ptr<StagingPools> staging() const override;
    std::string pci_bdf() const;
    friend class RuntimeContext;
    friend class CommGroup;
    PipelineEngine(BackendLibrary backend, EndpointConfig config, RuntimeOptions options,
                   Progress&);
    std::shared_ptr<PreparedTransfer> prepare(const std::vector<std::shared_ptr<Channel>>& channels,
                                              const RuntimeProgram& input, MrCache& cache,
                                              int timeout_ms) override;
    void retire(const std::vector<std::shared_ptr<Channel>>& channels, Deadline end) override;
    void execute(PreparedTransfer& plan, uint64_t step, int timeout_ms) override;
    std::unique_ptr<State> state_;
};

} // namespace hetmesh
