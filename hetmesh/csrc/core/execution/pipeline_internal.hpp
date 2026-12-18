#pragma once

#include "progress.hpp"
#include "protocol.hpp"
#include "device/backend.hpp"
#include "transport/control.hpp"
#include "transport/ipc.hpp"
#include "transport/rdma.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <mutex>

namespace hetmesh {

using Clock = std::chrono::steady_clock;

std::byte* slice(const BufferView& view, size_t offset, size_t length);
ControlFrame expect(ControlChannel& channel, Msg type, uint16_t group, uint64_t seq, int timeout);

struct Peer {
    ControlChannel control;
    RdmaPeer rdma;
    std::mutex polling;
    ChannelMux mux;
    const uint32_t lanes;

    Peer(PeerHandle handle, ControlChannel channel, const RdmaDevice& device,
         const EndpointConfig& config, int timeout);
    void attach(const std::shared_ptr<Channel>& channel);
    void drain_cqs();
    void poll(const ChannelRoute& route, std::vector<Signal>& result);
    template <class Op>
    bool post(const ChannelRoute& route, uint16_t lane, Op* ops, size_t count, uint32_t tag);
};

struct Stream {
    const HmBackendV1* api;
    HmContext ctx;
    HmStream handle = nullptr;

    Stream(const HmBackendV1* backend, HmContext context, int id)
        : api(backend), ctx(context) {
        check_backend(api->create_stream(ctx, id, &handle), "create_stream");
    }

    HmStream get() const { return handle; }

    ~Stream() {
        if (handle && api->destroy_stream(ctx, handle) != HM_OK) std::terminate();
    }

    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

struct Arena {
    std::shared_ptr<std::byte> storage;
    std::shared_ptr<RdmaMr> mr;
};

struct PipelineEngine::State {
    BackendLibrary backend;
    EndpointConfig config;
    HmAllocationClass allocation;
    std::shared_ptr<HmContextImpl> context;
    HmCapabilities caps{};
    Stream pack;
    Stream unpack;
    IpcTransport ipc;
    RuntimeOptions options;
    std::unique_ptr<RdmaDevice> device;
    void ensure_staging(MrCache&);
    std::shared_ptr<Arena> tx, rx;
    std::atomic<uint64_t> next_generation{0};
    Progress& progress;
    CopyWorker copies;
    std::shared_ptr<StagingPools> pools;
    // Failed writes can still own a DMA reference until QP destruction.
    struct Lease {
        std::shared_ptr<void> token;
        MrRecord registration;
    };
    std::vector<Lease> quarantined;
    std::mutex mutex;
    std::map<PeerHandle, std::shared_ptr<Peer>> peers;
    std::set<PeerHandle> connecting;

    State(BackendLibrary library, EndpointConfig cfg, const RuntimeOptions& options, Progress&);
    std::shared_ptr<Arena> arena(uint32_t slots);
    std::shared_ptr<Peer> peer(PeerHandle handle);
    MrRecord registration(MrCache& cache, BufferView view, const std::shared_ptr<void>& owner,
                          uint64_t generation = 0);
};

void prepare_registered(PipelineEngine::State& s, MrCache& cache, PreparedOp& w,
                        const RegisteredWriteOp& op);
void prepare_staged(PipelineEngine::State& s, const RuntimeProgram& input, PreparedOp& w,
                    const StagedHopOp& op);
void prepare_tiled(PreparedOp& w, const TiledTransferOp& op);
void bind_direct(PreparedTransfer& plan, PreparedOp& w, ControlChannel& channel, int timeout);

struct Step : Protocol {
    PipelineEngine::State& s;
    std::map<PeerHandle, std::shared_ptr<Peer>> peers;
    std::array<RdmaWriteOp, RdmaPeer::send_depth> writes{};
    std::vector<HmCopyRect> rects, worker_rects;
    std::vector<std::pair<ControlChannel*, ControlFrame>> deferred;
    std::vector<Signal> signals;

    Step(PipelineEngine::State& state, PreparedTransfer& program, uint64_t step);
    ~Step();
    void run(int timeout);
    void receive(PeerHandle peer, Signal signal);
    void complete_events(Task& task);
    void start(Task& task, uint32_t i);
    void schedule_copy(Task& task, uint32_t i);
    void copy_chunk(Chunk& c);
    void record(Chunk& c, HmStream stream);
    void publish(void* dst, size_t bytes);
    void copy(void* dst, const void* src, size_t bytes, HmStream stream, HmCopyKind kind);
    void credit(const PreparedOp& w, Chunk& c, Msg type);
    void post_direct(const PreparedOp& w);
    void tile_copy(const PreparedOp& w, uint32_t i, std::byte* arena, bool pack);
    void staged_copy(const PreparedOp& w, uint32_t i, std::byte* arena, bool pack);
    void post(Task& task, uint32_t i);
};

} // namespace hetmesh
