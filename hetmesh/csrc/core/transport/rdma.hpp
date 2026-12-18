#pragma once

#include <hetmesh/config.hpp>
#include "wire.hpp"

#include <infiniband/verbs.h>
#include <memory>
#include <string>

namespace hetmesh {

struct RdmaResources;

class RdmaMr {
    std::shared_ptr<RdmaResources> resources_;
    ibv_mr* mr_;
    friend class RdmaDevice;
    RdmaMr(std::shared_ptr<RdmaResources> resources, void* ptr, size_t length);

public:
    static constexpr int access =
        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    ~RdmaMr();
    RdmaMr(const RdmaMr&) = delete;
    RdmaMr& operator=(const RdmaMr&) = delete;
    uint64_t addr() const { return reinterpret_cast<uintptr_t>(mr_->addr); }
    size_t bytes() const { return mr_->length; }
    uint32_t lkey() const { return mr_->lkey; }
    uint32_t rkey() const { return mr_->rkey; }
    RemoteMemoryDesc remote_desc() const { return {addr(), bytes(), rkey()}; }
};

class RdmaDevice {
    friend class RdmaPeer;
    std::shared_ptr<RdmaResources> resources_;

public:
    // A zero port selects the first active port on the chosen adapter.
    explicit RdmaDevice(const std::string& name = {}, const std::string& gpu_bdf = {},
                        int gid_index = 0, uint8_t port = 0);
    std::shared_ptr<RdmaMr> register_memory(void* ptr, size_t bytes) const;
    const std::string& name() const;
    uint8_t port() const;
    const ibv_port_attr& port_attributes() const;
};

class RdmaPeer {
    struct State;
    std::unique_ptr<State> state_;

public:
    static constexpr size_t send_depth = 512;
    explicit RdmaPeer(const RdmaDevice& device, const EndpointConfig& config);
    ~RdmaPeer();
    std::vector<QpLaneInfo> local_lane_infos() const;
    void connect(const std::vector<QpLaneInfo>& remote_lanes);

    // Each batch is a single ordered chain on one QP. False means SQ backpressure.
    bool try_post_writes(uint16_t lane_id, const RdmaWriteOp* ops, size_t count);
    bool try_post_scatter_batch(uint16_t lane_id, const RdmaScatterWrite* ops, size_t count);
    size_t poll_send_completions(uint16_t lane_id, uint64_t* out_wr_ids, size_t max_count);
    size_t poll_recv_immediates(uint16_t lane_id, uint32_t* out_imms, size_t max_count);
};

} // namespace hetmesh
