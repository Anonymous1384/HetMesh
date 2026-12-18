#ifndef HETMESH_CONFIG_HPP
#define HETMESH_CONFIG_HPP

#include <hetmesh/backend_abi.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace hetmesh {

struct EndpointConfig {
    int32_t device_id = 0;
    size_t staging_slot_bytes = 1 << 20;
    uint32_t send_pool_slots = 8;
    uint32_t recv_pool_slots = 8;
    uint32_t max_slots_per_peer = 4;
    uint32_t qp_lanes_per_peer = 1;
    int32_t gid_index = 0;
    uint32_t mtu = 4096;
    uint32_t inline_threshold = 0;
    size_t tile_bytes = 1 << 20;
    size_t wr_chunk_bytes = 1 << 16;
    uint32_t pipeline_depth = 2;

    void validate() const {
        if (device_id < 0 || gid_index < 0 || !qp_lanes_per_peer || qp_lanes_per_peer > 64) {
            throw std::invalid_argument("invalid device, GID index or lane count");
        }
        if (!staging_slot_bytes || !send_pool_slots || !recv_pool_slots || send_pool_slots > 128 ||
            recv_pool_slots > 128 || !max_slots_per_peer || max_slots_per_peer > 128) {
            throw std::invalid_argument("invalid staging capacity");
        }
        if (mtu < 256 || mtu > 4096 || (mtu & (mtu - 1)) || inline_threshold > mtu) {
            throw std::invalid_argument("invalid MTU or inline threshold");
        }
        if (!pipeline_depth || !wr_chunk_bytes || !tile_bytes || tile_bytes > staging_slot_bytes ||
            wr_chunk_bytes > tile_bytes) {
            throw std::invalid_argument("invalid tile configuration");
        }
    }
};

struct RuntimeOptions {
    std::string hca;
    uint8_t port = 0;
    bool select_by_pci = true;
    HmAllocationClass staging_class = HM_ALLOC_DEVICE_STAGING;
};

using EndpointId = std::array<uint8_t, 16>;
using GroupUid = uint64_t;

struct EndpointDescriptor {
    EndpointId endpoint_id{};
    uint64_t incarnation = 0;
    std::string control_host;
    uint16_t control_port = 0;
    int32_t device_id = 0;
    std::string pci_bdf;
    std::string backend_name;
    uint64_t compat_hash = 0;
};

struct GroupDescriptor {
    EndpointDescriptor endpoint;
    uint32_t group_rank;
    uint16_t local_channel_id;
    uint64_t local_epoch;
    GroupUid nonce;
};

void configure_endpoint(RuntimeOptions options, EndpointConfig config, std::string plugin_path = {},
                        std::string control_host = {});

struct TransportPath {
    uint16_t nic = 0;
    uint16_t lane = 0;
};

enum class AdmissionPolicy { UNCONSTRAINED, WINDOW, PHASE_BARRIER };

struct AdmissionConfig {
    AdmissionPolicy policy = AdmissionPolicy::UNCONSTRAINED;
    uint32_t window_size = 0;

    void validate() const {
        if ((policy == AdmissionPolicy::WINDOW) != (window_size > 0)) {
            throw std::invalid_argument("only WINDOW requires a positive window size");
        }
        if (policy != AdmissionPolicy::UNCONSTRAINED && policy != AdmissionPolicy::WINDOW &&
            policy != AdmissionPolicy::PHASE_BARRIER) {
            throw std::invalid_argument("unknown admission policy");
        }
    }
};

} // namespace hetmesh

#endif
