#pragma once

#include <hetmesh/config.hpp>
#include <hetmesh/rendezvous.hpp>

#include <cstdint>
#include <vector>
#include <optional>

namespace hetmesh {

// Host-order fields, most significant first. Transport byte order is external.
struct ImmTag {
    static constexpr uint32_t P2P_SLOT = 127; // Registered writes otherwise carry slot zero.
    static constexpr uint32_t RETIRE_FENCE = 3;
    uint32_t kind;
    uint32_t channel_id;
    uint32_t op_seq;
    uint32_t slot_id;
    uint32_t chunk_idx;

    uint32_t encode() const;
    static ImmTag decode(uint32_t bits);
};

enum class ControlMsgType : uint16_t {
    HELLO = 1,
    QP_INFO,
    MR_DESC,
    IPC_HANDLE,
    CREDIT_GRANT,
    CREDIT_RETURN,
    SYNC_BARRIER,
    CHANNEL_CLOSE,
    SESSION_OPEN,
    SESSION_ACCEPT,
    SESSION_REJECT,
    PEER_DUPLICATE,
    RTS,
    CTS,
    DATA,
    BARRIER,
    ABORT
};

struct ChannelClose {
    uint64_t local_epoch;
    uint64_t remote_epoch;
    uint64_t lane_mask;
};

struct RemoteMemoryDesc {
    uint64_t addr;
    uint64_t bytes;
    uint32_t rkey;
    uint32_t reserved = 0;
};

struct IpcMemoryDesc {
    HmIpcHandle handle;
    uint64_t offset;
    uint64_t bytes;
};

struct CreditMsg {
    uint32_t op_id;
    uint16_t slot_id;
    uint16_t flags;
    uint64_t generation;
    uint64_t remote_addr;
    uint32_t remote_rkey;
    uint32_t reserved = 0;
};

struct QpLaneInfo {
    uint32_t lid;
    uint32_t qpn;
    uint32_t psn;
    uint8_t gid[16];
    uint8_t is_global;
    uint8_t active_mtu;
    uint16_t lane_id;
};

using Payload = Bytes;
constexpr uint16_t endpoint_control = UINT16_MAX;
struct SessionOffer {
    std::string key;
    uint16_t slot;
    uint64_t epoch;
    uint64_t nonce;
    uint64_t reply_to;
};

Payload encode(const EndpointDescriptor&);
EndpointDescriptor decode_endpoint(const Payload&);
Payload encode(const GroupDescriptor&);
GroupDescriptor decode_group(const Payload&);
Payload encode(const SessionOffer&);
SessionOffer decode_offer(const Payload&);
uint64_t random_nonce();
int remaining_ms(Deadline end);

Payload encode(const ChannelClose& close);
ChannelClose decode_close(const Payload& payload);
Payload encode(const RemoteMemoryDesc& desc);
Payload encode(const IpcMemoryDesc& desc);
Payload encode(const CreditMsg& credit);
Payload encode(const QpLaneInfo& lane);
RemoteMemoryDesc decode_memory(const Payload& payload);
IpcMemoryDesc decode_ipc(const Payload& payload);
CreditMsg decode_credit(const Payload& payload);
QpLaneInfo decode_lane(const Payload& payload);

struct ControlFrame {
    ControlMsgType msg_type;
    uint16_t channel_id;
    uint64_t seq;
    Payload payload;
    // Routed credits stay inline, including while queued for another channel.
    std::optional<CreditMsg> credit = std::nullopt;
    uint64_t epoch = 0;
};

struct RdmaWriteOp {
    uint64_t local_addr;
    uint32_t lkey;
    uint64_t remote_addr;
    uint32_t rkey;
    uint32_t bytes;
    std::optional<uint32_t> imm_data;
    uint64_t wr_id;
};

struct RdmaSge {
    uint64_t addr;
    uint32_t lkey;
    uint32_t bytes;
};

struct RdmaScatterWrite {
    std::vector<RdmaSge> sges;
    uint64_t remote_addr;
    uint32_t rkey;
    std::optional<uint32_t> imm_data;
    uint64_t wr_id;
};

} // namespace hetmesh
