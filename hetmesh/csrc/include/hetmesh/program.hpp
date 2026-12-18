#ifndef HETMESH_PROGRAM_HPP
#define HETMESH_PROGRAM_HPP

#include <hetmesh/config.hpp>

#include <map>
#include <memory>
#include <optional>
#include <vector>

namespace hetmesh {

enum class PrimitiveKind { REGISTERED_WRITE, STAGED_TRANSFER, TILED_TRANSFER };
enum class HopKind { LOCAL_RELAY, FABRIC_RDMA, LOCAL_FANOUT, CONVERT_PACK, CONVERT_UNPACK };
enum class RegionKind : uint16_t { PAYLOAD, COMPANION_SCALE, MIRRORED_HBM };

struct RegionRequirement {
    uint32_t route_id;
    uint16_t chunk_idx;
    RegionKind kind;
    // Tags 0 and 1 identify payload and scale. Higher tags distinguish mirrors.
    uint16_t region_tag = static_cast<uint16_t>(kind);
};

struct CopyRectSpec {
    size_t src_offset;
    size_t dst_offset;
    size_t width;
    size_t height;
    size_t src_pitch;
    size_t dst_pitch;
};

struct RegisteredWriteOp {
    uint32_t op_id = 0;
    int32_t peer_rank = 0;
    uint16_t lane_id = 0;
    uintptr_t local_addr = 0;
    uint64_t remote_addr = 0;
    uint32_t remote_rkey = 0;
    size_t byte_length = 0;
    uint64_t completion_token = 0;
    uint32_t phase = 0;
    uint32_t edge_id = 0;
};

struct StagedHopOp {
    uint32_t op_id = 0;
    uint32_t route_id = 0;
    int32_t peer_rank = 0;
    uint16_t lane_id = 0;
    HopKind hop_kind = HopKind::FABRIC_RDMA;
    size_t total_bytes = 0;
    size_t chunk_bytes = 0;
    uint32_t chunk_count = 0;
    uint32_t fanout_readers = 1;
    bool requires_scale = false;
    uint32_t phase = 0;
    uint32_t edge_id = 0;
    std::optional<uint32_t> depends_on_op;
    std::vector<RegionRequirement> required_regions;
};

struct TiledTransferOp {
    uint32_t op_id = 0;
    uint32_t route_id = 0;
    int32_t peer_rank = 0;
    uint16_t lane_id = 0;
    size_t tile_bytes = 0;
    size_t wr_chunk_bytes = 0;
    uint32_t pipeline_depth = 0;
    uint32_t tile_count = 0;
    // The rectangle template repeats at each tile's byte offset.
    std::vector<CopyRectSpec> rects;
    uint32_t phase = 0;
    uint32_t edge_id = 0;
    std::vector<RegionRequirement> required_regions;
};

struct TransferProgram {
    uint64_t group_id = 0; // Application metadata, never encoded in an immediate.
    uint64_t program_seq = 0;
    AdmissionConfig admission;
    std::vector<RegisteredWriteOp> registered_writes;
    std::vector<StagedHopOp> staged_hops;
    std::vector<TiledTransferOp> tiled_transfers;

    // Runtime preparation can bind addresses from the registration exchange.
    void validate(const EndpointConfig& config = {}, bool bind_addresses = false) const;
};

enum class Direction { SEND, RECEIVE };

struct BufferView {
    void* data = nullptr;
    size_t bytes = 0;
    // Foreign views retain their exporter even when copied into a prepared program.
    std::shared_ptr<void> owner{};
    bool readonly = false;
    bool device = false;
};

// Bindings are local to this rank. Keep buffers alive through execution and
// evict cached registrations before freeing them. For a scaled wire chunk,
// bind separate INT8 payload and FP32 scale arrays. A local dependency reads
// its parent's destination unless an explicit source view is provided.
// Transform descriptors specify the conversion; views define the addresses
// and the program defines the element count and chunk boundaries.
struct OpBinding {
    Direction direction = Direction::SEND;
    BufferView src;
    BufferView dst;
    std::vector<BufferView> scatter;
    std::vector<BufferView> mirrors;
    BufferView scales;
    BufferView source_scales;
    // An INT8 row occupies row_width bytes plus one FP32 companion on the wire.
    size_t row_width = 0;
    std::optional<HmTransformDesc> transform;
    HmAllocationClass allocation = HM_ALLOC_APP_TENSOR;
    std::shared_ptr<void> owner_token{};
    uint64_t owner_generation = 0;
};

// Peers agree on group, program sequence, wire operation IDs and order.
// One-sided registered destinations require consumer synchronization before
// reuse. Staged and tiled destinations instead recycle slots by credit.
struct RuntimeProgram {
    TransferProgram program;
    std::map<uint32_t, OpBinding> bindings;
    uint32_t grant_lead = 0;
};

} // namespace hetmesh

#endif
