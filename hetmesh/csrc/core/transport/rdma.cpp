#include "rdma.hpp"

#include <arpa/inet.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <random>
#include <stdexcept>
#include <system_error>
#include <type_traits>

namespace hetmesh {
namespace {

void verbs_check(int rc, const char* op) {
    if (rc) throw std::system_error(rc > 0 ? rc : errno, std::generic_category(), op);
}

template <class T> T* checked(T* result, const char* op) {
    if (!result) throw std::system_error(errno, std::generic_category(), op);
    return result;
}

using Context = std::unique_ptr<ibv_context, decltype(&ibv_close_device)>;
using Pd = std::unique_ptr<ibv_pd, decltype(&ibv_dealloc_pd)>;
using Cq = std::unique_ptr<ibv_cq, decltype(&ibv_destroy_cq)>;
using Qp = std::unique_ptr<ibv_qp, decltype(&ibv_destroy_qp)>;
namespace fs = std::filesystem;

size_t pci_distance(const fs::path& gpu, const std::string& name) {
    const auto nic = fs::canonical(fs::path("/sys/class/infiniband") / name / "device");
    return std::distance(gpu.begin(), gpu.end()) + std::distance(nic.begin(), nic.end()) -
           2 * std::distance(gpu.begin(),
                             std::mismatch(gpu.begin(), gpu.end(), nic.begin(), nic.end()).first);
}

ibv_mtu mtu_code(uint32_t bytes) {
    ibv_mtu code = IBV_MTU_256;
    while (bytes > 256) {
        code = static_cast<ibv_mtu>(code + 1);
        bytes >>= 1;
    }
    return code;
}

} // namespace

struct RdmaResources {
    Context context{nullptr, ibv_close_device};
    Pd pd{nullptr, ibv_dealloc_pd};
    std::string name;
    uint8_t port = 0;
    uint8_t gid_index = 0;
    ibv_port_attr attr{};
    ibv_gid gid{};
    bool global = false;
    uint32_t max_sge = 0;
};

RdmaDevice::RdmaDevice(const std::string& name, const std::string& gpu_bdf, int gid_index,
                       uint8_t port)
    : resources_(std::make_shared<RdmaResources>()) {
    if (gid_index < 0 || gid_index > 255) throw std::invalid_argument("invalid GID index");
    int count = 0;
    std::unique_ptr<ibv_device*, decltype(&ibv_free_device_list)> devices(
        checked(ibv_get_device_list(&count), "ibv_get_device_list"), ibv_free_device_list);
    fs::path gpu;
    if (name.empty() && !gpu_bdf.empty()) {
        if (gpu_bdf.find('/') != std::string::npos || gpu_bdf.size() != 12) {
            throw std::invalid_argument("invalid GPU BDF");
        }
        std::string normalized = gpu_bdf;
        std::transform(normalized.begin(), normalized.end(), normalized.begin(),
                       [](unsigned char c) { return std::tolower(c); });
        gpu = fs::canonical(fs::path("/sys/bus/pci/devices") / normalized);
    }
    size_t best = SIZE_MAX;
    auto& r = *resources_;
    for (int i = 0; i < count; ++i) {
        auto* device = devices.get()[i];
        std::string candidate = ibv_get_device_name(device);
        if (!name.empty() && name != candidate) continue;
        Context ctx(checked(ibv_open_device(device), "ibv_open_device"), ibv_close_device);
        ibv_device_attr info{};
        verbs_check(ibv_query_device(ctx.get(), &info), "ibv_query_device");
        for (int p = 1; p <= info.phys_port_cnt; ++p) {
            if (port && p != port) continue;
            ibv_port_attr attr{};
            verbs_check(ibv_query_port(ctx.get(), p, &attr), "ibv_query_port");
            if (attr.state != IBV_PORT_ACTIVE) continue;
            const size_t distance = gpu.empty() ? 0 : pci_distance(gpu, candidate);
            if (distance >= best) break;
            best = distance;
            r.context = std::move(ctx);
            r.attr = attr;
            r.name = candidate;
            r.port = p;
            r.max_sge = std::min(16, info.max_sge);
            break;
        }
        if (best == 0) break;
    }
    if (!r.context) throw std::runtime_error("no matching active RDMA port");
    if (gid_index >= r.attr.gid_tbl_len)
        throw std::invalid_argument("GID index outside port table");
    r.gid_index = gid_index;
    r.global = r.attr.link_layer == IBV_LINK_LAYER_ETHERNET;
    verbs_check(ibv_query_gid(r.context.get(), r.port, gid_index, &r.gid), "ibv_query_gid");
    if (r.global) {
        ibv_gid_entry entry{};
        verbs_check(ibv_query_gid_ex(r.context.get(), r.port, gid_index, &entry, 0),
                    "ibv_query_gid_ex");
        if (entry.gid_type != IBV_GID_TYPE_ROCE_V2)
            throw std::invalid_argument("expected RoCEv2 GID");
    }
    r.pd.reset(checked(ibv_alloc_pd(r.context.get()), "ibv_alloc_pd"));
}

const std::string& RdmaDevice::name() const {
    return resources_->name;
}
uint8_t RdmaDevice::port() const {
    return resources_->port;
}
const ibv_port_attr& RdmaDevice::port_attributes() const {
    return resources_->attr;
}

RdmaMr::RdmaMr(std::shared_ptr<RdmaResources> resources, void* ptr, size_t length)
    : resources_(std::move(resources)),
      mr_(checked(ibv_reg_mr(resources_->pd.get(), ptr, length, access), "ibv_reg_mr")) {}

RdmaMr::~RdmaMr() {
    if (ibv_dereg_mr(mr_)) std::terminate();
}

std::shared_ptr<RdmaMr> RdmaDevice::register_memory(void* ptr, size_t bytes) const {
    if (!ptr || !bytes || reinterpret_cast<uintptr_t>(ptr) > UINTPTR_MAX - bytes) {
        throw std::invalid_argument("invalid MR range");
    }
    return std::shared_ptr<RdmaMr>(new RdmaMr(resources_, ptr, bytes));
}

namespace {

constexpr size_t depth = RdmaPeer::send_depth;
constexpr size_t refill = 256;

struct RdmaLane {
    Cq send_cq{nullptr, ibv_destroy_cq};
    Cq recv_cq{nullptr, ibv_destroy_cq};
    Qp qp{nullptr, ibv_destroy_qp};
    QpLaneInfo info{};
    uint32_t inline_threshold;
    uint32_t max_sge;
    std::vector<ibv_sge> sges;
    std::vector<ibv_send_wr> writes;
    std::array<ibv_recv_wr, refill> receives{};
    std::array<ibv_wc, depth> completions{};
    size_t posted = 0;
    size_t outstanding = 0;
    std::mutex mutex;

    RdmaLane(const RdmaResources& r, const EndpointConfig& config, uint16_t lane)
        : inline_threshold(config.inline_threshold), max_sge(r.max_sge), sges(depth * max_sge),
          writes(depth) {
        for (Cq* cq : {&send_cq, &recv_cq}) {
            cq->reset(checked(ibv_create_cq(r.context.get(), 1024, nullptr, nullptr, 0),
                              "ibv_create_cq"));
        }
        ibv_qp_init_attr init{};
        init.send_cq = send_cq.get();
        init.recv_cq = recv_cq.get();
        init.qp_type = IBV_QPT_RC;
        init.cap.max_send_wr = depth;
        init.cap.max_recv_wr = 512;
        init.cap.max_send_sge = max_sge;
        init.cap.max_recv_sge = 1;
        init.cap.max_inline_data = inline_threshold;
        qp.reset(checked(ibv_create_qp(r.pd.get(), &init), "ibv_create_qp"));
        info.lid = r.attr.lid;
        info.qpn = qp->qp_num;
        info.psn = std::random_device{}() & 0xffffff;
        std::memcpy(info.gid, r.gid.raw, 16);
        info.is_global = r.global;
        info.active_mtu = std::min(r.attr.active_mtu, mtu_code(config.mtu));
        info.lane_id = lane;
        for (size_t i = 1; i < refill; ++i)
            receives[i - 1].next = &receives[i];
    }

    void replenish() {
        ibv_recv_wr* bad = nullptr;
        verbs_check(ibv_post_recv(qp.get(), receives.data(), &bad), "ibv_post_recv");
        posted += refill;
    }

    void connect(const RdmaResources& r, const QpLaneInfo& remote) {
        if (remote.lane_id != info.lane_id || remote.is_global != info.is_global ||
            remote.active_mtu < IBV_MTU_256 || remote.active_mtu > IBV_MTU_4096 || !remote.qpn ||
            remote.qpn > 0xffffff || remote.psn > 0xffffff || remote.lid > UINT16_MAX) {
            throw std::invalid_argument("incompatible RDMA lane descriptor");
        }
        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT;
        attr.port_num = r.port;
        attr.pkey_index = 0;
        attr.qp_access_flags = IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
        verbs_check(
            ibv_modify_qp(qp.get(), &attr,
                          IBV_QP_STATE | IBV_QP_PORT | IBV_QP_PKEY_INDEX | IBV_QP_ACCESS_FLAGS),
            "QP INIT");
        replenish();
        replenish();
        attr.qp_state = IBV_QPS_RTR;
        attr.path_mtu = static_cast<ibv_mtu>(std::min(info.active_mtu, remote.active_mtu));
        attr.dest_qp_num = remote.qpn;
        attr.rq_psn = remote.psn;
        attr.max_dest_rd_atomic = 1;
        attr.min_rnr_timer = 12;
        attr.ah_attr.port_num = r.port;
        attr.ah_attr.dlid = remote.lid;
        attr.ah_attr.is_global = r.global;
        if (r.global) {
            std::memcpy(attr.ah_attr.grh.dgid.raw, remote.gid, 16);
            attr.ah_attr.grh.sgid_index = r.gid_index;
            attr.ah_attr.grh.hop_limit = 64;
        }
        verbs_check(ibv_modify_qp(qp.get(), &attr,
                                  IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                                      IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC |
                                      IBV_QP_MIN_RNR_TIMER),
                    "QP RTR");
        attr.qp_state = IBV_QPS_RTS;
        attr.sq_psn = info.psn;
        attr.timeout = 14;
        attr.retry_cnt = 7;
        attr.rnr_retry = 7;
        attr.max_rd_atomic = 1;
        verbs_check(ibv_modify_qp(qp.get(), &attr,
                                  IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                                      IBV_QP_RNR_RETRY | IBV_QP_MAX_QP_RD_ATOMIC),
                    "QP RTS");
    }

    uint64_t fill(ibv_send_wr& wr, const RdmaWriteOp& op) {
        if (!op.bytes && op.imm_data && ImmTag::decode(*op.imm_data).kind == ImmTag::RETIRE_FENCE) {
            wr.num_sge = 0;
            wr.sg_list = nullptr;
            return 0;
        }
        wr.num_sge = 1;
        wr.sg_list[0] = {op.local_addr, op.bytes, op.lkey};
        return op.bytes;
    }

    uint64_t fill(ibv_send_wr& wr, const RdmaScatterWrite& op) {
        if (op.sges.empty() || op.sges.size() > max_sge)
            throw std::invalid_argument("invalid SGE count");
        wr.num_sge = op.sges.size();
        uint64_t bytes = 0;
        for (size_t i = 0; i < op.sges.size(); ++i) {
            const auto& s = op.sges[i];
            if (!s.bytes || !s.addr || s.addr > UINT64_MAX - s.bytes)
                throw std::invalid_argument("invalid SGE");
            wr.sg_list[i] = {s.addr, s.bytes, s.lkey};
            bytes += s.bytes;
        }
        return bytes;
    }

    template <class Op> bool post(const Op* ops, size_t count) {
        std::lock_guard<std::mutex> lock(mutex);
        if (count > depth - outstanding) return false;
        for (size_t i = 0; i < count; ++i) {
            const auto& op = ops[i];
            auto& wr = writes[i];
            wr.wr_id = op.wr_id;
            wr.sg_list = &sges[i * max_sge];
            const auto bytes = fill(wr, op);
            if (wr.num_sge && (!bytes || bytes > UINT32_MAX || !wr.sg_list->addr ||
                               wr.sg_list->addr > UINT64_MAX - wr.sg_list->length ||
                               !op.remote_addr || op.remote_addr > UINT64_MAX - bytes)) {
                throw std::invalid_argument("invalid write range");
            }
            wr.opcode = op.imm_data ? IBV_WR_RDMA_WRITE_WITH_IMM : IBV_WR_RDMA_WRITE;
            wr.imm_data = htonl(op.imm_data.value_or(0));
            wr.send_flags = IBV_SEND_SIGNALED;
            if (wr.num_sge == 1 && bytes <= inline_threshold) wr.send_flags |= IBV_SEND_INLINE;
            wr.wr.rdma.remote_addr = op.remote_addr;
            wr.wr.rdma.rkey = op.rkey;
            wr.next = i + 1 < count ? &writes[i + 1] : nullptr;
        }
        ibv_send_wr* bad = nullptr;
        verbs_check(ibv_post_send(qp.get(), writes.data(), &bad), "ibv_post_send");
        outstanding += count;
        return true;
    }

    template <class T> size_t poll(T* out, size_t count, bool receive) {
        if (!out || !count) throw std::invalid_argument("invalid completion buffer");
        std::lock_guard<std::mutex> lock(mutex);
        int n = ibv_poll_cq(receive ? recv_cq.get() : send_cq.get(), std::min(count, depth),
                            completions.data());
        if (n < 0) throw std::runtime_error("ibv_poll_cq failed");
        for (int i = 0; i < n; ++i) {
            const auto& wc = completions[i];
            if (wc.status != IBV_WC_SUCCESS) {
                throw std::runtime_error("QP " + std::to_string(wc.qp_num) + " WR " +
                                         std::to_string(wc.wr_id) + ": " +
                                         ibv_wc_status_str(wc.status) + ", vendor error " +
                                         std::to_string(wc.vendor_err));
            }
            if (receive &&
                (!(wc.wc_flags & IBV_WC_WITH_IMM) || wc.opcode != IBV_WC_RECV_RDMA_WITH_IMM)) {
                throw std::runtime_error("expected RDMA write immediate");
            }
            if constexpr (std::is_same_v<T, uint64_t>)
                out[i] = wc.wr_id;
            else
                out[i] = ntohl(wc.imm_data);
        }
        if (receive) {
            posted -= n;
            while (posted <= refill)
                replenish();
        } else {
            outstanding -= n;
        }
        return n;
    }
};

} // namespace

struct RdmaPeer::State {
    std::shared_ptr<RdmaResources> device;
    std::vector<std::unique_ptr<RdmaLane>> lanes;
    bool connected = false;
    std::exception_ptr failed;
    template <class F> auto run(uint16_t id, F op) {
        if (failed) std::rethrow_exception(failed);
        auto& qp = lane(id);
        try {
            return op(qp);
        } catch (const std::runtime_error&) {
            failed = std::current_exception();
            throw;
        }
    }
    RdmaLane& lane(uint16_t id) {
        if (!connected) throw std::logic_error("RDMA peer is not connected");
        if (id >= lanes.size()) throw std::invalid_argument("unknown lane");
        return *lanes[id];
    }
};

RdmaPeer::RdmaPeer(const RdmaDevice& device, const EndpointConfig& config)
    : state_(std::make_unique<State>()) {
    config.validate();
    state_->device = device.resources_;
    for (uint32_t i = 0; i < config.qp_lanes_per_peer; ++i) {
        state_->lanes.push_back(std::make_unique<RdmaLane>(*state_->device, config, i));
    }
}

RdmaPeer::~RdmaPeer() = default;

std::vector<QpLaneInfo> RdmaPeer::local_lane_infos() const {
    std::vector<QpLaneInfo> result;
    for (const auto& lane : state_->lanes)
        result.push_back(lane->info);
    return result;
}

void RdmaPeer::connect(const std::vector<QpLaneInfo>& remote) {
    if (state_->connected || remote.size() != state_->lanes.size()) {
        throw std::invalid_argument("incompatible QP connection or lane count");
    }
    for (size_t i = 0; i < remote.size(); ++i)
        state_->lanes[i]->connect(*state_->device, remote[i]);
    state_->connected = true;
}

bool RdmaPeer::try_post_writes(uint16_t id, const RdmaWriteOp* ops, size_t n) {
    if (!ops || !n || n > send_depth) throw std::invalid_argument("invalid WR batch");
    return state_->run(id, [&](RdmaLane& lane) { return lane.post(ops, n); });
}

bool RdmaPeer::try_post_scatter_batch(uint16_t id, const RdmaScatterWrite* ops, size_t n) {
    if (!ops || !n || n > send_depth) throw std::invalid_argument("invalid scatter batch");
    return state_->run(id, [&](RdmaLane& lane) { return lane.post(ops, n); });
}

size_t RdmaPeer::poll_send_completions(uint16_t id, uint64_t* out, size_t n) {
    return state_->run(id, [&](RdmaLane& lane) { return lane.poll(out, n, false); });
}

size_t RdmaPeer::poll_recv_immediates(uint16_t id, uint32_t* out, size_t n) {
    return state_->run(id, [&](RdmaLane& lane) { return lane.poll(out, n, true); });
}

} // namespace hetmesh
