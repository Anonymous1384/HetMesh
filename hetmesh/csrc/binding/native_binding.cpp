#include "python_buffer.hpp"
#include <hetmesh/hetmesh.hpp>
#include "execution/progress.hpp"
#include "transport/ipc.hpp"

#include <pybind11/stl.h>

namespace py = pybind11;
using namespace hetmesh;
using namespace pybind11::literals;

namespace {
using Release = py::call_guard<py::gil_scoped_release>;

#define FIELD(type, field) def_readwrite(#field, &type::field)
#define VALUE(type, value_name) value(#value_name, type::value_name)

void bind_programs(py::module_& m) {
    py::class_<EndpointConfig>(m, "EndpointConfig")
        .def(py::init<>())
        .FIELD(EndpointConfig, device_id)
        .FIELD(EndpointConfig, staging_slot_bytes)
        .FIELD(EndpointConfig, send_pool_slots)
        .FIELD(EndpointConfig, recv_pool_slots)
        .FIELD(EndpointConfig, max_slots_per_peer)
        .FIELD(EndpointConfig, qp_lanes_per_peer)
        .FIELD(EndpointConfig, gid_index)
        .FIELD(EndpointConfig, mtu)
        .FIELD(EndpointConfig, inline_threshold)
        .FIELD(EndpointConfig, tile_bytes)
        .FIELD(EndpointConfig, wr_chunk_bytes)
        .FIELD(EndpointConfig, pipeline_depth)
        .def("validate", &EndpointConfig::validate);
    py::enum_<HmAllocationClass>(m, "AllocationClass")
        .value("APP_TENSOR", HM_ALLOC_APP_TENSOR)
        .value("DEVICE_STAGING", HM_ALLOC_DEVICE_STAGING)
        .value("PINNED_HOST", HM_ALLOC_PINNED_HOST);
    py::class_<RuntimeOptions>(m, "RuntimeOptions")
        .def(py::init<>())
        .FIELD(RuntimeOptions, hca)
        .FIELD(RuntimeOptions, port)
        .FIELD(RuntimeOptions, select_by_pci)
        .FIELD(RuntimeOptions, staging_class);
    py::enum_<AdmissionPolicy>(m, "AdmissionPolicy")
        .VALUE(AdmissionPolicy, UNCONSTRAINED)
        .VALUE(AdmissionPolicy, WINDOW)
        .VALUE(AdmissionPolicy, PHASE_BARRIER);
    py::class_<AdmissionConfig>(m, "AdmissionConfig")
        .def(py::init<>())
        .FIELD(AdmissionConfig, policy)
        .FIELD(AdmissionConfig, window_size)
        .def("validate", &AdmissionConfig::validate);
    py::enum_<HopKind>(m, "HopKind")
        .VALUE(HopKind, LOCAL_RELAY)
        .VALUE(HopKind, FABRIC_RDMA)
        .VALUE(HopKind, LOCAL_FANOUT)
        .VALUE(HopKind, CONVERT_PACK)
        .VALUE(HopKind, CONVERT_UNPACK);
    py::enum_<PrimitiveKind>(m, "PrimitiveKind")
        .VALUE(PrimitiveKind, REGISTERED_WRITE)
        .VALUE(PrimitiveKind, STAGED_TRANSFER)
        .VALUE(PrimitiveKind, TILED_TRANSFER);
    py::enum_<RegionKind>(m, "RegionKind")
        .VALUE(RegionKind, PAYLOAD)
        .VALUE(RegionKind, COMPANION_SCALE)
        .VALUE(RegionKind, MIRRORED_HBM);
    py::class_<RegionRequirement>(m, "RegionRequirement")
        .def(py::init<>())
        .FIELD(RegionRequirement, route_id)
        .FIELD(RegionRequirement, chunk_idx)
        .FIELD(RegionRequirement, kind)
        .FIELD(RegionRequirement, region_tag);
    py::class_<CopyRectSpec>(m, "CopyRectSpec")
        .def(py::init<>())
        .FIELD(CopyRectSpec, src_offset)
        .FIELD(CopyRectSpec, dst_offset)
        .FIELD(CopyRectSpec, width)
        .FIELD(CopyRectSpec, height)
        .FIELD(CopyRectSpec, src_pitch)
        .FIELD(CopyRectSpec, dst_pitch);
    py::class_<RegisteredWriteOp>(m, "RegisteredWriteOp")
        .def(py::init<>())
        .FIELD(RegisteredWriteOp, op_id)
        .FIELD(RegisteredWriteOp, peer_rank)
        .FIELD(RegisteredWriteOp, lane_id)
        .FIELD(RegisteredWriteOp, local_addr)
        .FIELD(RegisteredWriteOp, remote_addr)
        .FIELD(RegisteredWriteOp, remote_rkey)
        .FIELD(RegisteredWriteOp, byte_length)
        .FIELD(RegisteredWriteOp, completion_token)
        .FIELD(RegisteredWriteOp, phase)
        .FIELD(RegisteredWriteOp, edge_id);
    py::class_<StagedHopOp>(m, "StagedHopOp")
        .def(py::init<>())
        .FIELD(StagedHopOp, op_id)
        .FIELD(StagedHopOp, route_id)
        .FIELD(StagedHopOp, peer_rank)
        .FIELD(StagedHopOp, lane_id)
        .FIELD(StagedHopOp, hop_kind)
        .FIELD(StagedHopOp, total_bytes)
        .FIELD(StagedHopOp, chunk_bytes)
        .FIELD(StagedHopOp, chunk_count)
        .FIELD(StagedHopOp, fanout_readers)
        .FIELD(StagedHopOp, requires_scale)
        .FIELD(StagedHopOp, phase)
        .FIELD(StagedHopOp, edge_id)
        .FIELD(StagedHopOp, depends_on_op)
        .FIELD(StagedHopOp, required_regions);
    py::class_<TiledTransferOp>(m, "TiledTransferOp")
        .def(py::init<>())
        .FIELD(TiledTransferOp, op_id)
        .FIELD(TiledTransferOp, route_id)
        .FIELD(TiledTransferOp, peer_rank)
        .FIELD(TiledTransferOp, lane_id)
        .FIELD(TiledTransferOp, tile_bytes)
        .FIELD(TiledTransferOp, wr_chunk_bytes)
        .FIELD(TiledTransferOp, pipeline_depth)
        .FIELD(TiledTransferOp, tile_count)
        .FIELD(TiledTransferOp, rects)
        .FIELD(TiledTransferOp, phase)
        .FIELD(TiledTransferOp, edge_id)
        .FIELD(TiledTransferOp, required_regions);
    py::class_<TransferProgram>(m, "TransferProgram")
        .def(py::init<>())
        .FIELD(TransferProgram, group_id)
        .FIELD(TransferProgram, program_seq)
        .FIELD(TransferProgram, admission)
        .FIELD(TransferProgram, registered_writes)
        .FIELD(TransferProgram, staged_hops)
        .FIELD(TransferProgram, tiled_transfers)
        .def("validate", &TransferProgram::validate, py::arg("config") = EndpointConfig{},
             py::arg("bind_addresses") = false);
    py::enum_<Direction>(m, "Direction").VALUE(Direction, SEND).VALUE(Direction, RECEIVE);
    py::class_<BufferView>(m, "BufferView")
        .def(py::init<>())
        .def_property_readonly(
            "address", [](const BufferView& v) { return reinterpret_cast<uintptr_t>(v.data); })
        .def_readonly("bytes", &BufferView::bytes)
        .def_readonly("readonly", &BufferView::readonly)
        .def("slice", &binding::slice);
    m.def("from_dlpack", &binding::from_dlpack);
    m.def("buffer_view", &binding::view, py::arg("object"), py::arg("writable") = false);
    m.attr("tensor_buffer_view") = m.attr("buffer_view");
    py::class_<OpBinding>(m, "OpBinding")
        .def(py::init<>())
        .FIELD(OpBinding, direction)
        .FIELD(OpBinding, src)
        .FIELD(OpBinding, dst)
        .FIELD(OpBinding, scatter)
        .FIELD(OpBinding, mirrors)
        .FIELD(OpBinding, scales)
        .FIELD(OpBinding, source_scales)
        .FIELD(OpBinding, row_width)
        .FIELD(OpBinding, allocation)
        .def("set_adapter", [](OpBinding& b, const std::string& name) {
            HmTransformDesc t{};
            t.src_format = t.dst_format = "contiguous";
            if (name == "fp32_to_bf16" || name == "fp16_to_bf16") {
                t.src_dtype = name == "fp32_to_bf16" ? HM_DTYPE_FP32 : HM_DTYPE_FP16;
                t.dst_dtype = HM_DTYPE_BF16;
            } else if (name == "bf16_to_int8_per_row") {
                t.src_dtype = HM_DTYPE_BF16;
                t.dst_dtype = HM_DTYPE_INT8;
            } else {
                throw std::invalid_argument("unknown conversion adapter");
            }
            b.transform = t;
        });
    py::class_<RuntimeProgram>(m, "RuntimeProgram")
        .def(py::init<>())
        .FIELD(RuntimeProgram, program)
        .FIELD(RuntimeProgram, bindings)
        .FIELD(RuntimeProgram, grant_lead);
}

Deadline deadline(int timeout) {
    if (timeout <= 0) throw std::invalid_argument("expected a positive timeout");
    return std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout);
}

py::bytes binary(const Bytes& data) {
    return {reinterpret_cast<const char*>(data.data()), data.size()};
}
Bytes unpack(py::bytes data) {
    std::string s = data;
    return {s.begin(), s.end()};
}

struct PythonStore final : BootstrapStore {
    void set(const std::string& key, const Bytes& data) override {
        py::gil_scoped_acquire gil;
        py::get_override(static_cast<const BootstrapStore*>(this), "set")(key, binary(data));
    }
    Bytes get(const std::string& key, Deadline end) override {
        py::gil_scoped_acquire gil;
        return unpack(py::get_override(static_cast<const BootstrapStore*>(this),
                                       "get")(key, remaining_ms(end)));
    }
    void wait(const std::vector<std::string>& keys, Deadline end) override {
        py::gil_scoped_acquire gil;
        py::get_override(static_cast<const BootstrapStore*>(this), "wait")(keys, remaining_ms(end));
    }
};

void bind_bootstrap(py::module_& m) {
    py::class_<EndpointDescriptor>(m, "EndpointDescriptor")
        .def(py::init<>())
        .FIELD(EndpointDescriptor, endpoint_id)
        .FIELD(EndpointDescriptor, incarnation)
        .FIELD(EndpointDescriptor, control_host)
        .FIELD(EndpointDescriptor, control_port)
        .FIELD(EndpointDescriptor, device_id)
        .FIELD(EndpointDescriptor, pci_bdf)
        .FIELD(EndpointDescriptor, backend_name)
        .FIELD(EndpointDescriptor, compat_hash)
        .def("encode", [](const EndpointDescriptor& d) { return binary(encode(d)); })
        .def_static("decode", [](py::bytes data) { return decode_endpoint(unpack(data)); });
    py::class_<ChannelRoute>(m, "ChannelRoute")
        .def(py::init<PeerHandle, uint16_t, uint64_t, uint16_t, uint64_t>())
        .def_readonly("peer", &ChannelRoute::peer)
        .def_readonly("local_id", &ChannelRoute::local_id)
        .def_readonly("remote_id", &ChannelRoute::remote_id)
        .def_readonly("local_epoch", &ChannelRoute::local_epoch)
        .def_readonly("remote_epoch", &ChannelRoute::remote_epoch);
    py::class_<GroupSpec>(m, "GroupSpec")
        .def(py::init<std::string, uint32_t, uint32_t>(), "namespace_id"_a, "rank"_a, "size"_a)
        .FIELD(GroupSpec, namespace_id)
        .FIELD(GroupSpec, rank)
        .FIELD(GroupSpec, size);
    m.attr("BootstrapRound") = m.attr("GroupSpec");
    py::class_<BootstrapStore, PythonStore>(m, "BootstrapStore").def(py::init<>());
    py::class_<Rendezvous>(m, "Rendezvous")
        .def(
            "all_gather",
            [](Rendezvous& rv, const GroupSpec& spec, py::bytes local, int ms) {
                auto value = unpack(local);
                std::vector<Bytes> result;
                {
                    py::gil_scoped_release release;
                    result = rv.all_gather(spec, value, deadline(ms));
                }
                py::list out;
                for (auto& b : result)
                    out.append(binary(b));
                return out;
            },
            "spec"_a, "local"_a, "timeout_ms"_a = 10000);
    py::class_<StoreRendezvous, Rendezvous>(m, "StoreRendezvous")
        .def(py::init<BootstrapStore&>(), py::keep_alive<1, 2>());
    py::class_<TcpRendezvous, Rendezvous>(m, "TcpRendezvous")
        .def(py::init<std::string, uint16_t, bool>(), "host"_a, "port"_a, "coordinator"_a = false,
             Release())
        .def("bound_port", &TcpRendezvous::bound_port)
        .def(
            "serve",
            [](TcpRendezvous& rv, const std::string& name, uint32_t size, int ms) {
                rv.serve(name, size, deadline(ms));
            },
            "namespace_id"_a, "size"_a, "timeout_ms"_a = 10000, Release());
    py::class_<CallbackRendezvous, Rendezvous>(m, "CallbackRendezvous")
        .def(py::init([](py::function fn) {
            return CallbackRendezvous([fn = std::move(fn)](const BootstrapRound& round,
                                                           const Bytes& local, Deadline end) {
                py::gil_scoped_acquire gil;
                std::vector<Bytes> result;
                for (auto item : fn(round, binary(local), remaining_ms(end)))
                    result.push_back(unpack(py::cast<py::bytes>(item)));
                return result;
            });
        }));
}

template <class T> void bind_p2p(py::class_<T, std::shared_ptr<T>>& cls) {
    for (bool tx : {true, false}) {
        auto post = [tx](T& obj, [[maybe_unused]] int rank, py::object buffer, uint64_t tag) {
            auto v = binding::view(buffer, !tx);
            py::gil_scoped_release release;
            if constexpr (std::is_same_v<T, CommGroup>)
                return tx ? obj.isend(rank, v, v.owner, tag) : obj.irecv(rank, v, v.owner, tag);
            else
                return tx ? obj.isend(v, v.owner, tag) : obj.irecv(v, v.owner, tag);
        };
        if constexpr (std::is_same_v<T, CommGroup>) {
            cls.def(tx ? "isend" : "irecv", post, "peer_rank"_a, "buffer"_a, "tag"_a = 0);
            cls.def(
                tx ? "send" : "recv",
                [post](T& obj, int rank, py::object buf, uint64_t tag, int ms) {
                    auto w = post(obj, rank, buf, tag);
                    py::gil_scoped_release release;
                    w.wait(ms);
                },
                "peer_rank"_a, "buffer"_a, "tag"_a = 0, "timeout_ms"_a = 30000);
        } else {
            cls.def(
                tx ? "isend" : "irecv",
                [post](T& obj, py::object buf, uint64_t tag) { return post(obj, 0, buf, tag); },
                "buffer"_a, "tag"_a = 0);
            cls.def(
                tx ? "send" : "recv",
                [post](T& obj, py::object buf, uint64_t tag, int ms) {
                    auto w = post(obj, 0, buf, tag);
                    py::gil_scoped_release release;
                    w.wait(ms);
                },
                "buffer"_a, "tag"_a = 0, "timeout_ms"_a = 30000);
        }
    }
}

void bind_runtime(py::module_& m) {
    py::class_<Work>(m, "Work", py::dynamic_attr())
        .def("wait", &Work::wait, "timeout_ms"_a = 30000, Release())
        .def("is_completed", &Work::is_completed, Release())
        .def("exception", [](const Work& work) -> py::object {
            std::exception_ptr error;
            {
                py::gil_scoped_release release;
                error = work.exception();
            }
            if (!error) return py::none();
            try {
                std::rethrow_exception(error);
            } catch (const std::exception& e) {
                return py::module_::import("builtins").attr("RuntimeError")(e.what());
            }
        });
    py::enum_<RegionAccess>(m, "RegionAccess")
        .VALUE(RegionAccess, READ_ONLY)
        .VALUE(RegionAccess, REMOTE_WRITE);
    py::class_<ExportedRegion>(m, "ExportedRegion")
        .def_property_readonly("bytes", &ExportedRegion::bytes)
        .def_property_readonly("generation", &ExportedRegion::generation)
        .def_property_readonly("access", &ExportedRegion::access)
        .def("valid", &ExportedRegion::valid);
    auto session = py::class_<PeerSession, std::shared_ptr<PeerSession>>(m, "PeerSession");
    bind_p2p(session);
    session.def("route", &PeerSession::route)
        .def(
            "export_region",
            [](PeerSession& s, py::object obj, RegionAccess access) {
                auto v = binding::view(obj, access == RegionAccess::REMOTE_WRITE);
                return s.export_region(v, access, v.owner);
            },
            "buffer"_a, "access"_a = RegionAccess::REMOTE_WRITE)
        .def("prepare_write",
             py::overload_cast<const ExportedRegion&, uint64_t, size_t, size_t, int>(
                 &PeerSession::prepare_write),
             "region"_a, "generation"_a, "offset"_a, "length"_a, "timeout_ms"_a = 10000, Release())
        .def(
            "prepare_write",
            [](PeerSession& s, py::object obj, int ms) {
                auto v = binding::view(obj);
                py::gil_scoped_release release;
                s.prepare_write(v, v.owner, ms);
            },
            "source"_a, "timeout_ms"_a = 10000)
        .def("execute", &PeerSession::execute, "step"_a, "timeout_ms"_a = 30000, Release())
        .def("close", &PeerSession::close, "timeout_ms"_a = 5000, Release());
    py::class_<BackendLibrary>(m, "BackendLibrary")
        .def(py::init<const std::string&>(), Release())
        .def_property_readonly("name", [](const BackendLibrary& b) { return b->backend_name; });
    py::class_<IpcTransport>(m, "IpcTransport")
        .def(
            "copy_d2d_async",
            [](IpcTransport& ipc, BufferView dst, BufferView src, size_t bytes, uintptr_t stream) {
                if (!bytes || bytes > dst.bytes || bytes > src.bytes || !stream || dst.readonly)
                    throw std::invalid_argument("invalid IPC copy");
                return reinterpret_cast<uintptr_t>(ipc.copy_d2d_async(
                    dst.data, src.data, bytes, reinterpret_cast<HmStream>(stream)));
            },
            Release())
        .def(
            "wait_event",
            [](IpcTransport& ipc, uintptr_t e) { ipc.wait_event(reinterpret_cast<HmEvent>(e)); },
            Release())
        .def(
            "destroy_event",
            [](IpcTransport& ipc, uintptr_t e) { ipc.destroy_event(reinterpret_cast<HmEvent>(e)); },
            Release());

    m.def("configure_endpoint", &configure_endpoint, "options"_a, "config"_a, "plugin_path"_a = "",
          "control_host"_a = "");
    py::class_<TransferEndpoint, std::shared_ptr<TransferEndpoint>>(m, "TransferEndpoint")
        .def_static("get_or_create_default", &TransferEndpoint::get_or_create_default, Release())
        .def_static("create", &TransferEndpoint::create, "config"_a = EndpointConfig{})
        .def_static("acquire", py::overload_cast<>(&TransferEndpoint::acquire), Release())
        .def_static("acquire", py::overload_cast<EndpointConfig>(&TransferEndpoint::acquire),
                    Release())
        .def_static("acquire",
                    py::overload_cast<RuntimeOptions, EndpointConfig, std::string, std::string>(
                        &TransferEndpoint::acquire),
                    "options"_a, "config"_a, "plugin_path"_a = "", "control_host"_a = "", Release())
        .def("local_descriptor", &TransferEndpoint::local_descriptor, py::return_value_policy::copy,
             Release())
        .def(
            "connect",
            [](TransferEndpoint& ep, const EndpointDescriptor& d, int ms) {
                return ep.connect(d, deadline(ms));
            },
            "remote"_a, "timeout_ms"_a = 10000, Release())
        .def(
            "open_session",
            [](TransferEndpoint& ep, PeerHandle peer, const std::string& key, int ms) {
                return ep.open_session(peer, key, deadline(ms));
            },
            "peer"_a, "key"_a, "timeout_ms"_a = 10000, Release())
        .def(
            "create_group",
            [](TransferEndpoint& ep, Rendezvous& rv, const GroupSpec& spec, int ms, bool eager) {
                return ep.create_group(rv, spec, deadline(ms), eager);
            },
            "rendezvous"_a, "spec"_a, "timeout_ms"_a = 10000, "eager_connect"_a = true, Release())
        .def("peer_connection_count", &TransferEndpoint::peer_connection_count)
        .def("activated", &TransferEndpoint::activated)
        .def("has_staging", &TransferEndpoint::has_staging)
        .def(
            "connect_peer",
            [](TransferEndpoint& ep, std::string id, uint64_t incarnation, uint64_t compatibility) {
                return ep.connect_peer({std::move(id), incarnation, compatibility});
            },
            Release())
        .def_property_readonly("config", [](const TransferEndpoint& ep) { return ep.config(); })
        .def("peer_count", &TransferEndpoint::peer_count)
        .def("create_group",
             py::overload_cast<std::vector<PeerHandle>>(&TransferEndpoint::create_group), Release())
        .def("create_group",
             py::overload_cast<std::vector<ChannelRoute>>(&TransferEndpoint::create_group),
             Release())
        .def(
            "ipc", [](TransferEndpoint& ep) -> IpcTransport& { return ep.pipeline().ipc(); },
            py::return_value_policy::reference_internal)
        .def(
            "export_ipc",
            [](TransferEndpoint& ep, PeerHandle peer, uint64_t group, uint64_t seq,
               BufferView buffer) {
                ep.pipeline().export_ipc(peer, ep.channel_route(peer, group).remote_id, seq,
                                         buffer);
            },
            Release())
        .def(
            "import_ipc",
            [](TransferEndpoint& ep, PeerHandle peer, uint64_t group, uint64_t seq, int ms) {
                return ep.pipeline().import_ipc(peer, ep.channel_route(peer, group).local_id, seq,
                                                ms);
            },
            py::keep_alive<0, 1>(), Release());
    py::class_<RuntimeContext>(m, "RuntimeContext")
        .def(py::init<>())
        .def("add_device", &RuntimeContext::add_device, py::arg("backend"), py::arg("config"),
             py::arg("options") = RuntimeOptions{}, Release())
        .def("endpoint", &RuntimeContext::endpoint);
    auto group = py::class_<CommGroup, std::shared_ptr<CommGroup>>(m, "CommGroup");
    bind_p2p(group);
    group.def("route", &CommGroup::route)
        .def("barrier", &CommGroup::barrier, py::arg("timeout_ms") = 30000, Release())
        .def_property_readonly("group_id", &CommGroup::group_id)
        .def_property_readonly("group_uid", &CommGroup::group_uid)
        .def("close", &CommGroup::close, py::arg("timeout_ms") = 5000, Release())
        .def("peer_handle", &CommGroup::peer_handle)
        .def("prepare", &CommGroup::prepare, py::arg("program"), py::arg("timeout_ms") = 10000,
             Release())
        .def("prepare_stages", &CommGroup::prepare_stages, py::arg("stages"),
             py::arg("timeout_ms") = 10000, Release())
        .def("execute_stage", &CommGroup::execute_stage, py::arg("index"), py::arg("step"),
             py::arg("timeout_ms") = 10000, Release())
        .def("execute", &CommGroup::execute, py::arg("step"), py::arg("timeout_ms") = 10000,
             Release());
}
} // namespace

PYBIND11_MODULE(_hetmesh_native, m) {
    bind_programs(m);
    bind_bootstrap(m);
    bind_runtime(m);
}
