#include "compat.hpp"
#include "store_adapter.hpp"

#include <ATen/Parallel.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/chrono.h>
#include <hetmesh/hetmesh.hpp>

namespace py = pybind11;
using namespace hetmesh;
using namespace hetmesh::compat;

namespace {

BufferView tensor_buffer_view(const at::Tensor& tensor) {
    TORCH_CHECK(tensor.defined() && tensor.is_contiguous(), "expected a contiguous tensor");
    TORCH_CHECK(tensor.numel() > 0 && !tensor.is_meta(), "expected nonempty tensor storage");
    return {tensor.data_ptr(), tensor.nbytes(), std::make_shared<at::Tensor>(tensor), false,
            !tensor.is_cpu()};
}

template <class F> hetmesh::Work launch_work(F run) {
    auto result = std::make_shared<std::promise<void>>();
    at::launch([run = std::move(run), result] {
        try {
            run();
            result->set_value();
        } catch (...) {
            result->set_exception(std::current_exception());
        }
    });
    return hetmesh::Work(result->get_future());
}

using Batch = std::vector<hetmesh::Work>;
class RequestWork final : public c10d::Work {
    Batch requests_;
    Milliseconds timeout_;
    int source_;

public:
    RequestWork(Batch requests, Milliseconds timeout, int source = -1)
        : requests_(std::move(requests)), timeout_(timeout), source_(source) {}

    bool isCompleted() override {
        return std::all_of(requests_.begin(), requests_.end(),
                           [](auto& w) { return w.is_completed(); });
    }
    std::exception_ptr exception() const override {
        for (auto& w : requests_)
            if (auto e = w.exception()) return e;
        return {};
    }
    bool isSuccess() const override { return !exception(); }
    int sourceRank() const override { return source_; }
    bool wait(Milliseconds timeout = Milliseconds::zero()) override {
        auto end = std::chrono::steady_clock::now() + Milliseconds(timeout_ms(timeout, timeout_));
        for (auto& w : requests_) {
            auto left = std::chrono::ceil<Milliseconds>(end - std::chrono::steady_clock::now());
            w.wait(std::max<int64_t>(0, left.count()));
        }
        return true;
    }
};

struct Options final : c10d::Backend::Options {
    EndpointConfig config;
    RuntimeOptions runtime;
    std::string plugin_path;
    std::string control_host;
    bool eager_connect = true;
    Options() : c10d::Backend::Options("hetmesh") {}
};

using Tensors = std::vector<at::Tensor>;
using Nested = std::vector<Tensors>;
class BackendHetMesh final : public c10d::Backend {
    c10::intrusive_ptr<::Options> opts_;
    std::shared_ptr<TransferEndpoint> endpoint_;
    std::shared_ptr<CommGroup> group_;
    static thread_local std::map<const BackendHetMesh*, Batch> batches_;

    Request request(Tensors& tensors, int rank, int tag, bool tx) {
        TORCH_CHECK(tensors.size() == 1 && tag >= 0, "expected one tensor and a nonnegative tag");
        auto v = tensor_buffer_view(tensors.front());
        auto w = tx ? group_->isend(rank, v, v.owner, tag) : group_->irecv(rank, v, v.owner, tag);
        auto batch = batches_.find(this);
        if (batch != batches_.end()) batch->second.push_back(w);
        return c10::make_intrusive<RequestWork>(Batch{std::move(w)}, opts_->timeout,
                                                tx ? -1 : rank);
    }

public:
    BackendHetMesh(c10::intrusive_ptr<c10d::Store> store, int rank, int size, Milliseconds timeout,
                   c10::intrusive_ptr<::Options> options)
        : Backend(rank, size), opts_(std::move(options)) {
        TORCH_CHECK(rank >= 0 && rank < size, "invalid HetMesh process group");
        if (opts_) {
            endpoint_ = TransferEndpoint::acquire(opts_->runtime, opts_->config, opts_->plugin_path,
                                                  opts_->control_host);
        } else {
            opts_ = c10::make_intrusive<::Options>();
            endpoint_ = TransferEndpoint::acquire();
            opts_->config = endpoint_->config();
        }
        opts_->timeout = timeout;
        StoreAdapter adapter(std::move(store));
        StoreRendezvous rv(adapter);
        group_ = endpoint_->create_group(rv, {"hetmesh", uint32_t(rank), uint32_t(size)},
                                         std::chrono::steady_clock::now() + timeout,
                                         opts_->eager_connect);
    }

    auto comm_group() const { return group_; }
    auto endpoint() const { return endpoint_; }
    auto options() const { return opts_; }
    const std::string getBackendName() const override { return "hetmesh"; }
    bool supportsCoalescing() const HM_BACKEND_OVERRIDE { return true; }
    c10::intrusive_ptr<c10d::Backend::Options> getBackendOptions() HM_BACKEND_OVERRIDE {
        return opts_;
    }
    void setTimeout(Milliseconds timeout) HM_BACKEND_OVERRIDE { opts_->timeout = timeout; }

    Request send(Tensors& tensors, int rank, int tag) override {
        return request(tensors, rank, tag, true);
    }
    Request recv(Tensors& tensors, int rank, int tag) override {
        return request(tensors, rank, tag, false);
    }
    Request recvAnysource(Tensors&, int) override {
        TORCH_CHECK(false, "HetMesh receive requires an explicit source rank");
    }
    void startCoalescing() override {
        TORCH_CHECK(batches_.try_emplace(this).second, "nested HetMesh coalescing");
    }
    Request endCoalescing() override {
        auto batch = batches_.extract(this);
        TORCH_CHECK(!batch.empty(), "no active HetMesh coalescing");
        return c10::make_intrusive<RequestWork>(std::move(batch.mapped()), opts_->timeout);
    }
    Request barrier(const c10d::BarrierOptions& opts) override {
        auto run = [group = group_, ms = timeout_ms(opts.timeout, opts_->timeout)] {
            group->barrier(ms);
        };
        Batch batch;
        if (asynchronous(opts))
            batch.push_back(launch_work(run));
        else
            run();
        return c10::make_intrusive<RequestWork>(std::move(batch), opts_->timeout);
    }

#define UNSUPPORTED(op, ...)                                                                       \
    Request op(__VA_ARGS__) override {                                                             \
        TORCH_CHECK(false, "HetMesh does not implement " #op ". Use the intra-mesh backend.");     \
    }
    UNSUPPORTED(allreduce, Tensors&, const c10d::AllreduceOptions&)
    UNSUPPORTED(broadcast, Tensors&, const c10d::BroadcastOptions&)
    UNSUPPORTED(reduce, Tensors&, const c10d::ReduceOptions&)
    UNSUPPORTED(allgather, Nested&, Tensors&, const c10d::AllgatherOptions&)
    UNSUPPORTED(_allgather_base, at::Tensor&, at::Tensor&, const c10d::AllgatherOptions&)
    UNSUPPORTED(allgather_into_tensor_coalesced, Tensors&, Tensors&, const c10d::AllgatherOptions&)
    UNSUPPORTED(reduce_scatter, Tensors&, Nested&, const c10d::ReduceScatterOptions&)
    UNSUPPORTED(_reduce_scatter_base, at::Tensor&, at::Tensor&, const c10d::ReduceScatterOptions&)
    UNSUPPORTED(gather, Nested&, Tensors&, const c10d::GatherOptions&)
    UNSUPPORTED(scatter, Tensors&, Nested&, const c10d::ScatterOptions&)
    UNSUPPORTED(alltoall, Tensors&, Tensors&, const c10d::AllToAllOptions&)
    UNSUPPORTED(alltoall_base, at::Tensor&, at::Tensor&, std::vector<int64_t>&,
                std::vector<int64_t>&, const c10d::AllToAllOptions&)
#undef UNSUPPORTED
};
thread_local std::map<const BackendHetMesh*, Batch> BackendHetMesh::batches_;

} // namespace

PYBIND11_MODULE(_hetmesh_torch, m) {
    py::module_::import("torch.distributed");
    py::module_::import(py::str(m.attr("__name__")).cast<std::string>() == "_hetmesh_torch"
                            ? "_hetmesh_native"
                            : "hetmesh._hetmesh_native");
    py::class_<Options, c10::intrusive_ptr<Options>>(m, "Options")
        .def(py::init<>())
        .def_readwrite("config", &Options::config)
        .def_readwrite("runtime", &Options::runtime)
        .def_readwrite("plugin_path", &Options::plugin_path)
        .def_readwrite("control_host", &Options::control_host)
        .def_readwrite("eager_connect", &Options::eager_connect);
    py::class_<BackendHetMesh, c10d::Backend, c10::intrusive_ptr<BackendHetMesh>>(m,
                                                                                  "BackendHetMesh")
        .def("comm_group", &BackendHetMesh::comm_group)
        .def("endpoint", &BackendHetMesh::endpoint)
        .def("options", &BackendHetMesh::options);
    m.attr("BackendHetMesh").attr("Options") = m.attr("Options");
    m.def(
        "create_backend",
        [](c10::intrusive_ptr<c10d::Store> store, int rank, int size, Milliseconds timeout,
           c10::intrusive_ptr<Options> options) {
            return c10::make_intrusive<BackendHetMesh>(std::move(store), rank, size, timeout,
                                                       std::move(options));
        },
        py::arg("store"), py::arg("rank"), py::arg("world_size"), py::arg("timeout"),
        py::arg("options") = nullptr, py::call_guard<py::gil_scoped_release>());
    m.def("tensor_buffer_view", &tensor_buffer_view);
    m.def("tensor_region_view",
          [](const at::Tensor& tensor, size_t index, size_t bytes, size_t pitch) {
              auto v = tensor_buffer_view(tensor);
              auto base = reinterpret_cast<uintptr_t>(v.data);
              TORCH_CHECK(bytes && pitch >= bytes && !(v.bytes % bytes) &&
                              index < v.bytes / bytes && base <= UINTPTR_MAX - bytes &&
                              index <= (UINTPTR_MAX - base - bytes) / pitch,
                          "invalid tensor region");
              v.data = reinterpret_cast<void*>(base + index * pitch);
              v.bytes = bytes;
              return v;
          });
    m.def(
        "execute_async",
        [](std::shared_ptr<CommGroup> group, uint64_t step, int ms) {
            return launch_work([group = std::move(group), step, ms] { group->execute(step, ms); });
        },
        py::arg("group"), py::arg("step"), py::arg("timeout_ms") = 30000,
        py::call_guard<py::gil_scoped_release>());
}
