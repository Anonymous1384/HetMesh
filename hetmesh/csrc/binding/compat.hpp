#pragma once

#include <torch/version.h>
#include <torch/csrc/distributed/c10d/Backend.hpp>
#include <torch/csrc/distributed/c10d/Work.hpp>

#if TORCH_VERSION_MAJOR > 2 || TORCH_VERSION_MINOR >= 9
#define HM_BACKEND_OVERRIDE override
#else
#define HM_BACKEND_OVERRIDE
#endif

namespace hetmesh::compat {
using Milliseconds = std::chrono::milliseconds;
using Request = c10::intrusive_ptr<c10d::Work>;

inline bool asynchronous(const c10d::BarrierOptions& options) {
#if TORCH_VERSION_MAJOR > 2 || TORCH_VERSION_MINOR >= 9
    return options.asyncOp;
#else
    (void)options;
    return true;
#endif
}

inline int timeout_ms(Milliseconds supplied, Milliseconds configured) {
    auto value = supplied.count() > 0 ? supplied.count() : configured.count();
    TORCH_CHECK(value > 0 && value <= INT32_MAX, "invalid HetMesh timeout");
    return static_cast<int>(value);
}
} // namespace hetmesh::compat
