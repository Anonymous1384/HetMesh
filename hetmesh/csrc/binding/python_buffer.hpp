#pragma once

#include <hetmesh/program.hpp>
#include <pybind11/pybind11.h>

namespace hetmesh::binding {
namespace py = pybind11;

// DLPack capsule layouts. The producer owns the shape and data until release.
struct DLTensor {
    void* data;
    int32_t device_type, device_id, ndim;
    uint8_t code, bits;
    uint16_t lanes;
    int64_t* shape;
    int64_t* strides;
    uint64_t byte_offset;
};
struct ManagedTensor {
    DLTensor tensor;
    void* context;
    void (*deleter)(ManagedTensor*);
};

struct VersionedTensor {
    uint32_t major, minor;
    void* context;
    void (*deleter)(VersionedTensor*);
    uint64_t flags;
    DLTensor tensor;
};

template <class T> BufferView consume(py::object cap, T* managed, const char* used, bool readonly) {
    auto& t = managed->tensor;
    size_t bits = size_t(t.bits) * t.lanes;
    if (!t.data || !bits || bits % 8 || t.ndim < 0 || (t.ndim && !t.shape))
        throw py::value_error("expected byte-addressable DLPack storage");
    size_t count = 1;
    for (int i = t.ndim; i-- > 0;) {
        if (t.shape[i] <= 0 || size_t(t.shape[i]) > SIZE_MAX / count ||
            (t.strides && t.shape[i] != 1 && size_t(t.strides[i]) != count))
            throw py::value_error("expected a nonempty contiguous DLPack tensor");
        count *= t.shape[i];
    }
    auto addr = reinterpret_cast<uintptr_t>(t.data);
    if (t.byte_offset > UINTPTR_MAX - addr ||
        count > (UINTPTR_MAX - addr - t.byte_offset) / (bits / 8))
        throw py::value_error("DLPack address overflow");
    if (PyCapsule_SetName(cap.ptr(), used)) throw py::error_already_set();
    std::shared_ptr<void> owner(managed, [](T* m) {
        py::gil_scoped_acquire gil;
        if (m->deleter) m->deleter(m);
    });
    return {reinterpret_cast<void*>(addr + t.byte_offset), count * (bits / 8), std::move(owner),
            readonly, t.device_type != 1};
}

inline BufferView from_dlpack(py::object exporter) {
    auto cap = PyCapsule_CheckExact(exporter.ptr()) ? exporter : exporter.attr("__dlpack__")();
    if (PyCapsule_IsValid(cap.ptr(), "dltensor_versioned")) {
        auto* m =
            static_cast<VersionedTensor*>(PyCapsule_GetPointer(cap.ptr(), "dltensor_versioned"));
        if (m->major != 1) throw py::value_error("unsupported DLPack major version");
        return consume(cap, m, "used_dltensor_versioned", m->flags & 1);
    }
    auto* m = static_cast<ManagedTensor*>(PyCapsule_GetPointer(cap.ptr(), "dltensor"));
    if (!m) throw py::error_already_set();
    return consume(cap, m, "used_dltensor", false);
}

inline BufferView view(py::object object, bool writable = false) {
    BufferView result;
    if (py::isinstance<BufferView>(object)) {
        result = object.cast<BufferView>();
    } else if (PyObject_CheckBuffer(object.ptr())) {
        auto info =
            std::make_shared<py::buffer_info>(py::reinterpret_borrow<py::buffer>(object).request());
        if (!info->ptr || info->size <= 0 || !PyBuffer_IsContiguous(info->view(), 'C'))
            throw py::value_error("expected a nonempty C-contiguous buffer");
        auto* ptr = info->ptr;
        size_t bytes = info->view()->len;
        bool readonly = info->readonly;
        std::shared_ptr<void> owner(ptr, [info = std::move(info)](void*) mutable {
            py::gil_scoped_acquire gil;
            info.reset();
        });
        result = {ptr, bytes, std::move(owner), readonly};
    } else {
        result = from_dlpack(object);
    }
    if (writable && result.readonly) throw py::value_error("destination buffer is read-only");
    return result;
}

inline BufferView slice(BufferView v, size_t offset, size_t bytes) {
    if (!bytes || offset > v.bytes || bytes > v.bytes - offset)
        throw py::value_error("invalid buffer slice");
    v.data = static_cast<std::byte*>(v.data) + offset;
    v.bytes = bytes;
    return v;
}

} // namespace hetmesh::binding
