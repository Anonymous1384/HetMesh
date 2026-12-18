#pragma once

#include <hetmesh/endpoint.hpp>

namespace hetmesh {
struct DeviceFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void check_backend(HmStatus status, const char* operation);
} // namespace hetmesh
