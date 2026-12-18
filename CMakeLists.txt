cmake_minimum_required(VERSION 3.16)
project(hetmesh LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(HETMESH_BUILD_TESTS "Build pure CPU C++ unit tests" OFF)
option(HETMESH_BUILD_RUNTIME "Build the verbs and IPC runtime" OFF)
option(HETMESH_BUILD_CUDA_BACKEND "Build the CUDA device backend" OFF)
option(HETMESH_BUILD_SUPA_BACKEND "Build the SUPA device backend" OFF)
set(HETMESH_SUPA_ROOT "" CACHE PATH "SUPA SDK prefix containing include and lib or lib64")

find_package(Threads REQUIRED)
set(HETMESH_WARNINGS -Wall -Wextra -Wpedantic -Werror)
add_library(hetmesh_common OBJECT
    hetmesh/csrc/core/memory/registration.cpp
    hetmesh/csrc/core/memory/staging.cpp
    hetmesh/csrc/core/execution/channel.cpp
    hetmesh/csrc/core/execution/p2p.cpp
    hetmesh/csrc/core/execution/program.cpp
    hetmesh/csrc/core/execution/protocol.cpp
    hetmesh/csrc/core/endpoint/peer_manager.cpp
    hetmesh/csrc/core/endpoint/peer_session.cpp
    hetmesh/csrc/core/transport/control.cpp
    hetmesh/csrc/core/transport/wire.cpp
    hetmesh/csrc/core/group/rendezvous.cpp
    hetmesh/csrc/core/group/comm_group.cpp
)
target_include_directories(hetmesh_common PRIVATE hetmesh/csrc/include hetmesh/csrc/core)
target_compile_options(hetmesh_common PRIVATE ${HETMESH_WARNINGS})
set_target_properties(hetmesh_common PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_library(hetmesh_protocol STATIC $<TARGET_OBJECTS:hetmesh_common> hetmesh/csrc/core/endpoint/endpoint.cpp)
target_include_directories(hetmesh_protocol PUBLIC hetmesh/csrc/include PRIVATE hetmesh/csrc/core)
target_compile_options(hetmesh_protocol PRIVATE ${HETMESH_WARNINGS})
target_link_libraries(hetmesh_protocol PUBLIC Threads::Threads)
set_target_properties(hetmesh_protocol PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(HETMESH_BUILD_RUNTIME)
    add_library(hetmesh_runtime SHARED
        hetmesh/csrc/core/device/backend.cpp
        $<TARGET_OBJECTS:hetmesh_common>
        hetmesh/csrc/core/endpoint/endpoint.cpp
        hetmesh/csrc/core/transport/rdma.cpp
        hetmesh/csrc/core/transport/ipc.cpp
        hetmesh/csrc/core/execution/prepare.cpp
        hetmesh/csrc/core/execution/progress.cpp
        hetmesh/csrc/core/execution/registered.cpp
        hetmesh/csrc/core/execution/rdma_transfer.cpp
        hetmesh/csrc/core/execution/staged.cpp
        hetmesh/csrc/core/execution/tiled.cpp
    )
    set_target_properties(hetmesh_runtime PROPERTIES OUTPUT_NAME hetmesh)
    install(TARGETS hetmesh_runtime LIBRARY DESTINATION hetmesh)
    target_compile_definitions(hetmesh_runtime PRIVATE HETMESH_HAS_RUNTIME)
    target_include_directories(hetmesh_runtime PUBLIC hetmesh/csrc/include PRIVATE hetmesh/csrc/core)
    target_compile_options(hetmesh_runtime PRIVATE ${HETMESH_WARNINGS})
    target_link_libraries(hetmesh_runtime PUBLIC ibverbs Threads::Threads
                                            PRIVATE ${CMAKE_DL_LIBS})
    target_link_options(hetmesh_runtime PRIVATE -Wl,--no-undefined)
endif()

if(HETMESH_BUILD_CUDA_BACKEND)
    enable_language(CUDA)
    add_library(hetmesh_backend_cuda MODULE hetmesh/csrc/backends/cuda/cuda_backend.cu)
    target_include_directories(hetmesh_backend_cuda PRIVATE hetmesh/csrc/include)
    set_target_properties(hetmesh_backend_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    find_library(HETMESH_CUDA_DRIVER cuda HINTS ${CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES}
                 PATH_SUFFIXES stubs)
    target_link_libraries(hetmesh_backend_cuda PRIVATE ${HETMESH_CUDA_DRIVER})
endif()

if(HETMESH_BUILD_SUPA_BACKEND)
    find_library(HETMESH_SUPA_RUNTIME supa-runtime
                 PATHS "${HETMESH_SUPA_ROOT}/lib" "${HETMESH_SUPA_ROOT}/lib64" NO_DEFAULT_PATH)
    if(NOT HETMESH_SUPA_RUNTIME OR NOT EXISTS "${HETMESH_SUPA_ROOT}/include/supa_runtime.h")
        message(FATAL_ERROR "Set HETMESH_SUPA_ROOT to a complete SUPA SDK")
    endif()
    add_library(hetmesh_backend_supa MODULE hetmesh/csrc/backends/supa/supa_backend.cpp)
    target_include_directories(hetmesh_backend_supa PRIVATE hetmesh/csrc/include)
    target_include_directories(hetmesh_backend_supa SYSTEM PRIVATE "${HETMESH_SUPA_ROOT}/include")
    target_compile_options(hetmesh_backend_supa PRIVATE ${HETMESH_WARNINGS})
    target_link_libraries(hetmesh_backend_supa PRIVATE ${HETMESH_SUPA_RUNTIME} Threads::Threads)
    target_link_options(hetmesh_backend_supa PRIVATE -Wl,--no-undefined)
endif()

if(HETMESH_BUILD_RUNTIME)
    add_library(HetMesh::hetmesh ALIAS hetmesh_runtime)
else()
    add_library(HetMesh::hetmesh ALIAS hetmesh_protocol)
endif()

if(HETMESH_BUILD_TESTS)
    enable_testing()
    function(hetmesh_test suite library)
        add_executable(test_${suite} tests/cpp/test_${suite}.cpp)
        target_include_directories(test_${suite} PRIVATE hetmesh/csrc/core)
        target_compile_options(test_${suite} PRIVATE ${HETMESH_WARNINGS})
        target_link_libraries(test_${suite} PRIVATE ${library})
        add_test(NAME ${suite} COMMAND test_${suite})
    endfunction()
    foreach(suite IN ITEMS credits pipeline admission memory completion channels)
        hetmesh_test(${suite} hetmesh_protocol)
    endforeach()
    hetmesh_test(bootstrap HetMesh::hetmesh)
    hetmesh_test(execution HetMesh::hetmesh)
    if(HETMESH_BUILD_RUNTIME)
        hetmesh_test(control hetmesh_runtime)
        hetmesh_test(runtime hetmesh_runtime)
    endif()
endif()

option(HETMESH_BUILD_NATIVE_EXTENSION "Build standalone Python bindings" OFF)
option(HETMESH_BUILD_TORCH_EXTENSION "Build the PyTorch distributed backend" OFF)
if(HETMESH_BUILD_NATIVE_EXTENSION OR HETMESH_BUILD_TORCH_EXTENSION)
    if(NOT HETMESH_BUILD_RUNTIME)
        message(FATAL_ERROR "Python extensions require HETMESH_BUILD_RUNTIME=ON")
    endif()
    find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)

    function(hetmesh_binding module source)
        Python3_add_library(${module} MODULE hetmesh/csrc/binding/${source})
        target_compile_options(${module} PRIVATE -Wall -Wextra -Werror -fvisibility=hidden)
        target_link_libraries(${module} PRIVATE hetmesh_runtime)
        set_target_properties(${module} PROPERTIES PREFIX "" BUILD_RPATH_USE_ORIGIN ON
                              BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
        install(TARGETS ${module} LIBRARY DESTINATION hetmesh)
    endfunction()

    hetmesh_binding(_hetmesh_native native_binding.cpp)
    target_include_directories(_hetmesh_native PRIVATE hetmesh/csrc/core)
    target_compile_options(_hetmesh_native PRIVATE -Wpedantic)
endif()

if(HETMESH_BUILD_TORCH_EXTENSION)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c [=[
import pathlib
import torch

print(pathlib.Path(torch.__file__).parent)
print(int(torch._C._GLIBCXX_USE_CXX11_ABI))
for key in ("COMPILER_TYPE", "STDLIB", "BUILD_ABI"):
    name = "PYBIND11_" + key
    if value := vars(torch._C).get("_" + name):
        print(f'{name}="{value}"')
]=]
        RESULT_VARIABLE torch_status OUTPUT_VARIABLE torch_info OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(NOT torch_status EQUAL 0)
        message(FATAL_ERROR "PyTorch is required in the selected Python environment")
    endif()
    string(REPLACE "\n" ";" torch_info "${torch_info}")
    list(GET torch_info 0 torch_root)
    list(GET torch_info 1 torch_abi)
    if(NOT EXISTS "${torch_root}/include/pybind11/pybind11.h")
        message(FATAL_ERROR "PyTorch's bundled pybind11 headers are missing from ${torch_root}/include")
    endif()
    foreach(target IN ITEMS hetmesh_common hetmesh_protocol hetmesh_runtime)
        target_compile_definitions(${target} PUBLIC _GLIBCXX_USE_CXX11_ABI=${torch_abi})
    endforeach()
    hetmesh_binding(_hetmesh_torch torch_binding.cpp)
    list(REMOVE_AT torch_info 0 1)
    # Sharing C++ types requires the same pybind11 internals in both modules.
    foreach(module IN ITEMS _hetmesh_native _hetmesh_torch)
        target_include_directories(${module} SYSTEM PRIVATE "${torch_root}/include")
        target_compile_definitions(${module} PRIVATE ${torch_info})
    endforeach()
    target_include_directories(_hetmesh_torch SYSTEM PRIVATE "${torch_root}/include/torch/csrc/api/include")
    foreach(component IN ITEMS torch torch_cpu torch_python c10)
        find_library(hetmesh_${component} NAMES ${component} PATHS "${torch_root}/lib" NO_DEFAULT_PATH)
        target_link_libraries(_hetmesh_torch PRIVATE "${hetmesh_${component}}")
    endforeach()
elseif(HETMESH_BUILD_NATIVE_EXTENSION)
    execute_process(COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
                    OUTPUT_VARIABLE pybind11_dir OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    find_package(pybind11 CONFIG REQUIRED HINTS "${pybind11_dir}")
    target_link_libraries(_hetmesh_native PRIVATE pybind11::headers)
endif()
