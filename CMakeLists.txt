cmake_minimum_required(VERSION 3.24)
project(kvmesh VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(KVMESH_ENABLE_ASAN "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(KVMESH_ENABLE_TSAN "Enable ThreadSanitizer" OFF)
option(KVMESH_ENABLE_NATIVE "Enable native CPU optimizations (-O3 -mcpu=native)" OFF)
option(KVMESH_BUILD_TESTS "Build kvmesh unit and integration tests" ON)

if(KVMESH_ENABLE_ASAN AND KVMESH_ENABLE_TSAN)
    message(FATAL_ERROR "Cannot enable both ASan and TSan simultaneously.")
endif()

find_package(Threads REQUIRED)

add_library(kvmesh_compile_opts INTERFACE)
target_compile_options(kvmesh_compile_opts INTERFACE
    -Wall
    -Wextra
    -Wpedantic
    -Wshadow
    -Wconversion
    -Wno-sign-conversion
)

if(KVMESH_ENABLE_ASAN)
    target_compile_options(kvmesh_compile_opts INTERFACE
        -fsanitize=address,undefined
        -fno-omit-frame-pointer
        -g
    )
    target_link_options(kvmesh_compile_opts INTERFACE
        -fsanitize=address,undefined
    )
endif()

if(KVMESH_ENABLE_TSAN)
    target_compile_options(kvmesh_compile_opts INTERFACE
        -fsanitize=thread
        -fno-omit-frame-pointer
        -g
    )
    target_link_options(kvmesh_compile_opts INTERFACE
        -fsanitize=thread
    )
endif()

if(KVMESH_ENABLE_NATIVE)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-mcpu=native" COMPILER_SUPPORTS_MCPU_NATIVE)
    check_cxx_compiler_flag("-march=native" COMPILER_SUPPORTS_MARCH_NATIVE)
    if(COMPILER_SUPPORTS_MCPU_NATIVE)
        target_compile_options(kvmesh_compile_opts INTERFACE -O3 -mcpu=native)
    elseif(COMPILER_SUPPORTS_MARCH_NATIVE)
        target_compile_options(kvmesh_compile_opts INTERFACE -O3 -march=native)
    else()
        target_compile_options(kvmesh_compile_opts INTERFACE -O3)
    endif()
endif()

add_library(kvmesh_core STATIC
    src/transfer/wire_protocol.cpp
    src/transfer/shm_transport.cpp
    src/transfer/tcp_transport.cpp
    src/transfer/pipelined_transfer.cpp
    src/router/prefix_router.cpp
    src/tiers/tiered_kv_store.cpp
    src/telemetry_sidecar/lineage_sidecar.cpp
    src/tuner/goodput_tuner.cpp
    src/sim/cluster_sim.cpp
    src/chaos/chaos_harness.cpp
)

target_include_directories(kvmesh_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(kvmesh_core
    PUBLIC
        kvmesh_compile_opts
        Threads::Threads
)

if(KVMESH_BUILD_TESTS)
    enable_testing()

    add_executable(test_transport tests/test_transport.cpp)
    target_link_libraries(test_transport PRIVATE kvmesh_core)
    add_test(NAME test_transport COMMAND test_transport)

    add_executable(test_pipelined_transfer tests/test_pipelined_transfer.cpp)
    target_link_libraries(test_pipelined_transfer PRIVATE kvmesh_core)
    add_test(NAME test_pipelined_transfer COMMAND test_pipelined_transfer)

    add_executable(test_router tests/test_router.cpp)
    target_link_libraries(test_router PRIVATE kvmesh_core)
    add_test(NAME test_router COMMAND test_router)

    add_executable(test_tiered_store tests/test_tiered_store.cpp)
    target_link_libraries(test_tiered_store PRIVATE kvmesh_core)
    add_test(NAME test_tiered_store COMMAND test_tiered_store)

    add_executable(test_sidecar_tuner tests/test_sidecar_tuner.cpp)
    target_link_libraries(test_sidecar_tuner PRIVATE kvmesh_core)
    add_test(NAME test_sidecar_tuner COMMAND test_sidecar_tuner)

    add_executable(test_sim_chaos tests/test_sim_chaos.cpp)
    target_link_libraries(test_sim_chaos PRIVATE kvmesh_core)
    target_include_directories(test_sim_chaos PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    add_test(NAME test_sim_chaos COMMAND test_sim_chaos)
endif()

add_executable(kvmesh_bench benchmarks/kvmesh_bench.cpp)
target_link_libraries(kvmesh_bench PRIVATE kvmesh_core)
target_include_directories(kvmesh_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
