cmake_minimum_required(VERSION 3.24)
project(kvmesh VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(KVMESH_ENABLE_ASAN "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(KVMESH_ENABLE_TSAN "Enable ThreadSanitizer" OFF)
option(KVMESH_ENABLE_NATIVE "Enable native CPU optimizations (-O3 -mcpu=native / -march=native)" OFF)
option(KVMESH_ENABLE_UCX "Auto-detect and link OpenUCX (libucp) when available" ON)
option(KVMESH_ENABLE_IBVERBS "Auto-detect and link InfiniBand/RoCEv2 libibverbs when available" ON)
option(KVMESH_BUILD_TESTS "Build kvmesh unit and integration tests" ON)
option(KVMESH_WITH_INFERCORE "Build real two-process kvmesh <-> infercore disaggregated E2E demo & test" OFF)
set(KVMESH_INFERCORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../infercore" CACHE PATH "Path to sibling infercore checkout")

if(KVMESH_ENABLE_ASAN AND KVMESH_ENABLE_TSAN)
    message(FATAL_ERROR "Cannot enable both ASan and TSan simultaneously.")
endif()

find_package(Threads REQUIRED)

set(KVMESH_HAS_UCX 0)
if(KVMESH_ENABLE_UCX)
    find_path(UCX_INCLUDE_DIR ucp/api/ucp.h)
    find_library(UCX_LIBRARY ucp)
    if(UCX_INCLUDE_DIR AND UCX_LIBRARY)
        set(KVMESH_HAS_UCX 1)
        message(STATUS "kvmesh: OpenUCX detected (${UCX_LIBRARY}) -> KVMESH_HAS_UCX=1")
    endif()
endif()

set(KVMESH_HAS_IBVERBS 0)
if(KVMESH_ENABLE_IBVERBS)
    find_path(IBVERBS_INCLUDE_DIR infiniband/verbs.h)
    find_library(IBVERBS_LIBRARY ibverbs)
    if(IBVERBS_INCLUDE_DIR AND IBVERBS_LIBRARY)
        set(KVMESH_HAS_IBVERBS 1)
        message(STATUS "kvmesh: libibverbs detected (${IBVERBS_LIBRARY}) -> KVMESH_HAS_IBVERBS=1")
    endif()
endif()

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
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")
        check_cxx_compiler_flag("-march=native" COMPILER_SUPPORTS_MARCH_NATIVE)
        if(COMPILER_SUPPORTS_MARCH_NATIVE)
            target_compile_options(kvmesh_compile_opts INTERFACE -O3 -march=native)
        else()
            target_compile_options(kvmesh_compile_opts INTERFACE -O3)
        endif()
    else()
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
endif()

add_library(kvmesh_core STATIC
    src/transfer/wire_protocol.cpp
    src/transfer/kv_quant.cpp
    src/transfer/shm_transport.cpp
    src/transfer/tcp_transport.cpp
    src/transfer/rdma_transport.cpp
    src/transfer/pipelined_transfer.cpp
    src/router/prefix_router.cpp
    src/tiers/tiered_kv_store.cpp
    src/telemetry_sidecar/lineage_sidecar.cpp
    src/tuner/goodput_tuner.cpp
    src/sim/cluster_sim.cpp
    src/chaos/chaos_harness.cpp
)

target_compile_definitions(kvmesh_core
    PUBLIC
        KVMESH_HAS_UCX=${KVMESH_HAS_UCX}
        KVMESH_HAS_IBVERBS=${KVMESH_HAS_IBVERBS}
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

if(KVMESH_HAS_UCX)
    target_include_directories(kvmesh_core PRIVATE ${UCX_INCLUDE_DIR})
    target_link_libraries(kvmesh_core PUBLIC ${UCX_LIBRARY})
endif()

if(KVMESH_HAS_IBVERBS)
    target_include_directories(kvmesh_core PRIVATE ${IBVERBS_INCLUDE_DIR})
    target_link_libraries(kvmesh_core PUBLIC ${IBVERBS_LIBRARY})
endif()

if(KVMESH_BUILD_TESTS)
    enable_testing()

    add_executable(test_transport tests/test_transport.cpp)
    target_link_libraries(test_transport PRIVATE kvmesh_core)
    add_test(NAME test_transport COMMAND test_transport)

    add_executable(test_rdma_transport tests/test_rdma_transport.cpp)
    target_link_libraries(test_rdma_transport PRIVATE kvmesh_core)
    add_test(NAME test_rdma_transport COMMAND test_rdma_transport)

    add_executable(test_kv_quant tests/test_kv_quant.cpp)
    target_link_libraries(test_kv_quant PRIVATE kvmesh_core)
    add_test(NAME test_kv_quant COMMAND test_kv_quant)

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

add_executable(kvmesh_ext_bench benchmarks/kvmesh_ext_bench.cpp)
target_link_libraries(kvmesh_ext_bench PRIVATE kvmesh_core)
target_include_directories(kvmesh_ext_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

# Optional real two-process kvmesh <-> infercore disaggregated serving targets.
# kvmesh remains 100% standalone when KVMESH_WITH_INFERCORE=OFF or infercore is absent.
if(KVMESH_WITH_INFERCORE)
    if(EXISTS "${KVMESH_INFERCORE_DIR}/CMakeLists.txt")
        if(APPLE)
            enable_language(OBJCXX)
            set(CMAKE_OBJCXX_STANDARD 20)
            set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
        endif()
        set(INFERCORE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(INFERCORE_ENABLE_ASAN ${KVMESH_ENABLE_ASAN} CACHE BOOL "" FORCE)
        set(INFERCORE_ENABLE_TSAN ${KVMESH_ENABLE_TSAN} CACHE BOOL "" FORCE)
        set(INFERCORE_NATIVE_OPT ${KVMESH_ENABLE_NATIVE} CACHE BOOL "" FORCE)

        add_subdirectory("${KVMESH_INFERCORE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/infercore_ext" EXCLUDE_FROM_ALL)

        add_executable(kvmesh_e2e_disagg benchmarks/kvmesh_e2e_disagg.cpp)
        target_link_libraries(kvmesh_e2e_disagg PRIVATE kvmesh_core infercore_runtime)
        target_include_directories(kvmesh_e2e_disagg PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

        if(KVMESH_BUILD_TESTS)
            add_executable(test_e2e_disagg tests/test_e2e_disagg.cpp)
            target_link_libraries(test_e2e_disagg PRIVATE kvmesh_core infercore_runtime)
            target_include_directories(test_e2e_disagg PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
            add_test(NAME test_e2e_disagg COMMAND test_e2e_disagg)
        endif()
    else()
        message(WARNING "KVMESH_WITH_INFERCORE=ON but infercore was not found at ${KVMESH_INFERCORE_DIR}; skipping E2E targets.")
    endif()
endif()
