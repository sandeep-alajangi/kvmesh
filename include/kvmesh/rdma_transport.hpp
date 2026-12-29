#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "kvmesh/kv_transport.hpp"
#include "kvmesh/wire_protocol.hpp"

#ifndef KVMESH_HAS_UCX
#define KVMESH_HAS_UCX 0
#endif

#ifndef KVMESH_HAS_IBVERBS
#define KVMESH_HAS_IBVERBS 0
#endif

namespace kvmesh {

// ============================================================================
// RDMA / UCX Verbs Types & Control-Plane Remote Descriptor
// ============================================================================
enum class RdmaBackendKind : uint8_t {
  kLoopbackEmulation = 0,  // POSIX SHM/mmap Verbs loopback emulation (zero InfiniBand NIC needed)
  kLibIbverbs = 1,         // Native InfiniBand / RoCEv2 libibverbs (KVMESH_HAS_IBVERBS=1)
  kUcxUcp = 2,             // Native OpenUCX UCP one-sided PUT/GET (KVMESH_HAS_UCX=1)
};

std::string_view to_string(RdmaBackendKind kind) noexcept;

enum RdmaAccessFlags : uint32_t {
  kRdmaAccessNone = 0u,
  kRdmaAccessLocalWrite = 1u << 0,
  kRdmaAccessRemoteWrite = 1u << 1,
  kRdmaAccessRemoteRead = 1u << 2,
  kRdmaAccessRemoteAtomic = 1u << 3,
  kRdmaAccessDefault = kRdmaAccessLocalWrite | kRdmaAccessRemoteWrite | kRdmaAccessRemoteRead,
};

struct RdmaMemoryRegion {
  MemoryRegionHandle handle{};
  uint32_t lkey = 0;
  uint32_t rkey = 0;
  uint32_t access_flags = kRdmaAccessNone;
  uint64_t remote_addr = 0;
  void* native_mr = nullptr;  // ibv_mr* or ucp_mem_h when native hardware backend is active
};

// 48-byte binary descriptor exchanged over the control plane (e.g., TCP or
// MessageType::kRdmaRkeyExchange) to establish one-sided RDMA WRITE/READ access.
inline constexpr size_t kRdmaDescriptorBytes = 48u;

struct RdmaRemoteDescriptor {
  uint64_t remote_addr = 0;
  uint64_t region_id = 0;
  uint64_t size_bytes = 0;
  uint32_t rkey = 0;
  uint32_t access_flags = 0;
  uint32_t qp_num = 0;
  uint32_t slot_count = 0;
  uint32_t slot_capacity = 0;
  uint32_t reserved = 0;
};

WireStatus encode_rdma_descriptor(std::span<uint8_t> dst,
                                  const RdmaRemoteDescriptor& desc) noexcept;
WireStatus decode_rdma_descriptor(std::span<const uint8_t> src,
                                  RdmaRemoteDescriptor& out_desc) noexcept;

enum class RdmaOpcode : uint8_t {
  kRdmaWrite = 0,
  kRdmaWriteWithImm = 1,
  kRdmaRead = 2,
};

enum class RdmaWcStatus : uint8_t {
  kSuccess = 0,
  kLocLenErr,
  kLocProtErr,
  kRemAccessErr,
  kRemOpErr,
  kWrFlushErr,
  kInvalidMr,
};

std::string_view to_string(RdmaWcStatus status) noexcept;

struct RdmaWorkRequest {
  uint64_t wr_id = 0;
  RdmaOpcode opcode = RdmaOpcode::kRdmaWrite;
  void* local_addr = nullptr;
  uint32_t lkey = 0;
  uint64_t remote_addr = 0;
  uint32_t rkey = 0;
  size_t length = 0;
  uint32_t imm_data = 0;
  bool signaled = true;
};

struct RdmaWorkCompletion {
  uint64_t wr_id = 0;
  RdmaOpcode opcode = RdmaOpcode::kRdmaWrite;
  RdmaWcStatus status = RdmaWcStatus::kSuccess;
  size_t byte_len = 0;
  uint32_t imm_data = 0;
  bool has_imm = false;
};

struct RdmaTransportConfig {
  std::string channel_name;  // POSIX SHM name (starts with '/', <= 30 chars on macOS)
  RdmaBackendKind preferred_backend = RdmaBackendKind::kUcxUcp;
  std::string ib_device_name;  // Optional HCA device name (e.g. "mlx5_0")
  uint32_t slot_count = 16;    // Power of 2 >= 2
  uint32_t slot_capacity = 2u * 1024u * 1024u;  // Bytes per slot (64B aligned)
  uint32_t cq_depth = 256;     // Power of 2 >= 16
  uint32_t remote_access_flags = kRdmaAccessDefault;
  bool verify_crc = true;
  bool require_explicit_rkey_exchange = false;  // If true, sender must call connect_remote_descriptor()
};

struct RdmaStatsSnapshot {
  uint64_t mr_registrations = 0;
  uint64_t mr_deregistrations = 0;
  uint64_t rdma_writes_posted = 0;
  uint64_t rdma_write_imm_posted = 0;
  uint64_t rdma_reads_posted = 0;
  uint64_t cq_completions = 0;
  uint64_t protection_errors = 0;
  uint64_t bounds_errors = 0;
  uint64_t rkey_exchanges = 0;
};

// ============================================================================
// UcxRdmaTransport — RDMA / UCX IKvTransport Backend
// ============================================================================
// Implements IKvTransport with real RDMA Verbs / OpenUCX one-sided PUT/GET
// semantics:
//   - Compile-time detection of libucp (KVMESH_HAS_UCX) and libibverbs
//     (KVMESH_HAS_IBVERBS) for InfiniBand / RoCEv2 clusters.
//   - Faithful POSIX-SHM/mmap Verbs loopback emulation fallback when no
//     physical InfiniBand/RoCEv2 NIC is present, enforcing identical MR
//     registration, lkey/rkey validation, access-flag checks, bounds checks,
//     one-sided RDMA_WRITE / RDMA_WRITE_WITH_IMM / RDMA_READ, and CQ polling.
//   - PipelinedTransferEngine works over UcxRdmaTransport with zero changes.
class UcxRdmaTransport final : public IKvTransport {
 public:
  static bool has_native_ucx() noexcept { return KVMESH_HAS_UCX != 0; }
  static bool has_native_ibverbs() noexcept { return KVMESH_HAS_IBVERBS != 0; }

  static std::unique_ptr<UcxRdmaTransport> create(const RdmaTransportConfig& cfg,
                                                  TransportStatus* out_status = nullptr);
  static std::unique_ptr<UcxRdmaTransport> attach(const std::string& channel_name,
                                                  bool verify_crc = true,
                                                  bool require_explicit_rkey_exchange = false,
                                                  TransportStatus* out_status = nullptr);

  ~UcxRdmaTransport() override;
  UcxRdmaTransport(const UcxRdmaTransport&) = delete;
  UcxRdmaTransport& operator=(const UcxRdmaTransport&) = delete;

  // --- RDMA Verbs / UCX Management API ---
  [[nodiscard]] RdmaBackendKind active_backend() const noexcept { return active_backend_; }
  [[nodiscard]] const std::string& channel_name() const noexcept { return channel_name_; }
  [[nodiscard]] uint32_t slot_count() const noexcept { return slot_count_; }
  [[nodiscard]] uint32_t slot_capacity() const noexcept { return slot_capacity_; }
  [[nodiscard]] size_t max_kv_payload_bytes() const noexcept;

  RdmaMemoryRegion register_rdma_mr(void* ptr, size_t size_bytes,
                                    uint32_t access_flags = kRdmaAccessDefault);
  bool deregister_rdma_mr(uint64_t region_id);

  // Control-plane rkey exchange (mirrors ibv_modify_qp RTR/RTS + ucp_rkey_pack/unpack).
  [[nodiscard]] RdmaRemoteDescriptor export_recv_ring_descriptor() const noexcept;
  TransportStatus connect_remote_descriptor(const RdmaRemoteDescriptor& desc) noexcept;
  [[nodiscard]] bool is_remote_connected() const noexcept {
    return remote_connected_.load(std::memory_order_acquire);
  }

  // Direct one-sided RDMA Verbs operations with full lkey/rkey/bounds/access checks.
  TransportStatus post_rdma_write(const RdmaWorkRequest& wr);
  TransportStatus post_rdma_read(const RdmaWorkRequest& wr);

  // Zero-copy KV send directly from a caller-registered local MR via one-sided RDMA WRITE.
  TransportStatus send_registered_chunk(const RdmaMemoryRegion& local_mr,
                                        size_t byte_offset,
                                        const KvLayerChunkHeader& meta,
                                        std::chrono::milliseconds timeout);

  // Poll Send / Receive Completion Queues.
  size_t poll_send_cq(std::span<RdmaWorkCompletion> out_wcs) noexcept;
  size_t poll_recv_cq(std::span<RdmaWorkCompletion> out_wcs) noexcept;

  [[nodiscard]] RdmaStatsSnapshot rdma_stats() const noexcept;

  // --- IKvTransport Interface ---
  MemoryRegionHandle register_memory_region(void* ptr, size_t size_bytes) override;
  TransportStatus send_chunk(const KvLayerChunkHeader& meta,
                             std::span<const uint8_t> kv_payload,
                             std::chrono::milliseconds timeout) override;
  TransportStatus recv_chunk(KvChunkPacket& out_packet,
                             std::chrono::milliseconds timeout) override;
  TransportStatsSnapshot stats() const noexcept override;
  std::string_view name() const noexcept override;
  void close() noexcept override;

  // Exposed for fault-injection testing (simulating remote memory corruption).
  std::span<uint8_t> raw_slot_bytes_for_testing(uint32_t slot_index) noexcept;

 private:
  struct RdmaControlBlock;
  struct NativeContext;

  UcxRdmaTransport() = default;
  bool init_native_backend_if_available(const RdmaTransportConfig& cfg);
  void teardown_native_backend() noexcept;
  void init_internal_staging_mrs();

  bool validate_local_mr_locked(const void* addr, size_t len, uint32_t lkey,
                                uint32_t required_access, RdmaWcStatus& err_out) const noexcept;
  bool validate_remote_access(uint64_t remote_addr, size_t len, uint32_t rkey,
                              uint32_t required_access, size_t& out_offset,
                              RdmaWcStatus& err_out) const noexcept;
  bool find_registered_mr_for_span(const void* ptr, size_t len, uint32_t& out_lkey) const;

  void push_send_wc(const RdmaWorkCompletion& wc);
  void push_remote_imm_wc(uint64_t wr_id, size_t byte_len, uint32_t imm_data) noexcept;

  uint8_t* slot_ptr(uint64_t seq) noexcept;
  const uint8_t* slot_ptr(uint64_t seq) const noexcept;
  uint64_t slot_remote_addr(uint64_t seq) const noexcept;

  RdmaBackendKind active_backend_ = RdmaBackendKind::kLoopbackEmulation;
  std::string channel_name_;
  int fd_ = -1;
  bool is_owner_ = false;
  bool verify_crc_ = true;
  void* mapped_ptr_ = nullptr;
  size_t mapped_bytes_ = 0;
  RdmaControlBlock* ctrl_ = nullptr;
  uint8_t* slots_base_ = nullptr;
  uint32_t slot_count_ = 0;
  uint32_t slot_capacity_ = 0;
  uint32_t cq_depth_ = 256;
  uint32_t local_qp_num_ = 0;

  // Remote peer descriptor (populated on connect_remote_descriptor or auto on create/attach).
  mutable std::mutex remote_mu_;
  RdmaRemoteDescriptor remote_desc_{};
  std::atomic<bool> remote_connected_{false};

  // Local registered memory regions.
  mutable std::mutex mr_mu_;
  std::unordered_map<uint64_t, RdmaMemoryRegion> local_mrs_;
  std::atomic<uint64_t> next_region_id_{1};
  std::atomic<uint64_t> next_wr_id_{1};

  // Pre-registered staging buffers for IKvTransport::send_chunk().
  std::mutex send_mu_;
  std::vector<uint8_t> hdr_stage_buf_;
  RdmaMemoryRegion hdr_stage_mr_{};
  std::vector<uint8_t> payload_stage_buf_;
  RdmaMemoryRegion payload_stage_mr_{};

  // Local Send CQ.
  mutable std::mutex cq_mu_;
  std::deque<RdmaWorkCompletion> send_cq_;

  // Native hardware handles (only populated when KVMESH_HAS_UCX or KVMESH_HAS_IBVERBS).
  std::unique_ptr<NativeContext> native_;

  // Transport stats.
  std::atomic<uint64_t> chunks_sent_{0};
  std::atomic<uint64_t> chunks_recv_{0};
  std::atomic<uint64_t> bytes_sent_{0};
  std::atomic<uint64_t> bytes_recv_{0};
  std::atomic<uint64_t> crc_errors_{0};
  std::atomic<uint64_t> zero_copy_sends_{0};
  std::atomic<uint64_t> zero_copy_recvs_{0};
  std::atomic<uint64_t> backpressure_waits_{0};

  // RDMA-specific stats.
  std::atomic<uint64_t> mr_registrations_{0};
  std::atomic<uint64_t> mr_deregistrations_{0};
  std::atomic<uint64_t> rdma_writes_posted_{0};
  std::atomic<uint64_t> rdma_write_imm_posted_{0};
  std::atomic<uint64_t> rdma_reads_posted_{0};
  std::atomic<uint64_t> cq_completions_{0};
  std::atomic<uint64_t> protection_errors_{0};
  std::atomic<uint64_t> bounds_errors_{0};
  std::atomic<uint64_t> rkey_exchanges_{0};
};

// Convenience alias highlighting the POSIX-SHM Verbs loopback emulation mode.
using RdmaLoopbackTransport = UcxRdmaTransport;

}  // namespace kvmesh
