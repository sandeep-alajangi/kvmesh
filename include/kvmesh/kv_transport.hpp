#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "kvmesh/wire_protocol.hpp"

namespace kvmesh {

enum class TransportStatus : uint8_t {
  kOk = 0,
  kWouldBlock,
  kTimeout,
  kClosed,
  kCorruptFrame,
  kBufferTooSmall,
  kInvalidArgument,
  kSystemError,
};

std::string_view to_string(TransportStatus status) noexcept;

struct KvChunkPacket {
  KvLayerChunkHeader meta{};
  std::vector<uint8_t> kv_data;
  uint64_t seq_id = 0;
  uint8_t frame_flags = 0;
};

struct KvChunkView {
  KvLayerChunkHeader meta{};
  std::span<const uint8_t> kv_data;
  uint64_t seq_id = 0;
  uint8_t frame_flags = 0;
};

// Mirrors RDMA ibv_mr / UCX ucp_mem_h registration semantics so upper layers
// (PipelinedTransferEngine, TieredKvStore) remain transport-agnostic when
// switching between POSIX SHM, TCP, or RDMA/UCX backends.
struct MemoryRegionHandle {
  uint64_t region_id = 0;
  void* base_ptr = nullptr;
  size_t size_bytes = 0;
  bool is_registered = false;
};

struct TransportStatsSnapshot {
  uint64_t chunks_sent = 0;
  uint64_t chunks_recv = 0;
  uint64_t bytes_sent = 0;
  uint64_t bytes_recv = 0;
  uint64_t crc_errors = 0;
  uint64_t zero_copy_sends = 0;
  uint64_t zero_copy_recvs = 0;
  uint64_t backpressure_waits = 0;
};

class IKvTransport {
 public:
  virtual ~IKvTransport() = default;

  virtual MemoryRegionHandle register_memory_region(void* ptr, size_t size_bytes) = 0;

  virtual TransportStatus send_chunk(const KvLayerChunkHeader& meta,
                                     std::span<const uint8_t> kv_payload,
                                     std::chrono::milliseconds timeout) = 0;

  virtual TransportStatus recv_chunk(KvChunkPacket& out_packet,
                                     std::chrono::milliseconds timeout) = 0;

  virtual TransportStatsSnapshot stats() const noexcept = 0;
  virtual std::string_view name() const noexcept = 0;
  virtual void close() noexcept = 0;
};

// ============================================================================
// POSIX Shared-Memory Zero-Copy Transport (shm_open + mmap + SPSC Ring)
// ============================================================================
// Designed for intra-node multi-process Prefill -> Decode KV transfer (e.g.,
// same host / unified memory / NVLink-attached processes) with zero kernel
// socket copies.
//
// Shared memory layout:
//   [0 .. 4096)                                 : ShmControlBlock (cacheline-padded atomics)
//   [4096 .. 4096 + slot_count * slot_capacity) : Contiguous 64B-aligned ring slots
//
// Each ring slot directly holds:
//   [FrameHeader (32B) | KvLayerChunkHeader (48B) | KV tensor bytes]
//   (80B header leaves the KV payload 16-byte aligned for SIMD / DMA.)
struct ShmTransportConfig {
  std::string shm_name;                  // Must start with '/' and be <= 30 chars on macOS
  uint32_t slot_count = 16;              // Must be a power of 2 >= 2
  uint32_t slot_capacity = 2u * 1024u * 1024u;  // Bytes per slot (aligned up to 64B)
  bool verify_crc = true;
};

std::string make_unique_shm_name(std::string_view tag);

class PosixShmTransport final : public IKvTransport {
 public:
  class ZeroCopyWriteSlot {
   public:
    ZeroCopyWriteSlot() = default;
    ~ZeroCopyWriteSlot() = default;
    ZeroCopyWriteSlot(const ZeroCopyWriteSlot&) = delete;
    ZeroCopyWriteSlot& operator=(const ZeroCopyWriteSlot&) = delete;
    ZeroCopyWriteSlot(ZeroCopyWriteSlot&& other) noexcept;
    ZeroCopyWriteSlot& operator=(ZeroCopyWriteSlot&& other) noexcept;

    [[nodiscard]] bool valid() const noexcept { return owner_ != nullptr && !committed_; }
    [[nodiscard]] std::span<uint8_t> kv_payload_buffer() noexcept { return kv_buf_; }
    TransportStatus commit(const KvLayerChunkHeader& meta, uint8_t extra_flags = 0) noexcept;

   private:
    friend class PosixShmTransport;
    TransportStatus commit_internal(const KvLayerChunkHeader& meta,
                                    uint8_t extra_flags,
                                    bool count_zero_copy) noexcept;
    ZeroCopyWriteSlot(PosixShmTransport* owner,
                      uint64_t seq,
                      uint8_t* slot_base,
                      size_t slot_cap) noexcept;

    PosixShmTransport* owner_ = nullptr;
    uint64_t seq_ = 0;
    uint8_t* slot_base_ = nullptr;
    size_t slot_cap_ = 0;
    std::span<uint8_t> kv_buf_{};
    bool committed_ = false;
  };

  class ZeroCopyReadSlot {
   public:
    ZeroCopyReadSlot() = default;
    ~ZeroCopyReadSlot();
    ZeroCopyReadSlot(const ZeroCopyReadSlot&) = delete;
    ZeroCopyReadSlot& operator=(const ZeroCopyReadSlot&) = delete;
    ZeroCopyReadSlot(ZeroCopyReadSlot&& other) noexcept;
    ZeroCopyReadSlot& operator=(ZeroCopyReadSlot&& other) noexcept;

    [[nodiscard]] bool valid() const noexcept { return owner_ != nullptr && !released_; }
    [[nodiscard]] const KvLayerChunkHeader& meta() const noexcept { return meta_; }
    [[nodiscard]] std::span<const uint8_t> kv_payload() const noexcept { return kv_data_; }
    [[nodiscard]] uint64_t seq_id() const noexcept { return seq_id_; }
    [[nodiscard]] uint8_t frame_flags() const noexcept { return frame_flags_; }
    void release() noexcept;

   private:
    friend class PosixShmTransport;
    void release_internal(bool count_zero_copy) noexcept;
    ZeroCopyReadSlot(PosixShmTransport* owner,
                     uint64_t ring_seq,
                     KvLayerChunkHeader meta,
                     std::span<const uint8_t> kv_data,
                     uint64_t seq_id,
                     uint8_t frame_flags) noexcept;

    PosixShmTransport* owner_ = nullptr;
    uint64_t ring_seq_ = 0;
    KvLayerChunkHeader meta_{};
    std::span<const uint8_t> kv_data_{};
    uint64_t seq_id_ = 0;
    uint8_t frame_flags_ = 0;
    bool released_ = false;
  };

  static std::unique_ptr<PosixShmTransport> create(const ShmTransportConfig& cfg,
                                                   TransportStatus* out_status = nullptr);
  static std::unique_ptr<PosixShmTransport> attach(const std::string& shm_name,
                                                   bool verify_crc = true,
                                                   TransportStatus* out_status = nullptr);

  ~PosixShmTransport() override;
  PosixShmTransport(const PosixShmTransport&) = delete;
  PosixShmTransport& operator=(const PosixShmTransport&) = delete;

  // True zero-copy API: caller writes KV directly into mmap'd slot and reads
  // directly from mmap'd slot without intermediate heap allocations or memcpy.
  TransportStatus acquire_write_slot(ZeroCopyWriteSlot& out_slot,
                                     std::chrono::milliseconds timeout);
  TransportStatus acquire_read_slot(ZeroCopyReadSlot& out_slot,
                                    std::chrono::milliseconds timeout);

  // IKvTransport interface
  MemoryRegionHandle register_memory_region(void* ptr, size_t size_bytes) override;
  TransportStatus send_chunk(const KvLayerChunkHeader& meta,
                             std::span<const uint8_t> kv_payload,
                             std::chrono::milliseconds timeout) override;
  TransportStatus recv_chunk(KvChunkPacket& out_packet,
                             std::chrono::milliseconds timeout) override;
  TransportStatsSnapshot stats() const noexcept override;
  std::string_view name() const noexcept override { return "posix_shm"; }
  void close() noexcept override;

  [[nodiscard]] const std::string& shm_name() const noexcept { return shm_name_; }
  [[nodiscard]] uint32_t slot_count() const noexcept { return slot_count_; }
  [[nodiscard]] uint32_t slot_capacity() const noexcept { return slot_capacity_; }
  [[nodiscard]] size_t max_kv_payload_bytes() const noexcept;
  [[nodiscard]] uint64_t queued_slots() const noexcept;

  // Exposed for fault-injection tests (e.g., flipping a byte in flight to test CRC rejection).
  std::span<uint8_t> raw_slot_bytes_for_testing(uint32_t slot_index) noexcept;

 private:
  struct ShmControlBlock;

  PosixShmTransport() = default;
  uint8_t* slot_ptr(uint64_t seq) noexcept;
  const uint8_t* slot_ptr(uint64_t seq) const noexcept;
  void commit_write_seq(uint64_t next_seq, size_t bytes_written, bool zero_copy) noexcept;
  void commit_read_seq(uint64_t next_seq, size_t bytes_read, bool zero_copy) noexcept;

  std::string shm_name_;
  int fd_ = -1;
  bool is_owner_ = false;
  bool verify_crc_ = true;
  void* mapped_ptr_ = nullptr;
  size_t mapped_bytes_ = 0;
  ShmControlBlock* ctrl_ = nullptr;
  uint8_t* slots_base_ = nullptr;
  uint32_t slot_count_ = 0;
  uint32_t slot_capacity_ = 0;

  std::atomic<uint64_t> next_region_id_{1};
  std::atomic<uint64_t> chunks_sent_{0};
  std::atomic<uint64_t> chunks_recv_{0};
  std::atomic<uint64_t> bytes_sent_{0};
  std::atomic<uint64_t> bytes_recv_{0};
  std::atomic<uint64_t> crc_errors_{0};
  std::atomic<uint64_t> zero_copy_sends_{0};
  std::atomic<uint64_t> zero_copy_recvs_{0};
  std::atomic<uint64_t> backpressure_waits_{0};
};

// ============================================================================
// POSIX TCP Socket Transport with kqueue Async Multiplexing
// ============================================================================
struct TcpTransportConfig {
  std::string host = "127.0.0.1";
  uint16_t port = 0;            // 0 requests ephemeral port on bind
  bool verify_crc = true;
  int socket_buf_bytes = 4 * 1024 * 1024;
  uint32_t max_recv_queue = 4096;
};

class TcpSocketTransport final : public IKvTransport {
 public:
  static std::unique_ptr<TcpSocketTransport> connect(const std::string& host,
                                                     uint16_t port,
                                                     std::chrono::milliseconds timeout,
                                                     bool verify_crc = true,
                                                     TransportStatus* out_status = nullptr);

  static std::unique_ptr<TcpSocketTransport> adopt_fd(int fd, bool verify_crc = true);

  ~TcpSocketTransport() override;
  TcpSocketTransport(const TcpSocketTransport&) = delete;
  TcpSocketTransport& operator=(const TcpSocketTransport&) = delete;

  MemoryRegionHandle register_memory_region(void* ptr, size_t size_bytes) override;
  TransportStatus send_chunk(const KvLayerChunkHeader& meta,
                             std::span<const uint8_t> kv_payload,
                             std::chrono::milliseconds timeout) override;
  TransportStatus recv_chunk(KvChunkPacket& out_packet,
                             std::chrono::milliseconds timeout) override;
  TransportStatsSnapshot stats() const noexcept override;
  std::string_view name() const noexcept override { return "tcp_kqueue"; }
  void close() noexcept override;

  // Low-level helper used in corruption / partial-write tests.
  TransportStatus send_raw_bytes(std::span<const uint8_t> data,
                                 std::chrono::milliseconds timeout);

  [[nodiscard]] bool is_open() const noexcept { return fd_.load(std::memory_order_acquire) >= 0; }

 private:
  explicit TcpSocketTransport(int fd, bool verify_crc);

  TransportStatus wait_fd(int fd, bool want_write, std::chrono::milliseconds remaining);
  TransportStatus read_exact(int fd, std::span<uint8_t> dst,
                             std::chrono::steady_clock::time_point deadline);
  TransportStatus write_exact(int fd, std::span<const uint8_t> src,
                              std::chrono::steady_clock::time_point deadline);

  std::atomic<int> fd_{-1};
  bool verify_crc_ = true;
  std::mutex send_mu_;
  std::mutex recv_mu_;
  std::atomic<uint64_t> send_seq_{0};
  std::atomic<uint64_t> next_region_id_{1};

  std::atomic<uint64_t> chunks_sent_{0};
  std::atomic<uint64_t> chunks_recv_{0};
  std::atomic<uint64_t> bytes_sent_{0};
  std::atomic<uint64_t> bytes_recv_{0};
  std::atomic<uint64_t> crc_errors_{0};
  std::atomic<uint64_t> backpressure_waits_{0};
};

// Async multi-client TCP server multiplexed by a single kqueue reactor thread
// (with a POSIX poll fallback on Linux). Decodes framed KvChunkPackets across
// concurrent producer connections and pushes verified chunks to a bounded queue.
class TcpKqueueServer {
 public:
  explicit TcpKqueueServer(TcpTransportConfig cfg = {});
  ~TcpKqueueServer();
  TcpKqueueServer(const TcpKqueueServer&) = delete;
  TcpKqueueServer& operator=(const TcpKqueueServer&) = delete;

  TransportStatus start();
  void stop();

  TransportStatus recv_chunk(KvChunkPacket& out_packet, std::chrono::milliseconds timeout);

  [[nodiscard]] uint16_t bound_port() const noexcept { return bound_port_; }
  [[nodiscard]] TransportStatsSnapshot stats() const noexcept;
  [[nodiscard]] uint64_t active_connections() const noexcept {
    return active_connections_.load(std::memory_order_acquire);
  }

 private:
  struct ClientConn;

  void reactor_loop();
  void handle_accept(int event_fd);
  void handle_client_read(int client_fd, int event_fd);
  bool parse_client_frames(ClientConn& conn, int event_fd, bool& out_protocol_error);
  void close_client(int client_fd, int event_fd);
  void set_clients_read_enabled(int event_fd, bool enabled);
  void notify_reactor() noexcept;

  TcpTransportConfig cfg_;
  int listen_fd_ = -1;
  int kq_fd_ = -1;
  int wakeup_pipe_[2] = {-1, -1};
  uint16_t bound_port_ = 0;

  std::atomic<bool> running_{false};
  std::atomic<bool> reads_paused_{false};
  std::thread reactor_thread_;

  mutable std::mutex queue_mu_;
  std::condition_variable queue_cv_;
  std::deque<KvChunkPacket> recv_queue_;

  std::atomic<uint64_t> active_connections_{0};
  std::atomic<uint64_t> chunks_recv_{0};
  std::atomic<uint64_t> bytes_recv_{0};
  std::atomic<uint64_t> crc_errors_{0};
  std::atomic<uint64_t> backpressure_waits_{0};

  // Owned exclusively by reactor_thread_ once started.
  std::vector<std::unique_ptr<ClientConn>> conns_;
};

}  // namespace kvmesh
