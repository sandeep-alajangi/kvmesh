#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "kvmesh/tiered_kv_store.hpp"

namespace kvmesh {

// ============================================================================
// Fixed 64-Byte Cacheline-Aligned Lineage & Telemetry Event
// ============================================================================
enum class LineageEventType : uint16_t {
  kRouteDecision = 1,
  kPrefillLayer = 2,
  kKvTransfer = 3,
  kDecodeStep = 4,
  kTierPromote = 5,
  kTierDemote = 6,
  kFallbackColocated = 7,
  kWorkerFailover = 8,
};

enum LineageFlags : uint8_t {
  kLineageFlagNone = 0x00,
  kLineageFlagShedHotspot = 0x01,
  kLineageFlagStaleFallback = 0x02,
  kLineageFlagSloMet = 0x04,
  kLineageFlagSloViolated = 0x08,
};

struct alignas(64) LineageEvent {
  uint64_t timestamp_ns = 0;       // 0..8
  uint64_t duration_ns = 0;        // 8..16
  uint64_t request_id = 0;         // 16..24
  uint64_t prefix_hash = 0;        // 24..32
  uint64_t bytes_moved = 0;        // 32..40
  uint32_t worker_id = 0;          // 40..44
  uint32_t matched_tokens = 0;     // 44..48
  uint32_t prompt_tokens = 0;      // 48..52
  uint32_t output_tokens = 0;      // 52..56
  uint32_t cost_microdollars = 0;  // 56..60
  uint16_t event_type = 0;         // 60..62
  uint8_t tier = 0;                // 62..63
  uint8_t flags = 0;               // 63..64
};

static_assert(sizeof(LineageEvent) == 64, "LineageEvent must occupy exactly one 64B cache line");
static_assert(alignof(LineageEvent) == 64, "LineageEvent must be 64B-aligned");

// ============================================================================
// Lock-Free Single-Producer Single-Consumer (SPSC) Ring Buffer
// ============================================================================
// Uses separate 64-byte cache lines for head, tail, and cached shadows so
// hot-path serving threads push telemetry events in ~10-20 ns without locks,
// syscalls, or cross-core atomic invalidations on the common path.
template <typename T, size_t CapacityPow2>
class LockFreeSpscRing {
  static_assert(CapacityPow2 >= 2 && ((CapacityPow2 & (CapacityPow2 - 1)) == 0),
                "CapacityPow2 must be a power of 2 >= 2");

 public:
  static constexpr size_t kMask = CapacityPow2 - 1;

  LockFreeSpscRing() : slots_(std::make_unique<T[]>(CapacityPow2)) {
    // Prefault ring buffer pages once at initialization so the serving hot
    // path never incurs OS minor page faults on first wrap-around.
    constexpr size_t kPageStride = std::max<size_t>(1, 4096 / sizeof(T));
    for (size_t i = 0; i < CapacityPow2; i += kPageStride) {
      slots_[i] = T{};
    }
  }
  LockFreeSpscRing(const LockFreeSpscRing&) = delete;
  LockFreeSpscRing& operator=(const LockFreeSpscRing&) = delete;

  bool try_push(const T& item) noexcept {
    const uint64_t head = head_.load(std::memory_order_relaxed);
    if (head - cached_tail_ >= CapacityPow2) {
      cached_tail_ = tail_.load(std::memory_order_acquire);
      if (head - cached_tail_ >= CapacityPow2) {
        dropped_.fetch_add(1, std::memory_order_relaxed);
        return false;
      }
    }
    slots_[head & kMask] = item;
    head_.store(head + 1, std::memory_order_release);
    return true;
  }

  size_t pop_batch(T* dst, size_t max_count) noexcept {
    const uint64_t tail = tail_.load(std::memory_order_relaxed);
    uint64_t avail = cached_head_ - tail;
    if (avail == 0) {
      cached_head_ = head_.load(std::memory_order_acquire);
      avail = cached_head_ - tail;
      if (avail == 0) {
        return 0;
      }
    }
    const size_t n = std::min<size_t>(static_cast<size_t>(avail), max_count);
    for (size_t i = 0; i < n; ++i) {
      dst[i] = slots_[(tail + i) & kMask];
    }
    tail_.store(tail + n, std::memory_order_release);
    return n;
  }

  [[nodiscard]] uint64_t approx_size() const noexcept {
    const uint64_t h = head_.load(std::memory_order_acquire);
    const uint64_t t = tail_.load(std::memory_order_acquire);
    return (h >= t) ? (h - t) : 0;
  }

  [[nodiscard]] uint64_t dropped() const noexcept {
    return dropped_.load(std::memory_order_relaxed);
  }

 private:
  alignas(64) std::atomic<uint64_t> head_{0};
  alignas(64) uint64_t cached_tail_{0};
  alignas(64) std::atomic<uint64_t> tail_{0};
  alignas(64) uint64_t cached_head_{0};
  alignas(64) std::atomic<uint64_t> dropped_{0};
  std::unique_ptr<T[]> slots_;
};

// ============================================================================
// Deduplicated Lineage Aggregate & Collector Metrics
// ============================================================================
struct DedupKey {
  uint16_t event_type = 0;
  uint8_t tier = 0;
  uint8_t flags = 0;
  uint32_t worker_id = 0;
  uint64_t prefix_hash = 0;

  bool operator==(const DedupKey& o) const noexcept {
    return event_type == o.event_type && tier == o.tier && flags == o.flags &&
           worker_id == o.worker_id && prefix_hash == o.prefix_hash;
  }
};

struct DedupKeyHash {
  size_t operator()(const DedupKey& k) const noexcept {
    uint64_t h = k.prefix_hash ^ (static_cast<uint64_t>(k.worker_id) << 32) ^
                 (static_cast<uint64_t>(k.event_type) << 16) ^
                 (static_cast<uint64_t>(k.tier) << 8) ^ k.flags;
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33;
    h *= 0xC4CEB9FE1A85EC53ULL;
    h ^= h >> 33;
    return static_cast<size_t>(h);
  }
};

struct DedupLineageBucket {
  uint64_t count = 0;
  uint64_t sum_duration_ns = 0;
  uint64_t min_duration_ns = UINT64_MAX;
  uint64_t max_duration_ns = 0;
  uint64_t sum_matched_tokens = 0;
  uint64_t sum_prompt_tokens = 0;
  uint64_t sum_output_tokens = 0;
  uint64_t sum_bytes_moved = 0;
  uint64_t sum_cost_microdollars = 0;
  uint64_t first_ts_ns = UINT64_MAX;
  uint64_t last_ts_ns = 0;
};

struct SidecarStatsSnapshot {
  uint64_t raw_events_ingested = 0;
  uint64_t raw_bytes_ingested = 0;
  uint64_t unique_dedup_buckets = 0;
  uint64_t compact_bucket_bytes = 0;
  double event_dedup_ratio = 1.0;
  double byte_compression_ratio = 1.0;

  uint64_t route_events = 0;
  uint64_t slo_met_events = 0;
  uint64_t slo_violated_events = 0;
  double prefix_hit_ratio = 0.0;
  double total_cost_usd = 0.0;
  double avg_transfer_us = 0.0;
  size_t retained_trace_spans = 0;
};

// ============================================================================
// Out-of-Process Unix Domain Socket Lineage Sidecar Collector
// ============================================================================
// Listens on an AF_UNIX SOCK_STREAM socket (length-prefixed batches of 64B
// LineageEvents), deduplicates repetitive prefix/worker/tier events (~1,000x
// compression on multi-turn agentic traces), and exports compact Perfetto JSON.
std::string make_unique_unix_socket_path(std::string_view tag);

struct SidecarCollectorConfig {
  std::string socket_path;
  size_t max_trace_spans = 2048;  // Keeps exported Perfetto JSON well under 500 KB
};

class LineageSidecarCollector {
 public:
  explicit LineageSidecarCollector(SidecarCollectorConfig cfg);
  ~LineageSidecarCollector();

  LineageSidecarCollector(const LineageSidecarCollector&) = delete;
  LineageSidecarCollector& operator=(const LineageSidecarCollector&) = delete;

  bool start();
  void stop();

  // Direct in-memory ingest (also invoked internally by the AF_UNIX reactor).
  void ingest_batch(std::span<const LineageEvent> events);

  [[nodiscard]] SidecarStatsSnapshot stats() const;
  [[nodiscard]] const std::string& socket_path() const noexcept { return cfg_.socket_path; }

  // Exports sampled spans as Chrome/Perfetto Trace Event JSON.
  bool export_perfetto_json(const std::filesystem::path& output_path) const;

 private:
  struct ClientBuffer;

  void reactor_loop();
  void accept_clients(int kq_fd);
  void read_client(int client_fd, int kq_fd);
  void close_client(int client_fd, int kq_fd);

  SidecarCollectorConfig cfg_;
  int listen_fd_ = -1;
  int kq_fd_ = -1;
  int wakeup_pipe_[2] = {-1, -1};
  std::atomic<bool> running_{false};
  std::thread reactor_thread_;
  std::vector<std::unique_ptr<ClientBuffer>> clients_;

  mutable std::mutex agg_mu_;
  std::unordered_map<DedupKey, DedupLineageBucket, DedupKeyHash> buckets_;
  std::vector<LineageEvent> trace_spans_;
  uint64_t raw_events_ = 0;
  uint64_t trace_stride_ = 1;
};

// ============================================================================
// Hot-Path Lock-Free Telemetry Emitter -> AF_UNIX Background Shipper
// ============================================================================
// Thread-safety contract: `emit()` is backed by a lock-free SPSC ring and MUST
// be called from a single producer thread per TelemetrySidecarClient instance.
// Multi-threaded servers instantiate one TelemetrySidecarClient per worker
// thread; all clients multiplex concurrently over AF_UNIX onto one shared
// LineageSidecarCollector.
class TelemetrySidecarClient {
 public:
  explicit TelemetrySidecarClient(std::string socket_path);
  ~TelemetrySidecarClient();

  TelemetrySidecarClient(const TelemetrySidecarClient&) = delete;
  TelemetrySidecarClient& operator=(const TelemetrySidecarClient&) = delete;

  bool start();
  void flush_and_stop();

  // Ultra-low-overhead hot-path emit (~10-20 ns): single lock-free SPSC push.
  inline bool emit(const LineageEvent& ev) noexcept { return ring_.try_push(ev); }

  [[nodiscard]] uint64_t emitted_count() const noexcept {
    return shipped_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] uint64_t dropped_count() const noexcept { return ring_.dropped(); }
  [[nodiscard]] uint64_t pending_in_ring() const noexcept { return ring_.approx_size(); }

 private:
  void shipper_loop();
  bool send_batch_fd(int fd, std::span<const LineageEvent> batch);

  std::string socket_path_;
  LockFreeSpscRing<LineageEvent, 65536> ring_;
  int sock_fd_ = -1;
  std::atomic<bool> running_{false};
  std::atomic<bool> stop_requested_{false};
  std::atomic<uint64_t> shipped_{0};
  std::thread shipper_thread_;
};

}  // namespace kvmesh
