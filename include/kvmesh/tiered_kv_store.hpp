#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <list>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "kvmesh/pipelined_transfer.hpp"

namespace kvmesh {

enum class KvTier : uint8_t {
  kTier0Device = 0,   // GPU HBM / Unified Device Arena
  kTier1HostRam = 1,  // Pinned Page-Aligned Host DRAM
  kTier2Nvme = 2,     // 4KB-Aligned Direct NVMe Block Store (pread/pwrite)
  kMiss = 255,
};

std::string_view to_string(KvTier tier) noexcept;

// ============================================================================
// Analytical Crossover Prompt-Length Model: Prefetch vs. Recompute (L*)
// ============================================================================
// Compares time to fetch cached KV of length L from a storage tier vs. time to
// recompute prefill on the accelerator:
//
//   T_fetch(L)     = t_io_fixed + (N_L * B_tok_layer * L) / BW_tier
//   T_recompute(L) = t_comp_fixed + (2 * P_active * L + 2 * N_L * d_model * L^2) / F_gpu
//
// Setting T_recompute(L*) = T_fetch(L*) yields a quadratic a*L^2 + b*L + c = 0:
//   a = 2 * N_L * d_model / F_gpu
//   b = (2 * P_active / F_gpu) - (N_L * B_tok_layer / BW_tier)
//   c = t_comp_fixed - t_io_fixed
//
// For L > L*, fetching/prefetching cached KV beats recomputing prefill.
// For L < L*, recomputing is faster (due to fixed I/O latency or slow NVMe
// bandwidth relative to small-model linear projection FLOPs).
struct PrefetchRecomputeParams {
  ModelKvGeometry geometry = ModelKvGeometry::qwen2_5_1_5b();
  uint32_t d_model = 1536;                // Hidden dimension (n_q_heads * head_dim)
  double active_params = 1.54e9;          // Non-embedding active parameter count
  double sustained_gpu_flops = 300e12;    // Sustained FLOP/s (peak * MFU), e.g., 300 TF/s
  double tier_bandwidth_bps = 5.0e9;      // Tier read bandwidth (bytes/s), e.g., 5 GB/s NVMe
  double io_fixed_overhead_s = 120e-6;    // Fixed NVMe/PCIe roundtrip latency (120 us)
  double comp_fixed_overhead_s = 20e-6;   // Fixed prefill kernel launch floor (20 us)
};

class PrefetchVsRecomputeModel {
 public:
  explicit PrefetchVsRecomputeModel(PrefetchRecomputeParams params = {});

  [[nodiscard]] double fetch_time_ms(uint32_t prompt_tokens) const noexcept;
  [[nodiscard]] double recompute_time_ms(uint32_t prompt_tokens) const noexcept;

  // Returns exact crossover prompt length L* (in tokens) where
  // T_fetch(L*) == T_recompute(L*). Returns 0.0 if fetch always wins for L >= 1.
  [[nodiscard]] double crossover_prompt_length() const noexcept;

  [[nodiscard]] bool should_prefetch(uint32_t prompt_tokens) const noexcept {
    return fetch_time_ms(prompt_tokens) < recompute_time_ms(prompt_tokens);
  }

 private:
  PrefetchRecomputeParams p_;
};

// ============================================================================
// 3-Tier KV Cache Store Configuration & Telemetry
// ============================================================================
struct TieredKvConfig {
  size_t tier0_capacity_bytes = 16u * 1024u * 1024u;   // Device pool
  size_t tier1_capacity_bytes = 64u * 1024u * 1024u;   // Host RAM pool
  size_t tier2_capacity_bytes = 256u * 1024u * 1024u;  // NVMe file store
  size_t kv_block_bytes = 64u * 1024u;                 // Fixed KV page size (multiple of 4096)

  double tier0_high_watermark = 0.90;
  double tier1_high_watermark = 0.90;

  std::filesystem::path nvme_dir;                      // Empty -> auto-create unique temp dir
  bool remove_nvme_dir_on_destroy = true;
  bool bypass_os_page_cache = true;                    // F_NOCACHE on macOS
  bool verify_crc_on_nvme_read = true;
};

struct TieredStoreStats {
  uint64_t tier0_hits = 0;
  uint64_t tier1_hits = 0;
  uint64_t tier2_hits = 0;
  uint64_t misses = 0;
  uint64_t demotions_0_to_1 = 0;
  uint64_t demotions_1_to_2 = 0;
  uint64_t evictions_from_tier2 = 0;
  uint64_t promotions_to_tier0 = 0;
  uint64_t async_prefetches_completed = 0;
  uint64_t async_prefetch_dedups = 0;
  uint64_t nvme_crc_errors = 0;

  size_t tier0_used_bytes = 0;
  size_t tier1_used_bytes = 0;
  size_t tier2_used_bytes = 0;
  size_t tier0_blocks = 0;
  size_t tier1_blocks = 0;
  size_t tier2_blocks = 0;
};

struct KvFetchResult {
  bool found = false;
  KvTier hit_tier = KvTier::kMiss;
  double latency_us = 0.0;
  std::vector<uint8_t> data;
};

// ============================================================================
// 3-Tier KV Cache Store (Device -> Host RAM -> Aligned NVMe + Async Prefetch)
// ============================================================================
class TieredKvStore {
 public:
  explicit TieredKvStore(TieredKvConfig cfg = {});
  ~TieredKvStore();

  TieredKvStore(const TieredKvStore&) = delete;
  TieredKvStore& operator=(const TieredKvStore&) = delete;

  // Inserts or updates a KV block into Tier 0 (demoting LRU blocks to Tier 1
  // and Tier 2 as capacity watermarks are exceeded).
  bool put(uint64_t block_key, std::span<const uint8_t> data);

  // Looks up a KV block across Tier 0 -> Tier 1 -> Tier 2. If found in Tier 1
  // or Tier 2 and `promote_to_tier0` is true, promotes it into Tier 0.
  KvFetchResult get(uint64_t block_key, bool promote_to_tier0 = true);

  // Checks which tier currently holds `block_key` without modifying LRU state.
  [[nodiscard]] KvTier locate(uint64_t block_key) const;

  // Explicitly demotes a block from Tier 0 -> Tier 1 (or Tier 1 -> Tier 2).
  bool demote_once(uint64_t block_key);

  // Schedules asynchronous lookahead prefetch of `block_key` from Tier 2 / Tier 1
  // into Tier 0 on the background I/O worker thread.
  void prefetch_async(uint64_t block_key);
  void prefetch_batch_async(std::span<const uint64_t> block_keys);

  // Blocks until all queued async prefetches finish (or timeout expires).
  bool wait_all_prefetches(std::chrono::milliseconds timeout);

  // Dynamically updates demotion watermarks (called by GoodputAutoTuner).
  void set_watermarks(double tier0_high_wm, double tier1_high_wm);

  [[nodiscard]] TieredStoreStats stats() const;
  [[nodiscard]] const std::filesystem::path& nvme_backing_dir() const noexcept {
    return nvme_dir_;
  }

  void shutdown();

 private:
  struct AlignedBuffer {
    uint8_t* ptr = nullptr;
    size_t capacity = 0;  // 4KB-aligned allocation size
    size_t logical_size = 0;

    AlignedBuffer() = default;
    explicit AlignedBuffer(size_t bytes);
    ~AlignedBuffer();
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    AlignedBuffer(AlignedBuffer&& other) noexcept;
    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept;
  };

  struct Tier2SlotMeta {
    uint64_t slot_index = 0;
    uint64_t generation = 0;
    size_t logical_size = 0;
    uint32_t crc32 = 0;
  };

  using LruList = std::list<uint64_t>;

  struct Tier0Entry {
    AlignedBuffer buf;
    LruList::iterator lru_it;
  };

  struct Tier1Entry {
    AlignedBuffer buf;
    LruList::iterator lru_it;
  };

  struct Tier2Entry {
    Tier2SlotMeta meta;
    LruList::iterator lru_it;
  };

  struct NvmeSlotPin {
    uint32_t readers = 0;
    bool deferred_free = false;
  };

  void init_nvme_backing();
  void release_nvme_slot_locked(uint64_t slot_index);
  void pin_nvme_slot_locked(uint64_t slot_index);
  void unpin_nvme_slot_locked(uint64_t slot_index);
  void enforce_tier0_watermark_locked();
  void enforce_tier1_watermark_locked();
  void enforce_tier2_capacity_locked(size_t incoming_bytes);
  bool write_to_nvme_locked(uint64_t key, const AlignedBuffer& buf);
  bool read_from_nvme_slot(const Tier2SlotMeta& meta, AlignedBuffer& out_buf);
  void prefetch_worker_loop();
  void promote_entry_into_tier0_locked(uint64_t key, AlignedBuffer&& buf);

  TieredKvConfig cfg_;
  size_t aligned_block_stride_ = 4096;
  std::filesystem::path nvme_dir_;
  std::filesystem::path nvme_file_path_;
  int nvme_fd_ = -1;
  uint64_t next_nvme_slot_ = 0;
  uint64_t next_nvme_generation_ = 1;
  std::vector<uint64_t> free_nvme_slots_;
  std::unordered_map<uint64_t, NvmeSlotPin> nvme_slot_pins_;

  mutable std::mutex mu_;
  LruList tier0_lru_;
  std::unordered_map<uint64_t, Tier0Entry> tier0_map_;
  size_t tier0_used_bytes_ = 0;

  LruList tier1_lru_;
  std::unordered_map<uint64_t, Tier1Entry> tier1_map_;
  size_t tier1_used_bytes_ = 0;

  LruList tier2_lru_;
  std::unordered_map<uint64_t, Tier2Entry> tier2_map_;
  size_t tier2_used_bytes_ = 0;

  // Async prefetch queue & state.
  std::mutex prefetch_mu_;
  std::condition_variable prefetch_cv_;
  std::condition_variable prefetch_idle_cv_;
  std::deque<uint64_t> prefetch_queue_;
  std::unordered_set<uint64_t> prefetch_inflight_;
  uint64_t active_prefetch_jobs_ = 0;
  bool stop_prefetch_ = false;
  std::thread prefetch_thread_;

  // Counters.
  std::atomic<uint64_t> tier0_hits_{0};
  std::atomic<uint64_t> tier1_hits_{0};
  std::atomic<uint64_t> tier2_hits_{0};
  std::atomic<uint64_t> misses_{0};
  std::atomic<uint64_t> demotions_0_to_1_{0};
  std::atomic<uint64_t> demotions_1_to_2_{0};
  std::atomic<uint64_t> evictions_from_tier2_{0};
  std::atomic<uint64_t> promotions_to_tier0_{0};
  std::atomic<uint64_t> async_prefetches_completed_{0};
  std::atomic<uint64_t> async_prefetch_dedups_{0};
  std::atomic<uint64_t> nvme_crc_errors_{0};
};

}  // namespace kvmesh
