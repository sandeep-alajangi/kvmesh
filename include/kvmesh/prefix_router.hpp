#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace kvmesh {

enum class WorkerRole : uint8_t {
  kPrefill = 0,
  kDecode = 1,
  kColocated = 2,
};

struct WorkerLoadState {
  uint32_t worker_id = 0;
  WorkerRole role = WorkerRole::kPrefill;
  bool healthy = true;
  uint32_t active_queue_depth = 0;
  double estimated_queue_wait_ms = 0.0;
  double kv_cache_utilization = 0.0;     // [0.0, 1.0]
  double prefill_tokens_per_ms = 40.0;   // Roofline prefill throughput (~40k tok/s)
  uint64_t last_heartbeat_ms = 0;
};

// ============================================================================
// Block-Level Rolling Prefix Hashing (KV Page Key Generation)
// ============================================================================
// Chunks a token sequence into fixed KV page blocks (default 16 tokens) and
// computes chained 64-bit hashes: H_k = mix(H_{k-1}, tokens[k*B .. (k+1)*B)).
// Identical prefixes guarantee identical block hash sequences up to the first
// diverging block, enabling O(L / B) radix tree prefix matching.
std::vector<uint64_t> compute_prefix_block_hashes(std::span<const uint32_t> token_ids,
                                                  uint32_t block_size = 16);

// ============================================================================
// Distributed Radix Directory with Bounded Staleness / TTL
// ============================================================================
struct RadixDirectoryConfig {
  uint32_t block_size_tokens = 16;
  uint64_t entry_ttl_ms = 30000;      // Hard TTL after which entries are treated as stale
  uint64_t soft_decay_tau_ms = 15000; // Exponential confidence decay constant
  size_t max_nodes = 262144;
};

struct PrefixMatchResult {
  uint32_t worker_id = 0;
  uint32_t matched_blocks = 0;
  uint32_t matched_tokens = 0;
  double freshness_confidence = 1.0;  // (0.0, 1.0], decays with age
};

struct DirectoryStatsSnapshot {
  uint64_t total_lookups = 0;
  uint64_t total_inserts = 0;
  uint64_t stale_entries_filtered = 0;
  uint64_t false_positive_evictions = 0;
  size_t active_nodes = 0;
};

class DistributedRadixDirectory {
 public:
  explicit DistributedRadixDirectory(RadixDirectoryConfig cfg = {});

  // Registers that `worker_id` holds KV blocks for the prefix path `block_hashes`.
  void insert_prefix(uint32_t worker_id,
                     std::span<const uint64_t> block_hashes,
                     uint64_t now_ms);

  // Finds longest contiguous, valid (non-expired) prefix match per worker.
  // If `out_had_stale_entry` is non-null, sets it to true when at least one
  // matching prefix entry was filtered out due to TTL expiration.
  std::vector<PrefixMatchResult> lookup_matches(std::span<const uint64_t> block_hashes,
                                                uint64_t now_ms,
                                                bool* out_had_stale_entry = nullptr) const;

  // Removes `worker_id` from the subtree rooted at `block_hashes[evicted_from_depth]`
  // (preserving intact shared ancestors at depth < evicted_from_depth) and prunes
  // empty RadixNodes to reclaim directory memory.
  void invalidate_prefix(uint32_t worker_id,
                         std::span<const uint64_t> block_hashes,
                         size_t evicted_from_depth = 0);

  // Removes all entries owned by `worker_id` (e.g., worker crash / scale-down).
  void evict_worker(uint32_t worker_id);

  // Periodic garbage collection of expired entries across the radix tree.
  size_t prune_expired(uint64_t now_ms);

  [[nodiscard]] uint32_t block_size_tokens() const noexcept { return cfg_.block_size_tokens; }
  [[nodiscard]] DirectoryStatsSnapshot stats() const noexcept;

 private:
  struct WorkerStamp {
    uint64_t updated_ms = 0;
  };

  struct RadixNode {
    std::unordered_map<uint64_t, std::unique_ptr<RadixNode>> children;
    std::unordered_map<uint32_t, WorkerStamp> workers;
  };

  bool evict_worker_recursive(RadixNode& node, uint32_t worker_id);
  size_t prune_recursive(RadixNode& node, uint64_t now_ms);

  RadixDirectoryConfig cfg_;
  mutable std::shared_mutex mu_;
  std::unique_ptr<RadixNode> root_;
  size_t node_count_ = 1;

  mutable std::atomic<uint64_t> total_lookups_{0};
  std::atomic<uint64_t> total_inserts_{0};
  mutable std::atomic<uint64_t> stale_entries_filtered_{0};
  std::atomic<uint64_t> false_positive_evictions_{0};
};

// ============================================================================
// Routing Interfaces & Policies (RoundRobin, Power-of-Two-Choices, PrefixLocality)
// ============================================================================
struct RoutingRequest {
  uint64_t request_id = 0;
  std::span<const uint64_t> prefix_block_hashes;
  uint32_t prompt_tokens = 0;
  uint64_t now_ms = 0;
  WorkerRole target_role = WorkerRole::kPrefill;
};

struct RoutingDecision {
  bool valid = false;
  uint32_t selected_worker_id = 0;
  uint32_t matched_prefix_tokens = 0;
  double expected_ttft_saving_ms = 0.0;
  double score = 0.0;
  bool shed_hotspot = false;
  bool stale_fallback_used = false;
};

class IRouter {
 public:
  virtual ~IRouter() = default;
  virtual RoutingDecision route(const RoutingRequest& req,
                                std::span<const WorkerLoadState> workers) = 0;
  virtual std::string_view name() const noexcept = 0;
};

// Policy 1: Stateless Round-Robin over healthy workers matching target_role.
class RoundRobinRouter final : public IRouter {
 public:
  RoutingDecision route(const RoutingRequest& req,
                        std::span<const WorkerLoadState> workers) override;
  std::string_view name() const noexcept override { return "round_robin"; }

 private:
  std::atomic<uint64_t> cursor_{0};
};

// Policy 2: Power-of-Two-Choices (P2C) sampling 2 healthy candidates at random
// and selecting the lower combined queue + KV pressure load.
class PowerOfTwoChoicesRouter final : public IRouter {
 public:
  explicit PowerOfTwoChoicesRouter(uint64_t seed = 0x517CC1B727220A95ULL,
                                   double kv_weight = 50.0);

  RoutingDecision route(const RoutingRequest& req,
                        std::span<const WorkerLoadState> workers) override;
  std::string_view name() const noexcept override { return "power_of_two_choices"; }

 private:
  uint64_t next_rand() noexcept;

  std::atomic<uint64_t> rng_state_;
  double kv_weight_;
};

// Policy 3: Prefix-Cache-Aware Locality Router
//
// Utility score per healthy candidate worker w:
//   Score(w) = alpha * DeltaTTFT_hit(w)
//            - beta  * QueueWait(w)
//            - gamma * KvPressure(w)
//
// Where:
//   DeltaTTFT_hit(w) = freshness_confidence(w) * matched_tokens(w) / prefill_tok_per_ms(w)
//   KvPressure(w)    = 10.0 * u_w + 100.0 * max(0, u_w - soft_kv_watermark)^2
//
// Automatically sheds hot-spots when a cached worker's queue wait or KV cache
// pressure outweighs the prefix recomputation saving, and falls back gracefully
// to the least-loaded healthy worker whenever directory entries are stale.
struct PrefixLocalityConfig {
  double alpha_ttft_saving = 1.0;
  double beta_queue_wait = 1.25;
  double gamma_kv_pressure = 1.5;
  double soft_kv_watermark = 0.75;
  double hard_kv_shed_threshold = 0.92;
};

class PrefixLocalityRouter final : public IRouter {
 public:
  PrefixLocalityRouter(DistributedRadixDirectory& directory,
                       PrefixLocalityConfig cfg = {});

  RoutingDecision route(const RoutingRequest& req,
                        std::span<const WorkerLoadState> workers) override;
  std::string_view name() const noexcept override { return "prefix_locality"; }

  // Called when a worker reports that a routed prefix block was already evicted
  // locally (stale index). Immediately invalidates the stale directory subtree
  // starting at `evicted_from_depth` while preserving intact ancestor blocks.
  void report_stale_prefix_miss(uint32_t worker_id,
                                std::span<const uint64_t> block_hashes,
                                size_t evicted_from_depth = 0);

  [[nodiscard]] uint64_t hotspot_sheds() const noexcept {
    return hotspot_sheds_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] uint64_t stale_fallbacks() const noexcept {
    return stale_fallbacks_.load(std::memory_order_relaxed);
  }

 private:
  double compute_kv_pressure(double utilization) const noexcept;

  DistributedRadixDirectory& directory_;
  PrefixLocalityConfig cfg_;
  std::atomic<uint64_t> hotspot_sheds_{0};
  std::atomic<uint64_t> stale_fallbacks_{0};
};

}  // namespace kvmesh
