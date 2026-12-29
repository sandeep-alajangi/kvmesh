#include "kvmesh/prefix_router.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>

namespace kvmesh {

namespace {

inline uint64_t splitmix64(uint64_t x) noexcept {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

inline uint64_t hash_combine(uint64_t seed, uint64_t value) noexcept {
  return splitmix64(seed ^ (value + 0x9E3779B97F4A7C15ULL + (seed << 6) + (seed >> 2)));
}

}  // namespace

std::vector<uint64_t> compute_prefix_block_hashes(std::span<const uint32_t> token_ids,
                                                  uint32_t block_size) {
  std::vector<uint64_t> out;
  if (block_size == 0 || token_ids.empty()) {
    return out;
  }
  const size_t full_blocks = token_ids.size() / block_size;
  out.reserve(full_blocks);

  uint64_t running = 0xCBF29CE484222325ULL;
  for (size_t b = 0; b < full_blocks; ++b) {
    uint64_t block_mix = running;
    const size_t base = b * block_size;
    for (size_t i = 0; i < block_size; ++i) {
      block_mix = hash_combine(block_mix, static_cast<uint64_t>(token_ids[base + i]));
    }
    running = block_mix;
    out.push_back(running);
  }
  return out;
}

// ============================================================================
// DistributedRadixDirectory
// ============================================================================
DistributedRadixDirectory::DistributedRadixDirectory(RadixDirectoryConfig cfg)
    : cfg_(cfg), root_(std::make_unique<RadixNode>()) {}

void DistributedRadixDirectory::insert_prefix(uint32_t worker_id,
                                              std::span<const uint64_t> block_hashes,
                                              uint64_t now_ms) {
  if (block_hashes.empty()) {
    return;
  }
  std::unique_lock<std::shared_mutex> lock(mu_);
  RadixNode* cur = root_.get();
  for (uint64_t bh : block_hashes) {
    auto it = cur->children.find(bh);
    if (it == cur->children.end()) {
      if (node_count_ >= cfg_.max_nodes) {
        break;
      }
      auto next = std::make_unique<RadixNode>();
      RadixNode* raw = next.get();
      cur->children.emplace(bh, std::move(next));
      ++node_count_;
      cur = raw;
    } else {
      cur = it->second.get();
    }
    cur->workers[worker_id] = WorkerStamp{.updated_ms = now_ms};
  }
  total_inserts_.fetch_add(1, std::memory_order_relaxed);
}

std::vector<PrefixMatchResult> DistributedRadixDirectory::lookup_matches(
    std::span<const uint64_t> block_hashes, uint64_t now_ms) const {
  total_lookups_.fetch_add(1, std::memory_order_relaxed);
  std::vector<PrefixMatchResult> results;
  if (block_hashes.empty()) {
    return results;
  }

  std::shared_lock<std::shared_mutex> lock(mu_);
  const RadixNode* cur = root_.get();
  std::unordered_map<uint32_t, PrefixMatchResult> best_per_worker;

  uint32_t depth = 0;
  for (uint64_t bh : block_hashes) {
    auto it = cur->children.find(bh);
    if (it == cur->children.end()) {
      break;
    }
    cur = it->second.get();
    ++depth;

    for (const auto& [worker_id, stamp] : cur->workers) {
      const uint64_t age_ms = (now_ms >= stamp.updated_ms) ? (now_ms - stamp.updated_ms) : 0ULL;
      if (age_ms > cfg_.entry_ttl_ms) {
        stale_entries_filtered_.fetch_add(1, std::memory_order_relaxed);
        continue;
      }
      double conf = 1.0;
      if (cfg_.soft_decay_tau_ms > 0 && age_ms > 0) {
        conf = std::exp(-static_cast<double>(age_ms) /
                        static_cast<double>(cfg_.soft_decay_tau_ms));
      }
      PrefixMatchResult m{};
      m.worker_id = worker_id;
      m.matched_blocks = depth;
      m.matched_tokens = depth * cfg_.block_size_tokens;
      m.freshness_confidence = conf;
      best_per_worker[worker_id] = m;
    }
  }

  results.reserve(best_per_worker.size());
  for (const auto& [_, match] : best_per_worker) {
    results.push_back(match);
  }
  std::sort(results.begin(), results.end(),
            [](const PrefixMatchResult& a, const PrefixMatchResult& b) {
              if (a.matched_tokens != b.matched_tokens) {
                return a.matched_tokens > b.matched_tokens;
              }
              return a.freshness_confidence > b.freshness_confidence;
            });
  return results;
}

void DistributedRadixDirectory::invalidate_prefix(uint32_t worker_id,
                                                  std::span<const uint64_t> block_hashes) {
  if (block_hashes.empty()) {
    return;
  }
  std::unique_lock<std::shared_mutex> lock(mu_);
  RadixNode* cur = root_.get();
  bool removed_any = false;
  for (uint64_t bh : block_hashes) {
    auto it = cur->children.find(bh);
    if (it == cur->children.end()) {
      break;
    }
    cur = it->second.get();
    if (cur->workers.erase(worker_id) > 0) {
      removed_any = true;
    }
  }
  if (removed_any) {
    false_positive_evictions_.fetch_add(1, std::memory_order_relaxed);
  }
}

void DistributedRadixDirectory::evict_worker_recursive(RadixNode& node, uint32_t worker_id) {
  node.workers.erase(worker_id);
  for (auto it = node.children.begin(); it != node.children.end();) {
    evict_worker_recursive(*it->second, worker_id);
    if (it->second->workers.empty() && it->second->children.empty()) {
      it = node.children.erase(it);
      if (node_count_ > 1) {
        --node_count_;
      }
    } else {
      ++it;
    }
  }
}

void DistributedRadixDirectory::evict_worker(uint32_t worker_id) {
  std::unique_lock<std::shared_mutex> lock(mu_);
  evict_worker_recursive(*root_, worker_id);
}

size_t DistributedRadixDirectory::prune_recursive(RadixNode& node, uint64_t now_ms) {
  size_t pruned = 0;
  for (auto wit = node.workers.begin(); wit != node.workers.end();) {
    const uint64_t age_ms =
        (now_ms >= wit->second.updated_ms) ? (now_ms - wit->second.updated_ms) : 0ULL;
    if (age_ms > cfg_.entry_ttl_ms) {
      wit = node.workers.erase(wit);
      ++pruned;
    } else {
      ++wit;
    }
  }
  for (auto cit = node.children.begin(); cit != node.children.end();) {
    pruned += prune_recursive(*cit->second, now_ms);
    if (cit->second->workers.empty() && cit->second->children.empty()) {
      cit = node.children.erase(cit);
      if (node_count_ > 1) {
        --node_count_;
      }
    } else {
      ++cit;
    }
  }
  return pruned;
}

size_t DistributedRadixDirectory::prune_expired(uint64_t now_ms) {
  std::unique_lock<std::shared_mutex> lock(mu_);
  return prune_recursive(*root_, now_ms);
}

DirectoryStatsSnapshot DistributedRadixDirectory::stats() const noexcept {
  DirectoryStatsSnapshot s{};
  s.total_lookups = total_lookups_.load(std::memory_order_relaxed);
  s.total_inserts = total_inserts_.load(std::memory_order_relaxed);
  s.stale_entries_filtered = stale_entries_filtered_.load(std::memory_order_relaxed);
  s.false_positive_evictions = false_positive_evictions_.load(std::memory_order_relaxed);
  {
    std::shared_lock<std::shared_mutex> lock(mu_);
    s.active_nodes = node_count_;
  }
  return s;
}

// ============================================================================
// RoundRobinRouter
// ============================================================================
RoutingDecision RoundRobinRouter::route(const RoutingRequest& req,
                                        std::span<const WorkerLoadState> workers) {
  std::vector<const WorkerLoadState*> candidates;
  candidates.reserve(workers.size());
  for (const auto& w : workers) {
    if (w.healthy && w.role == req.target_role) {
      candidates.push_back(&w);
    }
  }
  if (candidates.empty()) {
    return RoutingDecision{};
  }
  const uint64_t idx = cursor_.fetch_add(1, std::memory_order_relaxed) % candidates.size();
  const WorkerLoadState* chosen = candidates[idx];

  RoutingDecision d{};
  d.valid = true;
  d.selected_worker_id = chosen->worker_id;
  d.score = -chosen->estimated_queue_wait_ms;
  return d;
}

// ============================================================================
// PowerOfTwoChoicesRouter
// ============================================================================
PowerOfTwoChoicesRouter::PowerOfTwoChoicesRouter(uint64_t seed, double kv_weight)
    : rng_state_(seed), kv_weight_(kv_weight) {}

uint64_t PowerOfTwoChoicesRouter::next_rand() noexcept {
  uint64_t prev = rng_state_.load(std::memory_order_relaxed);
  while (true) {
    const uint64_t next = splitmix64(prev);
    if (rng_state_.compare_exchange_weak(prev, next, std::memory_order_relaxed)) {
      return next;
    }
  }
}

RoutingDecision PowerOfTwoChoicesRouter::route(const RoutingRequest& req,
                                               std::span<const WorkerLoadState> workers) {
  std::vector<const WorkerLoadState*> candidates;
  candidates.reserve(workers.size());
  for (const auto& w : workers) {
    if (w.healthy && w.role == req.target_role) {
      candidates.push_back(&w);
    }
  }
  if (candidates.empty()) {
    return RoutingDecision{};
  }

  auto load_cost = [&](const WorkerLoadState* w) {
    return w->estimated_queue_wait_ms + kv_weight_ * w->kv_cache_utilization;
  };

  const WorkerLoadState* chosen = candidates[0];
  if (candidates.size() >= 2) {
    const size_t i = static_cast<size_t>(next_rand() % candidates.size());
    size_t j = static_cast<size_t>(next_rand() % (candidates.size() - 1));
    if (j >= i) {
      ++j;
    }
    chosen = (load_cost(candidates[i]) <= load_cost(candidates[j])) ? candidates[i]
                                                                    : candidates[j];
  }

  RoutingDecision d{};
  d.valid = true;
  d.selected_worker_id = chosen->worker_id;
  d.score = -load_cost(chosen);
  return d;
}

// ============================================================================
// PrefixLocalityRouter
// ============================================================================
PrefixLocalityRouter::PrefixLocalityRouter(DistributedRadixDirectory& directory,
                                           PrefixLocalityConfig cfg)
    : directory_(directory), cfg_(cfg) {}

double PrefixLocalityRouter::compute_kv_pressure(double utilization) const noexcept {
  const double u = std::clamp(utilization, 0.0, 1.0);
  const double excess = std::max(0.0, u - cfg_.soft_kv_watermark);
  return 10.0 * u + 100.0 * excess * excess;
}

void PrefixLocalityRouter::report_stale_prefix_miss(
    uint32_t worker_id, std::span<const uint64_t> block_hashes) {
  directory_.invalidate_prefix(worker_id, block_hashes);
  stale_fallbacks_.fetch_add(1, std::memory_order_relaxed);
}

RoutingDecision PrefixLocalityRouter::route(const RoutingRequest& req,
                                            std::span<const WorkerLoadState> workers) {
  std::vector<const WorkerLoadState*> candidates;
  candidates.reserve(workers.size());
  for (const auto& w : workers) {
    if (w.healthy && w.role == req.target_role) {
      candidates.push_back(&w);
    }
  }
  if (candidates.empty()) {
    return RoutingDecision{};
  }

  const auto matches = directory_.lookup_matches(req.prefix_block_hashes, req.now_ms);
  std::unordered_map<uint32_t, PrefixMatchResult> match_map;
  match_map.reserve(matches.size());
  for (const auto& m : matches) {
    match_map.emplace(m.worker_id, m);
  }

  // Track which healthy worker has the highest pure prefix hit so we can detect
  // when load / KV pressure causes intentional hot-spot shedding.
  const WorkerLoadState* top_prefix_worker = nullptr;
  uint32_t max_matched_tokens = 0;
  for (const WorkerLoadState* w : candidates) {
    auto it = match_map.find(w->worker_id);
    if (it != match_map.end() && it->second.matched_tokens > max_matched_tokens) {
      max_matched_tokens = it->second.matched_tokens;
      top_prefix_worker = w;
    }
  }

  const WorkerLoadState* best_worker = nullptr;
  double best_score = -std::numeric_limits<double>::infinity();
  uint32_t best_matched_tokens = 0;
  double best_ttft_saving = 0.0;

  for (const WorkerLoadState* w : candidates) {
    uint32_t matched_tokens = 0;
    double confidence = 0.0;
    auto it = match_map.find(w->worker_id);
    if (it != match_map.end()) {
      matched_tokens = std::min(it->second.matched_tokens, req.prompt_tokens);
      confidence = it->second.freshness_confidence;
    }

    const double prefill_rate = std::max(w->prefill_tokens_per_ms, 1e-3);
    const double delta_ttft_ms =
        confidence * (static_cast<double>(matched_tokens) / prefill_rate);
    const double kv_pressure = compute_kv_pressure(w->kv_cache_utilization);

    // Hard KV threshold penalty prevents routing to an OOM-bound worker even on
    // a full prefix hit.
    double hard_penalty = 0.0;
    if (w->kv_cache_utilization >= cfg_.hard_kv_shed_threshold) {
      hard_penalty = 1e4 * (w->kv_cache_utilization - cfg_.hard_kv_shed_threshold + 0.01);
    }

    const double score = cfg_.alpha_ttft_saving * delta_ttft_ms -
                         cfg_.beta_queue_wait * w->estimated_queue_wait_ms -
                         cfg_.gamma_kv_pressure * kv_pressure - hard_penalty;

    if (score > best_score) {
      best_score = score;
      best_worker = w;
      best_matched_tokens = matched_tokens;
      best_ttft_saving = delta_ttft_ms;
    }
  }

  RoutingDecision d{};
  d.valid = (best_worker != nullptr);
  if (!d.valid) {
    return d;
  }
  d.selected_worker_id = best_worker->worker_id;
  d.matched_prefix_tokens = best_matched_tokens;
  d.expected_ttft_saving_ms = best_ttft_saving;
  d.score = best_score;

  if (top_prefix_worker != nullptr &&
      top_prefix_worker->worker_id != best_worker->worker_id &&
      max_matched_tokens > best_matched_tokens) {
    d.shed_hotspot = true;
    hotspot_sheds_.fetch_add(1, std::memory_order_relaxed);
  }

  if (matches.empty() && !req.prefix_block_hashes.empty()) {
    d.stale_fallback_used = true;
    stale_fallbacks_.fetch_add(1, std::memory_order_relaxed);
  }
  return d;
}

}  // namespace kvmesh
