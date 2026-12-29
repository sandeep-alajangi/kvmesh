#include "kvmesh/prefix_router.hpp"
#include "test_framework.hpp"

#include <atomic>
#include <thread>
#include <vector>

using namespace kvmesh;

namespace {

std::vector<uint32_t> make_prompt_tokens(uint32_t shared_prefix_len,
                                         uint32_t suffix_len,
                                         uint32_t prefix_id,
                                         uint32_t turn_id) {
  std::vector<uint32_t> toks;
  toks.reserve(shared_prefix_len + suffix_len);
  for (uint32_t i = 0; i < shared_prefix_len; ++i) {
    toks.push_back(prefix_id * 100000u + i + 1u);
  }
  for (uint32_t i = 0; i < suffix_len; ++i) {
    toks.push_back(9000000u + turn_id * 10000u + i);
  }
  return toks;
}

std::vector<WorkerLoadState> make_workers(uint32_t count) {
  std::vector<WorkerLoadState> w(count);
  for (uint32_t i = 0; i < count; ++i) {
    w[i].worker_id = i;
    w[i].role = WorkerRole::kPrefill;
    w[i].healthy = true;
    w[i].estimated_queue_wait_ms = 2.0;
    w[i].kv_cache_utilization = 0.25;
    w[i].prefill_tokens_per_ms = 40.0;
  }
  return w;
}

}  // namespace

KVMESH_TEST(radix_longest_prefix_and_partial_match) {
  RadixDirectoryConfig cfg{};
  cfg.block_size_tokens = 16;
  cfg.entry_ttl_ms = 30000;
  DistributedRadixDirectory dir(cfg);

  // Shared system prompt (2048 tokens) + Turn 1 (512 tokens) on worker 1.
  auto turn1 = make_prompt_tokens(2048, 512, /*prefix_id=*/1, /*turn_id=*/1);
  auto turn1_blocks = compute_prefix_block_hashes(turn1, 16);
  KVMESH_CHECK_EQ(turn1_blocks.size(), 160u);
  dir.insert_prefix(/*worker_id=*/1, turn1_blocks, /*now_ms=*/1000);

  // Worker 2 holds only the 2048-token system prompt.
  auto sys_only = make_prompt_tokens(2048, 0, /*prefix_id=*/1, /*turn_id=*/0);
  auto sys_blocks = compute_prefix_block_hashes(sys_only, 16);
  dir.insert_prefix(/*worker_id=*/2, sys_blocks, /*now_ms=*/1000);

  // Turn 2 extends Turn 1 with 256 more tokens -> worker 1 matches 2560 tokens,
  // worker 2 matches 2048 tokens.
  auto turn2 = turn1;
  for (uint32_t i = 0; i < 256; ++i) {
    turn2.push_back(777777u + i);
  }
  auto turn2_blocks = compute_prefix_block_hashes(turn2, 16);
  const auto matches = dir.lookup_matches(turn2_blocks, /*now_ms=*/1050);

  KVMESH_CHECK_EQ(matches.size(), 2u);
  KVMESH_CHECK_EQ(matches[0].worker_id, 1u);
  KVMESH_CHECK_EQ(matches[0].matched_tokens, 2560u);
  KVMESH_CHECK_EQ(matches[1].worker_id, 2u);
  KVMESH_CHECK_EQ(matches[1].matched_tokens, 2048u);
}

KVMESH_TEST(prefix_locality_router_affinity) {
  DistributedRadixDirectory dir(RadixDirectoryConfig{.block_size_tokens = 16, .entry_ttl_ms = 30000});
  PrefixLocalityRouter router(dir);
  RoundRobinRouter rr;

  auto workers = make_workers(8);
  auto prompt = make_prompt_tokens(2048, 128, /*prefix_id=*/7, /*turn_id=*/1);
  auto blocks = compute_prefix_block_hashes(prompt, 16);
  dir.insert_prefix(/*worker_id=*/5, blocks, /*now_ms=*/100);

  int locality_hits = 0;
  int rr_hits = 0;
  for (uint64_t r = 0; r < 16; ++r) {
    RoutingRequest req{};
    req.request_id = r;
    req.prefix_block_hashes = blocks;
    req.prompt_tokens = static_cast<uint32_t>(prompt.size());
    req.now_ms = 150 + r;
    req.target_role = WorkerRole::kPrefill;

    const auto d_loc = router.route(req, workers);
    KVMESH_CHECK(d_loc.valid);
    if (d_loc.selected_worker_id == 5u) {
      ++locality_hits;
      KVMESH_CHECK_EQ(d_loc.matched_prefix_tokens, 2176u);
      KVMESH_CHECK(d_loc.expected_ttft_saving_ms > 50.0);
    }

    const auto d_rr = rr.route(req, workers);
    if (d_rr.selected_worker_id == 5u) {
      ++rr_hits;
    }
  }

  KVMESH_CHECK_EQ(locality_hits, 16);
  KVMESH_CHECK_EQ(rr_hits, 2);  // 16 / 8 = 2
}

KVMESH_TEST(hotspot_shedding_under_queue_and_kv_pressure) {
  DistributedRadixDirectory dir(RadixDirectoryConfig{.block_size_tokens = 16, .entry_ttl_ms = 30000});
  PrefixLocalityConfig cfg{};
  cfg.alpha_ttft_saving = 1.0;
  cfg.beta_queue_wait = 1.25;
  cfg.gamma_kv_pressure = 1.5;
  cfg.soft_kv_watermark = 0.75;
  cfg.hard_kv_shed_threshold = 0.92;
  PrefixLocalityRouter router(dir, cfg);

  auto workers = make_workers(4);
  auto hot_prompt = make_prompt_tokens(2048, 0, /*prefix_id=*/42, /*turn_id=*/0);
  auto hot_blocks = compute_prefix_block_hashes(hot_prompt, 16);
  dir.insert_prefix(/*worker_id=*/0, hot_blocks, /*now_ms=*/1000);

  // Worker 0 is mildly loaded -> affinity wins (DeltaTTFT ~ 51.2ms vs QueueWait ~ 5ms).
  workers[0].estimated_queue_wait_ms = 5.0;
  workers[1].estimated_queue_wait_ms = 1.0;

  RoutingRequest req{};
  req.request_id = 1;
  req.prefix_block_hashes = hot_blocks;
  req.prompt_tokens = 2048;
  req.now_ms = 1010;
  req.target_role = WorkerRole::kPrefill;

  auto d1 = router.route(req, workers);
  KVMESH_CHECK_EQ(d1.selected_worker_id, 0u);
  KVMESH_CHECK(!d1.shed_hotspot);

  // Now spike worker 0's queue wait to 80 ms -> beta * 80 = 100 > alpha * 51.2 -> shed!
  workers[0].estimated_queue_wait_ms = 80.0;
  workers[2].estimated_queue_wait_ms = 0.5;
  workers[2].kv_cache_utilization = 0.10;

  auto d2 = router.route(req, workers);
  KVMESH_CHECK(d2.valid);
  KVMESH_CHECK_EQ(d2.selected_worker_id, 2u);
  KVMESH_CHECK(d2.shed_hotspot);
  KVMESH_CHECK(router.hotspot_sheds() >= 1ULL);

  // Reset worker 0's queue wait, but push KV utilization past hard shed threshold (0.95).
  workers[0].estimated_queue_wait_ms = 1.0;
  workers[0].kv_cache_utilization = 0.95;
  auto d3 = router.route(req, workers);
  KVMESH_CHECK(d3.valid);
  KVMESH_CHECK(d3.selected_worker_id != 0u);
  KVMESH_CHECK(d3.shed_hotspot);
}

KVMESH_TEST(stale_index_ttl_and_false_positive_graceful_fallback) {
  RadixDirectoryConfig dcfg{};
  dcfg.block_size_tokens = 16;
  dcfg.entry_ttl_ms = 5000;
  dcfg.soft_decay_tau_ms = 2500;
  DistributedRadixDirectory dir(dcfg);
  PrefixLocalityRouter router(dir);

  auto workers = make_workers(4);
  workers[0].estimated_queue_wait_ms = 10.0;
  workers[1].estimated_queue_wait_ms = 10.0;
  workers[2].estimated_queue_wait_ms = 1.0;  // Least loaded worker
  workers[2].kv_cache_utilization = 0.10;
  workers[3].estimated_queue_wait_ms = 10.0;

  auto prompt = make_prompt_tokens(1024, 0, /*prefix_id=*/9, /*turn_id=*/0);
  auto blocks = compute_prefix_block_hashes(prompt, 16);
  dir.insert_prefix(/*worker_id=*/0, blocks, /*now_ms=*/1000);

  // Past hard TTL (1000 + 6000 > 5000) -> stale entry filtered, graceful fallback to worker 2.
  RoutingRequest expired_req{};
  expired_req.request_id = 10;
  expired_req.prefix_block_hashes = blocks;
  expired_req.prompt_tokens = 1024;
  expired_req.now_ms = 7000;
  expired_req.target_role = WorkerRole::kPrefill;

  auto d_expired = router.route(expired_req, workers);
  KVMESH_CHECK(d_expired.valid);
  KVMESH_CHECK_EQ(d_expired.selected_worker_id, 2u);
  KVMESH_CHECK(d_expired.stale_fallback_used);
  KVMESH_CHECK(dir.stats().stale_entries_filtered > 0ULL);

  // Prune removes expired radix nodes cleanly.
  const size_t pruned = dir.prune_expired(7000);
  KVMESH_CHECK(pruned > 0u);
  KVMESH_CHECK_EQ(dir.stats().active_nodes, 1u);  // Only root left

  // Test explicit stale-index false-positive invalidation.
  dir.insert_prefix(/*worker_id=*/1, blocks, /*now_ms=*/8000);
  RoutingRequest fresh_req = expired_req;
  fresh_req.now_ms = 8100;
  auto d_hit = router.route(fresh_req, workers);
  KVMESH_CHECK_EQ(d_hit.selected_worker_id, 1u);

  router.report_stale_prefix_miss(/*worker_id=*/1, blocks);
  auto d_after_miss = router.route(fresh_req, workers);
  KVMESH_CHECK_EQ(d_after_miss.selected_worker_id, 2u);
  // Once invalidated and pruned, subsequent lookup is a clean miss (not a TTL-stale hit).
  KVMESH_CHECK(!d_after_miss.stale_fallback_used);
  KVMESH_CHECK(router.stale_fallbacks() >= 2ULL);
  KVMESH_CHECK_EQ(dir.stats().false_positive_evictions, 1ULL);
}

KVMESH_TEST(radix_causal_prefix_hole_and_subtree_invalidation) {
  RadixDirectoryConfig dcfg{};
  dcfg.block_size_tokens = 16;
  dcfg.entry_ttl_ms = 5000;
  DistributedRadixDirectory dir(dcfg);

  // Build 4-block prefix [B0, B1, B2, B3] (64 tokens).
  auto toks = make_prompt_tokens(64, 0, /*prefix_id=*/55, /*turn_id=*/0);
  auto blocks = compute_prefix_block_hashes(toks, 16);
  KVMESH_CHECK_EQ(blocks.size(), 4u);

  // 1. Monotonic timestamp guard: out-of-order stale gossip (t=500 after t=2000)
  // must NOT regress timestamp and prematurely expire the prefix.
  dir.insert_prefix(/*worker_id=*/1, blocks, /*now_ms=*/2000);
  dir.insert_prefix(/*worker_id=*/1, blocks, /*now_ms=*/500);
  auto m_mono = dir.lookup_matches(blocks, /*now_ms=*/6500);  // 6500-2000=4500 <= 5000!
  KVMESH_CHECK_EQ(m_mono.size(), 1u);
  KVMESH_CHECK_EQ(m_mono[0].matched_tokens, 64u);

  // 2. Partial subtree eviction from depth=2 preserves intact ancestors [B0, B1]
  // (32 tokens) while pruning orphaned tail nodes [B2, B3] from active_nodes!
  const size_t nodes_before = dir.stats().active_nodes;
  dir.invalidate_prefix(/*worker_id=*/1, blocks, /*evicted_from_depth=*/2);
  KVMESH_CHECK(dir.stats().active_nodes < nodes_before);
  auto m_partial = dir.lookup_matches(blocks, /*now_ms=*/6500);
  KVMESH_CHECK_EQ(m_partial.size(), 1u);
  KVMESH_CHECK_EQ(m_partial[0].matched_blocks, 2u);
  KVMESH_CHECK_EQ(m_partial[0].matched_tokens, 32u);

  // 3. Causal prefix hole: if a worker only holds blocks starting after an
  // expired ancestor, lookup_matches MUST stop at the first expired/missing block.
  dir.insert_prefix(/*worker_id=*/2, std::span<const uint64_t>(blocks.data(), 2), /*now_ms=*/1000);
  // At t=6500, worker 2's B0/B1 are expired (age=5500 > 5000); had_stale_entry must be true.
  bool saw_stale = false;
  auto m_hole = dir.lookup_matches(blocks, /*now_ms=*/6500, &saw_stale);
  KVMESH_CHECK(saw_stale);
  KVMESH_CHECK_EQ(m_hole.size(), 1u);  // Only worker 1 remains valid
  KVMESH_CHECK_EQ(m_hole[0].worker_id, 1u);

  // 4. Clean cold miss on unseen prompt does NOT set stale_fallback_used, and
  // prompt_tokens == 0 defaults to block_hashes.size() * block_size.
  PrefixLocalityRouter router(dir);
  auto workers = make_workers(4);
  auto unseen = compute_prefix_block_hashes(make_prompt_tokens(64, 0, 999, 0), 16);
  RoutingRequest cold_req{};
  cold_req.request_id = 500;
  cold_req.prefix_block_hashes = unseen;
  cold_req.prompt_tokens = 0;  // Default to 4 * 16 = 64
  cold_req.now_ms = 6500;
  cold_req.target_role = WorkerRole::kPrefill;
  const auto d_cold = router.route(cold_req, workers);
  KVMESH_CHECK(d_cold.valid);
  KVMESH_CHECK(!d_cold.stale_fallback_used);

  RoutingRequest zero_tok_hit{};
  zero_tok_hit.request_id = 501;
  zero_tok_hit.prefix_block_hashes = blocks;
  zero_tok_hit.prompt_tokens = 0;  // Should still recognize worker 1's 32-token hit!
  zero_tok_hit.now_ms = 6500;
  zero_tok_hit.target_role = WorkerRole::kPrefill;
  const auto d_zero = router.route(zero_tok_hit, workers);
  KVMESH_CHECK_EQ(d_zero.selected_worker_id, 1u);
  KVMESH_CHECK_EQ(d_zero.matched_prefix_tokens, 32u);
}

KVMESH_TEST(p2c_and_multithreaded_directory_tsan_stress) {
  DistributedRadixDirectory dir(RadixDirectoryConfig{.block_size_tokens = 16, .entry_ttl_ms = 10000});
  PrefixLocalityRouter loc_router(dir);
  PowerOfTwoChoicesRouter p2c_router;

  auto workers = make_workers(8);
  workers[0].estimated_queue_wait_ms = 50.0;
  workers[0].kv_cache_utilization = 0.90;
  workers[1].estimated_queue_wait_ms = 1.0;
  workers[1].kv_cache_utilization = 0.10;

  // Verify P2C rarely picks the heavily overloaded worker 0 compared to lightly loaded workers.
  int w0_picks = 0;
  for (uint64_t i = 0; i < 400; ++i) {
    RoutingRequest req{};
    req.request_id = i;
    req.target_role = WorkerRole::kPrefill;
    auto d = p2c_router.route(req, workers);
    KVMESH_CHECK(d.valid);
    if (d.selected_worker_id == 0u) {
      ++w0_picks;
    }
  }
  // Probability of picking the strictly worst worker out of 8 in P2C is 0!
  KVMESH_CHECK_EQ(w0_picks, 0);

  // Multi-threaded concurrent insert / lookup / prune / evict under TSan.
  std::vector<std::vector<uint64_t>> sample_prefixes;
  for (uint32_t p = 0; p < 8; ++p) {
    auto toks = make_prompt_tokens(256, 64, p + 1, 1);
    sample_prefixes.push_back(compute_prefix_block_hashes(toks, 16));
  }

  std::atomic<bool> done{false};
  std::thread writer([&]() {
    for (uint64_t step = 0; step < 300; ++step) {
      const uint32_t w = static_cast<uint32_t>(step % 8);
      const size_t p = static_cast<size_t>(step % sample_prefixes.size());
      dir.insert_prefix(w, sample_prefixes[p], 1000 + step * 50);
      if (step % 40 == 0) {
        (void)dir.prune_expired(1000 + step * 50);
      }
      if (step % 75 == 0) {
        dir.evict_worker(w);
      }
    }
    done.store(true, std::memory_order_release);
  });

  std::vector<std::thread> readers;
  std::atomic<uint64_t> routed{0};
  for (int r = 0; r < 4; ++r) {
    readers.emplace_back([&, r]() {
      uint64_t i = 0;
      while (!done.load(std::memory_order_acquire) || i < 100) {
        RoutingRequest req{};
        req.request_id = static_cast<uint64_t>(r) * 10000 + i;
        req.prefix_block_hashes = sample_prefixes[i % sample_prefixes.size()];
        req.prompt_tokens = 320;
        req.now_ms = 1000 + i * 20;
        req.target_role = WorkerRole::kPrefill;
        auto d = loc_router.route(req, workers);
        if (d.valid) {
          routed.fetch_add(1, std::memory_order_relaxed);
        }
        ++i;
      }
    });
  }

  writer.join();
  for (auto& t : readers) {
    t.join();
  }
  KVMESH_CHECK(routed.load() >= 400ULL);
}

int main() {
  return kvmesh::test::run_all_tests();
}
