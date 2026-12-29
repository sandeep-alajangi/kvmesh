#include "kvmesh/tiered_kv_store.hpp"
#include "test_framework.hpp"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <thread>
#include <vector>

using namespace kvmesh;
using namespace std::chrono_literals;

namespace {

std::vector<uint8_t> make_kv_block(size_t bytes, uint64_t key) {
  std::vector<uint8_t> out(bytes);
  uint64_t x = key * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
  for (size_t i = 0; i < bytes; ++i) {
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    out[i] = static_cast<uint8_t>((x * 0x2545F4914F6CDD1DULL) >> 56);
  }
  return out;
}

}  // namespace

KVMESH_TEST(analytical_crossover_prompt_length_model) {
  // Regime B: Small model on fast GPU vs moderate NVMe -> short prompts are
  // faster to recompute, long prompts hit O(L^2) attention and prefer prefetch!
  PrefetchRecomputeParams p{};
  p.geometry = ModelKvGeometry::qwen2_5_1_5b();  // 28,672 B/tok total KV
  p.d_model = 1536;
  p.active_params = 1.54e9;
  p.sustained_gpu_flops = 300e12;   // 300 TF/s (e.g., H100 sustained)
  p.tier_bandwidth_bps = 2.0e9;     // 2 GB/s NVMe
  p.io_fixed_overhead_s = 150e-6;
  p.comp_fixed_overhead_s = 20e-6;

  PrefetchVsRecomputeModel model(p);
  const double l_star = model.crossover_prompt_length();
  KVMESH_CHECK(l_star > 500.0 && l_star < 50000.0);

  const uint32_t below = static_cast<uint32_t>(l_star * 0.5);
  const uint32_t above = static_cast<uint32_t>(l_star * 1.5);
  KVMESH_CHECK(!model.should_prefetch(below));
  KVMESH_CHECK(model.should_prefetch(above));

  // Verify T_fetch(L*) ~= T_recompute(L*) at the computed crossover.
  const uint32_t l_int = static_cast<uint32_t>(l_star);
  KVMESH_CHECK_NEAR(model.fetch_time_ms(l_int), model.recompute_time_ms(l_int), 0.15);

  // Regime A: Large 70B model on fast NVMe -> recomputing linear FLOPs is
  // immediately expensive, so L* is very small (just overcoming fixed I/O latency).
  PrefetchRecomputeParams p70{};
  p70.geometry = ModelKvGeometry::llama3_70b();
  p70.d_model = 8192;
  p70.active_params = 70e9;
  p70.sustained_gpu_flops = 300e12;
  p70.tier_bandwidth_bps = 6.0e9;
  p70.io_fixed_overhead_s = 120e-6;
  p70.comp_fixed_overhead_s = 20e-6;
  PrefetchVsRecomputeModel m70(p70);
  const double l70 = m70.crossover_prompt_length();
  KVMESH_CHECK(l70 < 20.0);
  KVMESH_CHECK(m70.should_prefetch(128));

  std::cout << "  [info] Qwen2.5-1.5B@2GB/s NVMe L*=" << l_star
            << " tokens; Llama-3-70B@6GB/s NVMe L*=" << l70 << " tokens\n";
}

KVMESH_TEST(bit_exact_3tier_demotion_promotion_and_teardown) {
  std::filesystem::path nvme_dir;
  {
    TieredKvConfig cfg{};
    cfg.kv_block_bytes = 64 * 1024;
    cfg.tier0_capacity_bytes = 2 * cfg.kv_block_bytes;  // 2 blocks in Tier 0
    cfg.tier1_capacity_bytes = 2 * cfg.kv_block_bytes;  // 2 blocks in Tier 1
    cfg.tier2_capacity_bytes = 8 * cfg.kv_block_bytes;  // 8 blocks in Tier 2
    cfg.tier0_high_watermark = 1.0;
    cfg.tier1_high_watermark = 1.0;
    cfg.remove_nvme_dir_on_destroy = true;

    TieredKvStore store(cfg);
    nvme_dir = store.nvme_backing_dir();
    KVMESH_CHECK(std::filesystem::exists(nvme_dir));

    std::vector<std::vector<uint8_t>> expected;
    for (uint64_t k = 0; k < 6; ++k) {
      auto blk = make_kv_block(cfg.kv_block_bytes, k + 10);
      KVMESH_CHECK(store.put(k, blk));
      expected.push_back(std::move(blk));
    }

    // LRU order: 4, 5 in Tier 0; 2, 3 in Tier 1; 0, 1 in Tier 2 NVMe.
    KVMESH_CHECK(store.locate(5) == KvTier::kTier0Device);
    KVMESH_CHECK(store.locate(4) == KvTier::kTier0Device);
    KVMESH_CHECK(store.locate(3) == KvTier::kTier1HostRam);
    KVMESH_CHECK(store.locate(2) == KvTier::kTier1HostRam);
    KVMESH_CHECK(store.locate(1) == KvTier::kTier2Nvme);
    KVMESH_CHECK(store.locate(0) == KvTier::kTier2Nvme);

    const auto st1 = store.stats();
    KVMESH_CHECK_EQ(st1.demotions_0_to_1, 4ULL);
    KVMESH_CHECK_EQ(st1.demotions_1_to_2, 2ULL);

    // Fetch key 0 from Tier 2 NVMe with promotion -> must be bit-exact and move to Tier 0.
    auto r0 = store.get(0, /*promote_to_tier0=*/true);
    KVMESH_CHECK(r0.found);
    KVMESH_CHECK(r0.hit_tier == KvTier::kTier2Nvme);
    KVMESH_CHECK(r0.data == expected[0]);
    KVMESH_CHECK(store.locate(0) == KvTier::kTier0Device);

    // Subsequent fetch of key 0 must now hit Tier 0 Device!
    auto r0_hot = store.get(0, /*promote_to_tier0=*/true);
    KVMESH_CHECK(r0_hot.found);
    KVMESH_CHECK(r0_hot.hit_tier == KvTier::kTier0Device);
    KVMESH_CHECK(r0_hot.data == expected[0]);

    // Fetch key 3 from Tier 1 Host RAM -> bit-exact and promotes to Tier 0.
    auto r3 = store.get(3, /*promote_to_tier0=*/true);
    KVMESH_CHECK(r3.found);
    KVMESH_CHECK(r3.hit_tier == KvTier::kTier1HostRam);
    KVMESH_CHECK(r3.data == expected[3]);
    KVMESH_CHECK(store.locate(3) == KvTier::kTier0Device);

    // Verify explicit demote_once transitions Tier 0 -> Tier 1 -> Tier 2.
    KVMESH_CHECK(store.demote_once(3));
    KVMESH_CHECK(store.locate(3) == KvTier::kTier1HostRam);
    KVMESH_CHECK(store.demote_once(3));
    KVMESH_CHECK(store.locate(3) == KvTier::kTier2Nvme);

    KVMESH_CHECK_EQ(store.stats().nvme_crc_errors, 0ULL);
  }

  // Verify RAII cleanup removed temporary NVMe directory cleanly.
  KVMESH_CHECK(!std::filesystem::exists(nvme_dir));
}

KVMESH_TEST(async_lookahead_prefetch_latency_gain) {
  TieredKvConfig cfg{};
  cfg.kv_block_bytes = 256 * 1024;  // 256 KiB per block
  cfg.tier0_capacity_bytes = 16 * cfg.kv_block_bytes;  // 4 MiB Tier 0
  cfg.tier1_capacity_bytes = 4 * cfg.kv_block_bytes;   // 1 MiB Tier 1
  cfg.tier2_capacity_bytes = 64 * cfg.kv_block_bytes;  // 16 MiB Tier 2 NVMe
  cfg.tier0_high_watermark = 1.0;
  cfg.tier1_high_watermark = 1.0;
  cfg.bypass_os_page_cache = true;
  cfg.remove_nvme_dir_on_destroy = true;

  TieredKvStore store(cfg);

  // Insert 48 blocks: keys 0..27 spill all the way into Tier 2 NVMe!
  std::vector<std::vector<uint8_t>> payloads(48);
  for (uint64_t k = 0; k < 48; ++k) {
    payloads[k] = make_kv_block(cfg.kv_block_bytes, k + 1000);
    KVMESH_CHECK(store.put(k, payloads[k]));
  }
  for (uint64_t k = 0; k < 24; ++k) {
    KVMESH_CHECK(store.locate(k) == KvTier::kTier2Nvme);
  }

  // Measure cold NVMe Tier 2 fetches on keys 0..11 (no promotion so Tier 0 stays clear).
  double cold_nvme_us = 0.0;
  for (uint64_t k = 0; k < 12; ++k) {
    auto res = store.get(k, /*promote_to_tier0=*/false);
    KVMESH_CHECK(res.found);
    KVMESH_CHECK(res.hit_tier == KvTier::kTier2Nvme);
    KVMESH_CHECK(res.data == payloads[k]);
    cold_nvme_us += res.latency_us;
  }
  cold_nvme_us /= 12.0;

  // Trigger async lookahead prefetch on keys 12..23 (plus duplicate submissions to test dedup).
  std::vector<uint64_t> prefetch_keys;
  for (uint64_t k = 12; k < 24; ++k) {
    prefetch_keys.push_back(k);
  }
  store.prefetch_batch_async(prefetch_keys);
  store.prefetch_async(12);  // Duplicate should dedup cleanly if still in-flight
  KVMESH_CHECK(store.wait_all_prefetches(5000ms));

  double prefetched_us = 0.0;
  for (uint64_t k = 12; k < 24; ++k) {
    auto res = store.get(k, /*promote_to_tier0=*/true);
    KVMESH_CHECK(res.found);
    KVMESH_CHECK(res.hit_tier == KvTier::kTier0Device);
    KVMESH_CHECK(res.data == payloads[k]);
    prefetched_us += res.latency_us;
  }
  prefetched_us /= 12.0;

  const auto st = store.stats();
  KVMESH_CHECK(st.async_prefetches_completed >= 12ULL);
  KVMESH_CHECK(prefetched_us < cold_nvme_us);

  std::cout << "  [info] 256KiB KV block: cold_nvme_avg=" << cold_nvme_us
            << "us vs prefetched_tier0_avg=" << prefetched_us
            << "us (" << (cold_nvme_us / std::max(prefetched_us, 0.01)) << "x faster)\n";
}

KVMESH_TEST(concurrent_tier_eviction_and_prefetch_tsan) {
  TieredKvConfig cfg{};
  cfg.kv_block_bytes = 16 * 1024;
  cfg.tier0_capacity_bytes = 4 * cfg.kv_block_bytes;
  cfg.tier1_capacity_bytes = 4 * cfg.kv_block_bytes;
  cfg.tier2_capacity_bytes = 16 * cfg.kv_block_bytes;
  cfg.tier0_high_watermark = 1.0;
  cfg.tier1_high_watermark = 1.0;
  cfg.bypass_os_page_cache = false;

  TieredKvStore store(cfg);
  std::atomic<bool> stop{false};

  std::thread writer([&]() {
    for (uint64_t i = 0; i < 80; ++i) {
      auto blk = make_kv_block(cfg.kv_block_bytes, i % 32);
      (void)store.put(i % 32, blk);
      if (i % 15 == 0) {
        store.set_watermarks(0.85, 0.85);
      } else if (i % 15 == 7) {
        store.set_watermarks(1.0, 1.0);
      }
    }
    stop.store(true, std::memory_order_release);
  });

  std::thread reader([&]() {
    uint64_t step = 0;
    while (!stop.load(std::memory_order_acquire) || step < 40) {
      const uint64_t k = step % 32;
      store.prefetch_async((k + 3) % 32);
      auto r = store.get(k, /*promote_to_tier0=*/true);
      if (r.found) {
        auto expected = make_kv_block(cfg.kv_block_bytes, k);
        KVMESH_CHECK(r.data == expected);
      }
      ++step;
    }
  });

  writer.join();
  reader.join();
  KVMESH_CHECK(store.wait_all_prefetches(3000ms));
  KVMESH_CHECK_EQ(store.stats().nvme_crc_errors, 0ULL);
}

KVMESH_TEST(tiered_store_aba_generation_guard_prevents_stale_overwrite) {
  TieredKvConfig cfg{};
  cfg.kv_block_bytes = 32 * 1024;
  cfg.tier0_capacity_bytes = 2 * cfg.kv_block_bytes;
  cfg.tier1_capacity_bytes = 2 * cfg.kv_block_bytes;
  cfg.tier2_capacity_bytes = 16 * cfg.kv_block_bytes;
  cfg.tier0_high_watermark = 1.0;
  cfg.tier1_high_watermark = 1.0;
  cfg.bypass_os_page_cache = false;

  TieredKvStore store(cfg);
  const auto v1 = make_kv_block(cfg.kv_block_bytes, 111);
  const auto v2 = make_kv_block(cfg.kv_block_bytes, 222);

  // Put v1 at key=7 and push it down to Tier 2 NVMe.
  KVMESH_CHECK(store.put(7, v1));
  KVMESH_CHECK(store.demote_once(7));
  KVMESH_CHECK(store.demote_once(7));
  KVMESH_CHECK(store.locate(7) == KvTier::kTier2Nvme);

  // Race async prefetch of old v1 against concurrent overwrite with v2 + demotion to Tier 1.
  store.prefetch_async(7);
  KVMESH_CHECK(store.put(7, v2));
  KVMESH_CHECK(store.demote_once(7));  // Move v2 to Tier 1 so Tier 0 has no key=7!
  KVMESH_CHECK(store.wait_all_prefetches(3000ms));

  // Even though Tier 0 didn't hold key=7 during the race, generation guard MUST
  // prevent stale v1 from ever overwriting v2!
  auto after = store.get(7, /*promote_to_tier0=*/true);
  KVMESH_CHECK(after.found);
  KVMESH_CHECK(after.data == v2);
  KVMESH_CHECK_EQ(store.stats().nvme_crc_errors, 0ULL);
}

int main() {
  return kvmesh::test::run_all_tests();
}
