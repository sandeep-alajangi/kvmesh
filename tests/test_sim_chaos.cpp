#include "chaos/chaos_harness.hpp"
#include "kvmesh/cluster_sim.hpp"
#include "test_framework.hpp"
#include "worker/infercore_adapter.hpp"

#include <cstring>
#include <iostream>
#include <thread>
#include <unordered_map>

using namespace kvmesh;
using namespace std::chrono_literals;

namespace {

class MockInferCoreEngine final : public IInferCoreEngine {
 public:
  explicit MockInferCoreEngine(ModelKvGeometry geom) : geom_(geom) {}

  const ModelKvGeometry& geometry() const noexcept override { return geom_; }

  void run_prefill_layer(uint64_t request_id,
                         uint32_t layer_id,
                         std::span<const uint32_t> /*token_ids*/,
                         uint32_t /*cached_prefix_tokens*/,
                         std::span<uint8_t> out_kv_slice) override {
    const uint8_t fill = static_cast<uint8_t>((request_id * 17u + layer_id) & 0xFFu);
    std::memset(out_kv_slice.data(), fill, out_kv_slice.size());
  }

  bool import_decode_kv_layer(uint64_t request_id,
                              uint32_t layer_id,
                              std::span<const uint8_t> kv_slice) override {
    imported_[(request_id << 16) ^ layer_id].assign(kv_slice.begin(), kv_slice.end());
    return true;
  }

  double kv_utilization() const noexcept override { return 0.35; }
  uint32_t active_sequences() const noexcept override { return 2; }

  size_t imported_layers() const noexcept { return imported_.size(); }

 private:
  ModelKvGeometry geom_;
  std::unordered_map<uint64_t, std::vector<uint8_t>> imported_;
};

}  // namespace

KVMESH_TEST(cluster_sim_disagg_and_prefix_locality_wins) {
  WorkloadTraceConfig wcfg{};
  wcfg.num_requests = 1200;
  wcfg.arrival_rps = 160.0;
  wcfg.num_shared_system_prompts = 16;
  wcfg.zipf_skew = 1.2;
  wcfg.system_prompt_tokens = 2048;
  wcfg.seed = 42;
  const auto trace = generate_agentic_trace(wcfg);
  KVMESH_CHECK_EQ(trace.size(), 1200u);

  // Compare Colocated vs Disaggregated on 32 GPUs (10P:22D vs 32 Colocated).
  ClusterSimConfig coloc{};
  coloc.total_gpus = 32;
  coloc.mode = ClusterMode::kColocated;
  coloc.routing = RoutingPolicy::kRoundRobin;
  coloc.ttft_slo_ms = 220.0;
  coloc.tpot_slo_ms = 30.0;

  ClusterSimConfig disagg_rr = coloc;
  disagg_rr.mode = ClusterMode::kDisaggregated;
  disagg_rr.prefill_gpus = 12;
  disagg_rr.decode_gpus = 20;
  disagg_rr.routing = RoutingPolicy::kRoundRobin;

  ClusterSimConfig disagg_loc = disagg_rr;
  disagg_loc.routing = RoutingPolicy::kPrefixLocality;

  const auto r_coloc = run_cluster_simulation(coloc, trace);
  const auto r_rr = run_cluster_simulation(disagg_rr, trace);
  const auto r_loc = run_cluster_simulation(disagg_loc, trace);

  KVMESH_CHECK_EQ(r_coloc.completed_requests, 1200u);
  KVMESH_CHECK_EQ(r_rr.completed_requests, 1200u);
  KVMESH_CHECK_EQ(r_loc.completed_requests, 1200u);

  // Disaggregated + PrefixLocality must eliminate prefill->decode TPOT interference
  // and dramatically increase prefix cache hit rate vs RoundRobin!
  KVMESH_CHECK(r_loc.tpot_p99_ms < r_coloc.tpot_p99_ms);
  KVMESH_CHECK(r_loc.prefix_cache_hit_rate > r_rr.prefix_cache_hit_rate);
  KVMESH_CHECK(r_loc.goodput_rps >= r_coloc.goodput_rps);
  KVMESH_CHECK(r_loc.goodput_per_gpu_dollar > 0.0);

  std::cout << "  [info] 32-GPU sim: coloc(tpot_p99=" << r_coloc.tpot_p99_ms
            << "ms, goodput=" << r_coloc.goodput_rps << " rps) vs disagg_loc(tpot_p99="
            << r_loc.tpot_p99_ms << "ms, hit=" << (r_loc.prefix_cache_hit_rate * 100.0)
            << "%, goodput=" << r_loc.goodput_rps << " rps)\n";
}

KVMESH_TEST(chaos_worker_kill_mid_stream_zero_lost_responses) {
  const auto rep = run_worker_kill_migration_chaos(/*num_streams=*/12, /*tokens=*/24);
  KVMESH_CHECK_EQ(rep.completed_requests, 12u);
  KVMESH_CHECK_EQ(rep.lost_responses, 0u);
  KVMESH_CHECK_EQ(rep.total_tokens_emitted, rep.expected_tokens);
  KVMESH_CHECK(rep.migrated_requests > 0u);
  KVMESH_CHECK(rep.bit_exact_kv_restored);

  std::cout << "  [info] worker-kill chaos: completed=" << rep.completed_requests
            << "/" << rep.total_requests << ", lost=" << rep.lost_responses
            << ", migrated=" << rep.migrated_requests
            << ", avg_mig=" << rep.avg_migration_ms << "ms\n";
}

KVMESH_TEST(chaos_3x_straggler_and_interconnect_throttle) {
  const auto strag = run_straggler_injection_chaos(/*num_requests=*/100, /*slowdown=*/3.0);
  KVMESH_CHECK(strag.locality_p99_ms < strag.rr_p99_ms);
  KVMESH_CHECK(strag.locality_requests_to_straggler < strag.rr_requests_to_straggler);
  KVMESH_CHECK(strag.locality_hotspot_sheds > 0ULL);

  std::cout << "  [info] 3x straggler chaos: RR_p99=" << strag.rr_p99_ms
            << "ms (hits=" << strag.rr_requests_to_straggler
            << ") vs Locality_p99=" << strag.locality_p99_ms
            << "ms (hits=" << strag.locality_requests_to_straggler
            << ", sheds=" << strag.locality_hotspot_sheds << ")\n";

  const auto throt = run_interconnect_throttle_chaos(/*healthy=*/3, /*throttled=*/4);
  KVMESH_CHECK_EQ(throt.healthy_pipelined_count, 3u);
  KVMESH_CHECK_EQ(throt.throttled_fallback_count, 4u);
  KVMESH_CHECK(throt.throttled_fallback_avg_ttft_ms < throt.throttled_without_fallback_est_ms);

  std::cout << "  [info] throttle chaos: healthy_pipelined=" << throt.healthy_pipelined_count
            << " (" << throt.healthy_avg_ttft_ms << "ms), fallback="
            << throt.throttled_fallback_count << " ("
            << throt.throttled_fallback_avg_ttft_ms << "ms vs est_stall="
            << throt.throttled_without_fallback_est_ms << "ms)\n";
}

KVMESH_TEST(infercore_worker_adapter_end_to_end) {
  ModelKvGeometry geom{};
  geom.num_layers = 4;
  geom.n_kv_heads = 2;
  geom.head_dim = 128;
  geom.dtype_bytes = 2;

  ShmTransportConfig scfg{};
  scfg.shm_name = make_unique_shm_name("adp");
  scfg.slot_count = 8;
  scfg.slot_capacity = 64 * 1024;
  auto shm = PosixShmTransport::create(scfg);
  KVMESH_CHECK(shm != nullptr);

  PipelinedTransferEngine xfer(*shm);
  DistributedRadixDirectory dir;
  MockInferCoreEngine p_engine(geom);
  MockInferCoreEngine d_engine(geom);

  InferCoreMeshWorkerAdapter p_adapter(
      WorkerRuntimeSpec{.worker_id = 1, .role = WorkerRole::kPrefill, .geometry = geom},
      p_engine, &xfer, &dir, nullptr, nullptr);
  InferCoreMeshWorkerAdapter d_adapter(
      WorkerRuntimeSpec{.worker_id = 2, .role = WorkerRole::kDecode, .geometry = geom},
      d_engine, nullptr, &dir, nullptr, nullptr);

  TransportStatus rx_st = TransportStatus::kOk;
  std::thread decode_t([&]() {
    rx_st = d_adapter.handle_decode_ingest(*shm, /*request_id=*/77, 2000ms);
  });

  PrefillExecutionRequest preq{};
  preq.request_id = 77;
  preq.token_ids.assign(32, 42);
  preq.ttft_budget_ms = 500.0;
  preq.now_ms = 1000;
  const auto rep = p_adapter.handle_prefill(preq, 0);
  decode_t.join();

  KVMESH_CHECK(rx_st == TransportStatus::kOk);
  KVMESH_CHECK_EQ(rep.layers_transferred, 4u);
  KVMESH_CHECK_EQ(d_engine.imported_layers(), 4u);
  KVMESH_CHECK(p_adapter.build_load_state(1000, 1.5, 40.0).healthy);

  xfer.shutdown();
}

KVMESH_TEST(cluster_sim_zero_pool_guards) {
  WorkloadTraceConfig wcfg{};
  wcfg.num_requests = 20;
  const auto trace = generate_agentic_trace(wcfg);

  ClusterSimConfig bad1{};
  bad1.total_gpus = 16;
  bad1.mode = ClusterMode::kDisaggregated;
  bad1.prefill_gpus = 0;
  bad1.decode_gpus = 16;
  KVMESH_CHECK_EQ(run_cluster_simulation(bad1, trace).completed_requests, 0u);

  ClusterSimConfig bad2 = bad1;
  bad2.prefill_gpus = 16;
  bad2.decode_gpus = 0;
  KVMESH_CHECK_EQ(run_cluster_simulation(bad2, trace).completed_requests, 0u);

  ClusterSimConfig bad3 = bad1;
  bad3.prefill_gpus = 10;
  bad3.decode_gpus = 10;  // 20 > total_gpus (16)
  KVMESH_CHECK_EQ(run_cluster_simulation(bad3, trace).completed_requests, 0u);

  ClusterSimConfig bad4 = bad1;
  bad4.prefill_gpus = 8;
  bad4.decode_gpus = 8;
  bad4.model.kv_geometry.num_layers = 0;
  KVMESH_CHECK_EQ(run_cluster_simulation(bad4, trace).completed_requests, 0u);
}

int main() {
  return kvmesh::test::run_all_tests();
}
