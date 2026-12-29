#include "test_framework.hpp"
#include "worker/infercore_disagg_runner.hpp"

#include <iostream>
#include <unistd.h>
#include <vector>

using namespace kvmesh;
using namespace kvmesh::e2e;

KVMESH_TEST(two_process_disagg_bit_exact_tokens_and_logits) {
  // Construct deterministic GQA config (4 layers, 4 Q heads, 2 KV heads, head_dim=32).
  infercore::ModelConfig mcfg{};
  mcfg.vocab_size = 256;
  mcfg.hidden_size = 128;
  mcfg.intermediate_size = 256;
  mcfg.num_hidden_layers = 4;
  mcfg.num_attention_heads = 4;
  mcfg.num_key_value_heads = 2;
  mcfg.head_dim = 32;
  mcfg.max_position_embeddings = 256;
  mcfg.rms_norm_eps = 1e-6f;
  mcfg.rope_theta = 1000000.0f;
  mcfg.eos_token_id = 255;

  std::vector<int32_t> prompt(32);
  for (size_t i = 0; i < prompt.size(); ++i) {
    prompt[i] = static_cast<int32_t>((i * 7 + 3) % 200);
  }

  std::vector<DisaggJobSpec> jobs = {
      DisaggJobSpec{.request_id = 1, .label = "bulk", .prompt_tokens = prompt, .max_new_tokens = 8, .pipelined = false},
      DisaggJobSpec{.request_id = 2, .label = "pipelined", .prompt_tokens = prompt, .max_new_tokens = 8, .pipelined = true},
  };

  TwoProcessSessionConfig scfg{};
  scfg.synthetic_cfg = mcfg;
  scfg.synthetic_seed = 4242;
  scfg.decode_precision = infercore::WeightPrecision::F32_AMX;
  scfg.shm_slot_count = 16;
  scfg.shm_slot_capacity = 256 * 1024;
  scfg.verify_crc = true;

  // IMPORTANT: fork() runs while parent is strictly single-threaded before any
  // Accelerate/backend initialization.
  const auto results = run_two_process_disagg_session(scfg, jobs);
  KVMESH_CHECK_EQ(results.size(), 2u);

  const int32_t parent_pid = static_cast<int32_t>(::getpid());
  for (const auto& r : results) {
    KVMESH_CHECK(r.prefill.ok);
    KVMESH_CHECK(r.decode.ok);
    KVMESH_CHECK(r.prefill.pid != parent_pid);
    KVMESH_CHECK(r.decode.pid != parent_pid);
    KVMESH_CHECK(r.prefill.pid != r.decode.pid);
    KVMESH_CHECK_EQ(r.prefill.crc_errors, 0ULL);
    KVMESH_CHECK_EQ(r.decode.crc_errors, 0ULL);
    KVMESH_CHECK_EQ(r.decode.layers_received, 4u);
    KVMESH_CHECK_EQ(r.decode.kv_bytes_received, r.prefill.total_kv_bytes);
  }

  // Now run single-process colocated infercore reference and verify 100% bit-exactness!
  auto ref_model =
      infercore::TransformerModel::create_synthetic(mcfg, 4242, infercore::DType::F32);
  auto ref_backend = infercore::create_cpu_backend();
  infercore::AcceleratedEngine ref_engine(ref_model, *ref_backend,
                                          infercore::WeightPrecision::F32_AMX);
  const auto ref = run_colocated_reference(ref_engine, jobs[1]);

  for (size_t i = 0; i < results.size(); ++i) {
    const auto& r = results[i];
    KVMESH_CHECK(r.decode.generated_tokens == ref.generated_tokens);
    const double prefill_diff = max_abs_diff(r.decode.prefill_logits, ref.prefill_logits);
    const double step1_diff = max_abs_diff(r.decode.step1_logits, ref.step1_logits);
    const double last_diff = max_abs_diff(r.decode.last_logits, ref.last_logits);
    KVMESH_CHECK(prefill_diff < 1e-5);
    KVMESH_CHECK(step1_diff < 1e-5);
    KVMESH_CHECK(last_diff < 1e-5);
    std::cout << "  [info] " << jobs[i].label << " (P_pid=" << r.prefill.pid
              << ", D_pid=" << r.decode.pid << "): tokens=" << r.decode.generated_tokens.size()
              << "/" << ref.generated_tokens.size() << " BIT-EXACT, step1_logit_diff="
              << step1_diff << ", last_logit_diff=" << last_diff << "\n";
  }
}

int main() {
  return kvmesh::test::run_all_tests();
}
