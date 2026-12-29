#include "kvmesh/kv_quant.hpp"
#include "kvmesh/kv_transport.hpp"
#include "kvmesh/pipelined_transfer.hpp"
#include "kvmesh/rdma_transport.hpp"
#include "test_framework.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <thread>
#include <vector>

using namespace kvmesh;
using namespace std::chrono_literals;

namespace {

std::vector<float> make_realistic_kv_tensor(size_t n, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> norm(0.0f, 0.85f);
  std::uniform_real_distribution<float> uni(0.0f, 1.0f);
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i) {
    float v = norm(rng);
    // Inject occasional RoPE/activation channel outliers (~1% of elements).
    if (uni(rng) < 0.01f) {
      v *= 6.0f;
    }
    out[i] = v;
  }
  return out;
}

}  // namespace

KVMESH_TEST(kv_quant_fp16_bf16_fp8_scalar_edges_and_saturation) {
  // Exact values roundtrip cleanly in FP16, BF16, and FP8_E4M3.
  const std::vector<float> exact = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -2.0f, 4.0f, 16.0f, -32.0f};
  for (float v : exact) {
    KVMESH_CHECK_NEAR(fp16_to_f32(f32_to_fp16(v)), v, 0.0f);
    KVMESH_CHECK_NEAR(bf16_to_f32(f32_to_bf16(v)), v, 0.0f);
    KVMESH_CHECK_NEAR(fp8_e4m3_to_f32(f32_to_fp8_e4m3(v)), v, 0.0f);
  }

  // Overflow saturation: finite outliers and Inf must saturate to +-65504 (FP16) / +-448 (FP8).
  KVMESH_CHECK_NEAR(fp16_to_f32(f32_to_fp16(100000.0f)), kFp16MaxFinite, 0.0f);
  KVMESH_CHECK_NEAR(fp16_to_f32(f32_to_fp16(-100000.0f)), -kFp16MaxFinite, 0.0f);
  KVMESH_CHECK_NEAR(fp16_to_f32(f32_to_fp16(std::numeric_limits<float>::infinity())),
                    kFp16MaxFinite, 0.0f);
  KVMESH_CHECK_NEAR(fp16_to_f32(f32_to_fp16(-std::numeric_limits<float>::infinity())),
                    -kFp16MaxFinite, 0.0f);

  KVMESH_CHECK_NEAR(fp8_e4m3_to_f32(f32_to_fp8_e4m3(500.0f)), kFp8E4M3MaxFinite, 0.0f);
  KVMESH_CHECK_NEAR(fp8_e4m3_to_f32(f32_to_fp8_e4m3(-999.0f)), -kFp8E4M3MaxFinite, 0.0f);
  KVMESH_CHECK_NEAR(fp8_e4m3_to_f32(f32_to_fp8_e4m3(std::numeric_limits<float>::infinity())),
                    kFp8E4M3MaxFinite, 0.0f);

  // NaN preservation.
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  KVMESH_CHECK(std::isnan(fp16_to_f32(f32_to_fp16(qnan))));
  KVMESH_CHECK(std::isnan(bf16_to_f32(f32_to_bf16(qnan))));
  KVMESH_CHECK(std::isnan(fp8_e4m3_to_f32(f32_to_fp8_e4m3(qnan))));

  // Subnormal roundtrip in FP16 and FP8_E4M3.
  const float fp16_sub = 3.0f * std::ldexp(1.0f, -24);  // 3 * 2^-24
  KVMESH_CHECK_NEAR(fp16_to_f32(f32_to_fp16(fp16_sub)), fp16_sub, 1e-12);
  const float fp8_sub = 5.0f * std::ldexp(1.0f, -9);  // 5 * 2^-9
  KVMESH_CHECK_NEAR(fp8_e4m3_to_f32(f32_to_fp8_e4m3(fp8_sub)), fp8_sub, 1e-12);

  // Verify SIMD + tail paths across awkward non-multiple-of-8 sizes match scalar conversions.
  for (size_t n : {size_t{1}, size_t{7}, size_t{8}, size_t{13}, size_t{127}, size_t{128},
                   size_t{129}, size_t{519}}) {
    auto data = make_realistic_kv_tensor(n, 700 + n);
    if (n >= 2) {
      data[0] = 90000.0f;   // Test saturation inside SIMD path
      data[1] = -90000.0f;
    }

    for (WirePrecision prec : {WirePrecision::kFP16, WirePrecision::kBF16, WirePrecision::kFP8_E4M3}) {
      const auto wire = quantize_kv_to_wire_vec(data, prec, 64);
      KVMESH_CHECK_EQ(wire.size(), quantized_wire_bytes(n, prec, 64));
      KVMESH_CHECK_EQ(quantized_wire_element_count(wire, prec), n);
      std::vector<float> recon(n, 0.0f);
      KVMESH_CHECK(dequantize_kv_from_wire(wire, prec, recon));

      if (prec == WirePrecision::kFP16) {
        for (size_t i = 0; i < n; ++i) {
          KVMESH_CHECK_NEAR(recon[i], fp16_to_f32(f32_to_fp16(data[i])), 0.0f);
        }
      } else if (prec == WirePrecision::kBF16) {
        for (size_t i = 0; i < n; ++i) {
          KVMESH_CHECK_NEAR(recon[i], bf16_to_f32(f32_to_bf16(data[i])), 0.0f);
        }
      } else if (prec == WirePrecision::kFP8_E4M3) {
        const size_t num_blocks = (n + 63u) / 64u;
        const uint8_t* codes = wire.data() + kFp8QuantHeaderBytes + num_blocks * sizeof(float);
        for (size_t b = 0; b < num_blocks; ++b) {
          const size_t off = b * 64u;
          const size_t len = std::min<size_t>(64u, n - off);
          float amax = 0.0f;
          for (size_t i = 0; i < len; ++i) {
            amax = std::max(amax, std::fabs(data[off + i]));
          }
          const float inv_s = (amax > 0.0f) ? (kFp8E4M3MaxFinite / amax) : 0.0f;
          for (size_t i = 0; i < len; ++i) {
            KVMESH_CHECK_EQ(codes[off + i], f32_to_fp8_e4m3(data[off + i] * inv_s));
          }
        }
      }
    }
  }
}

KVMESH_TEST(kv_quant_long_context_compression_and_accuracy) {
  // Verify exact long-context (32K & 128K) wire byte reduction for Qwen2.5-1.5B (2 KV heads, dim=128).
  const size_t elems_32k_layer = 2u * 2u * 128u * 32768u;   // 16,777,216 floats = 64 MiB FP32
  const size_t elems_128k_layer = 2u * 2u * 128u * 131072u; // 67,108,864 floats = 256 MiB FP32

  KVMESH_CHECK_EQ(quantized_wire_bytes(elems_32k_layer, WirePrecision::kFP32), 64ULL * 1024 * 1024);
  KVMESH_CHECK_EQ(quantized_wire_bytes(elems_32k_layer, WirePrecision::kFP16), 32ULL * 1024 * 1024);
  KVMESH_CHECK_EQ(quantized_wire_bytes(elems_32k_layer, WirePrecision::kBF16), 32ULL * 1024 * 1024);
  const size_t fp8_32k = quantized_wire_bytes(elems_32k_layer, WirePrecision::kFP8_E4M3, 128);
  const double fp8_32k_ratio =
      static_cast<double>(elems_32k_layer * sizeof(float)) / static_cast<double>(fp8_32k);
  KVMESH_CHECK(fp8_32k_ratio > 3.87 && fp8_32k_ratio < 4.0);

  const size_t fp8_128k = quantized_wire_bytes(elems_128k_layer, WirePrecision::kFP8_E4M3, 128);
  const double fp8_128k_ratio =
      static_cast<double>(elems_128k_layer * sizeof(float)) / static_cast<double>(fp8_128k);
  KVMESH_CHECK(fp8_128k_ratio > 3.87 && fp8_128k_ratio < 4.0);

  // Measure reconstruction accuracy on realistic KV tensor (256 tokens * 2 KV heads * 128 * 2 = 131,072 floats).
  const auto kv = make_realistic_kv_tensor(131072, 2026);
  std::vector<float> recon(kv.size());

  const auto w16 = quantize_kv_to_wire_vec(kv, WirePrecision::kFP16);
  KVMESH_CHECK(dequantize_kv_from_wire(w16, WirePrecision::kFP16, recon));
  const auto m16 = compute_quant_error(kv, recon, w16.size());
  KVMESH_CHECK_NEAR(m16.compression_ratio, 2.0, 1e-9);
  KVMESH_CHECK(m16.cosine_similarity > 0.999999);
  KVMESH_CHECK(m16.max_abs_err < 0.02);

  const auto wbf = quantize_kv_to_wire_vec(kv, WirePrecision::kBF16);
  KVMESH_CHECK(dequantize_kv_from_wire(wbf, WirePrecision::kBF16, recon));
  const auto mbf = compute_quant_error(kv, recon, wbf.size());
  KVMESH_CHECK_NEAR(mbf.compression_ratio, 2.0, 1e-9);
  KVMESH_CHECK(mbf.cosine_similarity > 0.99998);
  KVMESH_CHECK(mbf.max_abs_err < 0.15);

  const auto w8 = quantize_kv_to_wire_vec(kv, WirePrecision::kFP8_E4M3, 128);
  KVMESH_CHECK(dequantize_kv_from_wire(w8, WirePrecision::kFP8_E4M3, recon));
  const auto m8 = compute_quant_error(kv, recon, w8.size());
  KVMESH_CHECK(m8.compression_ratio > 3.87);
  KVMESH_CHECK(m8.cosine_similarity > 0.9985);
  KVMESH_CHECK(m8.rmse < 0.08);
}

KVMESH_TEST(kv_quant_corrupt_header_and_crc32_rejection) {
  auto kv = make_realistic_kv_tensor(256, 99);
  auto wire = quantize_kv_to_wire_vec(kv, WirePrecision::kFP8_E4M3, 128);
  std::vector<float> recon(kv.size());

  // Bad magic -> rejected.
  auto bad_magic = wire;
  bad_magic[0] ^= 0xFFu;
  KVMESH_CHECK(!dequantize_kv_from_wire(bad_magic, WirePrecision::kFP8_E4M3, recon));
  KVMESH_CHECK_EQ(quantized_wire_element_count(bad_magic, WirePrecision::kFP8_E4M3), 0u);

  // Truncated payload -> rejected.
  KVMESH_CHECK(!dequantize_kv_from_wire(std::span<const uint8_t>(wire.data(), wire.size() - 3),
                                        WirePrecision::kFP8_E4M3, recon));

  // Group size == 0 -> rejected.
  auto bad_gs = wire;
  encode_le32(bad_gs.data() + 4, 0u);
  KVMESH_CHECK(!dequantize_kv_from_wire(bad_gs, WirePrecision::kFP8_E4M3, recon));

  // CRC32 bit-flip over PosixShmTransport -> rejected with kCorruptFrame.
  ShmTransportConfig scfg{};
  scfg.shm_name = make_unique_shm_name("qkcrc");
  scfg.slot_count = 4;
  scfg.slot_capacity = 16 * 1024;
  scfg.verify_crc = true;
  auto shm = PosixShmTransport::create(scfg);
  KVMESH_CHECK(shm != nullptr);

  KvLayerChunkHeader hdr{};
  hdr.request_id = 1;
  hdr.layer_id = 0;
  hdr.num_layers = 1;
  hdr.dtype_bytes = 1;
  hdr.chunk_flags = make_quant_chunk_flags(WirePrecision::kFP8_E4M3, true);
  hdr.kv_bytes = wire.size();
  KVMESH_CHECK(shm->send_chunk(hdr, wire, 500ms) == TransportStatus::kOk);

  auto raw = shm->raw_slot_bytes_for_testing(0);
  raw[kFrameHeaderSize + kKvLayerChunkHeaderSize + 20] ^= 0x01u;
  KvChunkPacket pkt{};
  KVMESH_CHECK(shm->recv_chunk(pkt, 500ms) == TransportStatus::kCorruptFrame);
  KVMESH_CHECK_EQ(shm->stats().crc_errors, 1ULL);
}

KVMESH_TEST(kv_quant_pipelined_transfer_e2e_fp16_bf16_fp8_over_rdma) {
  RdmaTransportConfig rcfg{};
  rcfg.channel_name = make_unique_shm_name("qrdma");
  rcfg.preferred_backend = RdmaBackendKind::kLoopbackEmulation;
  rcfg.slot_count = 16;
  rcfg.slot_capacity = 256 * 1024;
  rcfg.verify_crc = true;

  auto rx_rdma = UcxRdmaTransport::create(rcfg);
  auto tx_rdma = UcxRdmaTransport::attach(rcfg.channel_name, true);
  KVMESH_CHECK(rx_rdma != nullptr);
  KVMESH_CHECK(tx_rdma != nullptr);

  PipelinedTransferEngine engine(*tx_rdma);
  DecodeTransferReceiver receiver(*rx_rdma);

  ModelKvGeometry geom{};
  geom.num_layers = 8;
  geom.n_kv_heads = 2;
  geom.head_dim = 128;
  geom.dtype_bytes = sizeof(float);  // FP32 prefill compute buffers (2048 B/tok/layer)
  constexpr uint32_t kTokens = 64;   // 128 KiB FP32/layer -> 1 MiB total FP32
  const size_t layer_floats = static_cast<size_t>(geom.bytes_per_layer(kTokens) / sizeof(float));

  std::vector<std::vector<float>> ref_layers(geom.num_layers);
  for (uint32_t l = 0; l < geom.num_layers; ++l) {
    ref_layers[l] = make_realistic_kv_tensor(layer_floats, 9000 + l);
  }

  auto compute_cb = [&](uint32_t layer_id, std::span<uint8_t> dst) {
    std::memcpy(dst.data(), ref_layers[layer_id].data(), dst.size());
  };

  uint64_t req_id = 100;
  for (WirePrecision prec :
       {WirePrecision::kFP32, WirePrecision::kFP16, WirePrecision::kBF16, WirePrecision::kFP8_E4M3}) {
    ++req_id;
    TransferRequestSpec spec{};
    spec.request_id = req_id;
    spec.geometry = geom;
    spec.prompt_tokens = kTokens;
    spec.ttft_budget_ms = 500.0;
    spec.estimated_prefill_ms = 10.0;
    spec.mode = TransferMode::kLayerWisePipelined;
    spec.wire_precision = prec;
    spec.quant_group_size = 128;

    ReceivedRequestKv rx_kv{};
    std::atomic<bool> rx_ok{false};
    std::thread rx_t([&]() {
      rx_ok.store(receiver.receive_request(req_id, geom.num_layers, rx_kv, 3000ms,
                                           /*dequantize_to_f32=*/true) == TransportStatus::kOk);
    });

    const auto rep = engine.execute(spec, compute_cb);
    rx_t.join();

    KVMESH_CHECK(rx_ok.load());
    KVMESH_CHECK(rep.last_status == TransportStatus::kOk);
    KVMESH_CHECK_EQ(rep.layers_transferred, geom.num_layers);
    KVMESH_CHECK(rx_kv.complete());
    KVMESH_CHECK(rx_kv.wire_precision == prec);
    KVMESH_CHECK_EQ(rx_kv.total_bytes, rep.total_kv_bytes);
    KVMESH_CHECK_EQ(rx_kv.wire_bytes, rep.wire_bytes_transferred);

    if (prec == WirePrecision::kFP32) {
      KVMESH_CHECK_NEAR(rep.wire_compression_ratio, 1.0, 1e-6);
    } else if (prec == WirePrecision::kFP16 || prec == WirePrecision::kBF16) {
      KVMESH_CHECK_NEAR(rep.wire_compression_ratio, 2.0, 1e-6);
    } else {
      KVMESH_CHECK(rep.wire_compression_ratio > 3.85);
    }

    // Verify dequantized FP32 layer accuracy on decode side!
    for (uint32_t l = 0; l < geom.num_layers; ++l) {
      std::vector<float> got(layer_floats);
      KVMESH_CHECK_EQ(rx_kv.layer_blobs[l].size(), layer_floats * sizeof(float));
      std::memcpy(got.data(), rx_kv.layer_blobs[l].data(), rx_kv.layer_blobs[l].size());
      const auto err = compute_quant_error(ref_layers[l], got, rx_kv.wire_bytes / geom.num_layers);
      if (prec == WirePrecision::kFP32) {
        KVMESH_CHECK_NEAR(err.max_abs_err, 0.0, 0.0);
      } else if (prec == WirePrecision::kFP16) {
        KVMESH_CHECK(err.cosine_similarity > 0.99999);
      } else if (prec == WirePrecision::kBF16) {
        KVMESH_CHECK(err.cosine_similarity > 0.9999);
      } else {
        KVMESH_CHECK(err.cosine_similarity > 0.998);
      }
    }
  }

  KVMESH_CHECK_EQ(rx_rdma->stats().crc_errors, 0ULL);
  engine.shutdown();
}

int main() {
  return kvmesh::test::run_all_tests();
}
