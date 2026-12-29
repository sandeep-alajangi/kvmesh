#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "kvmesh/kv_quant.hpp"
#include "kvmesh/kv_transport.hpp"
#include "kvmesh/pipelined_transfer.hpp"
#include "kvmesh/rdma_transport.hpp"

using namespace kvmesh;
using namespace std::chrono_literals;

namespace {

double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const double idx = std::clamp(p, 0.0, 1.0) * static_cast<double>(v.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(idx));
  const size_t hi = std::min(v.size() - 1, lo + 1);
  const double frac = idx - static_cast<double>(lo);
  return v[lo] * (1.0 - frac) + v[hi] * frac;
}

uint64_t now_ns() noexcept {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

std::vector<float> make_kv_distribution(size_t n, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> norm(0.0f, 0.85f);
  std::uniform_real_distribution<float> uni(0.0f, 1.0f);
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i) {
    float v = norm(rng);
    if (uni(rng) < 0.01f) {
      v *= 6.0f;  // Realistic RoPE/channel outliers
    }
    out[i] = v;
  }
  return out;
}

struct RdmaBenchReport {
  std::string active_backend;
  bool has_native_ucx = false;
  bool has_native_ibverbs = false;
  double mr_reg_dereg_ns = 0.0;
  size_t chunk_bytes = 2u * 1024u * 1024u;
  uint32_t chunks = 128;
  double zero_copy_no_crc_gbps = 0.0;
  double zero_copy_crc_gbps = 0.0;
  double zero_copy_p50_us = 0.0;
  double zero_copy_p99_us = 0.0;
  double pipe_bulk_wall_ms = 0.0;
  double pipe_bulk_exposed_ms = 0.0;
  double pipe_wall_ms = 0.0;
  double pipe_exposed_ms = 0.0;
  double pipe_overlap_pct = 0.0;
  double pipe_ttft_reduction_pct = 0.0;
};

RdmaBenchReport bench_rdma_extension() {
  RdmaBenchReport rep{};
  rep.has_native_ucx = UcxRdmaTransport::has_native_ucx();
  rep.has_native_ibverbs = UcxRdmaTransport::has_native_ibverbs();

  // 1. MR registration + deregistration microbenchmark.
  {
    RdmaTransportConfig cfg{};
    cfg.channel_name = make_unique_shm_name("bmr");
    cfg.preferred_backend = RdmaBackendKind::kUcxUcp;
    cfg.slot_count = 4;
    cfg.slot_capacity = 16 * 1024;
    auto rdma = UcxRdmaTransport::create(cfg);
    rep.active_backend = std::string(rdma->name());
    std::vector<uint8_t> buf(64 * 1024, 0x11);
    constexpr int kIters = 10000;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
      auto mr = rdma->register_rdma_mr(buf.data(), buf.size(), kRdmaAccessDefault);
      (void)rdma->deregister_rdma_mr(mr.handle.region_id);
    }
    const auto t1 = std::chrono::steady_clock::now();
    rep.mr_reg_dereg_ns =
        std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(kIters);
  }

  // 2. 2 MiB registered-MR one-sided RDMA WRITE throughput & unloaded latency.
  auto run_rdma_2m_stream = [&](bool verify_crc) -> double {
    RdmaTransportConfig cfg{};
    cfg.channel_name = make_unique_shm_name(verify_crc ? "brdm1" : "brdm0");
    cfg.preferred_backend = RdmaBackendKind::kLoopbackEmulation;
    cfg.slot_count = 16;
    cfg.slot_capacity = static_cast<uint32_t>(rep.chunk_bytes + 4096);
    cfg.verify_crc = verify_crc;
    cfg.require_explicit_rkey_exchange = true;

    auto rx_ep = UcxRdmaTransport::create(cfg);
    auto tx_ep = UcxRdmaTransport::attach(cfg.channel_name, verify_crc, true);
    (void)tx_ep->connect_remote_descriptor(rx_ep->export_recv_ring_descriptor());

    std::vector<uint8_t> src(rep.chunk_bytes, 0x5Au);
    const auto mr = tx_ep->register_rdma_mr(src.data(), src.size(), kRdmaAccessLocalWrite);

    std::thread rx([&]() {
      KvChunkPacket pkt{};
      pkt.kv_data.reserve(rep.chunk_bytes);
      for (uint32_t i = 0; i < rep.chunks; ++i) {
        (void)rx_ep->recv_chunk(pkt, 10000ms);
      }
    });

    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < rep.chunks; ++i) {
      KvLayerChunkHeader meta{};
      meta.request_id = 1;
      meta.layer_id = i;
      meta.num_layers = rep.chunks;
      meta.kv_bytes = rep.chunk_bytes;
      meta.emit_timestamp_ns = now_ns();
      (void)tx_ep->send_registered_chunk(mr, 0, meta, 10000ms);
    }
    rx.join();
    const auto t1 = std::chrono::steady_clock::now();

    const double sec = std::chrono::duration<double>(t1 - t0).count();
    return (static_cast<double>(rep.chunk_bytes) * rep.chunks / std::max(sec, 1e-9)) / 1e9;
  };

  rep.zero_copy_no_crc_gbps = run_rdma_2m_stream(false);
  rep.zero_copy_crc_gbps = run_rdma_2m_stream(true);

  // Measure unloaded one-sided RDMA_WRITE_WITH_IMM latency for 2 MiB layers (no ring queueing).
  {
    RdmaTransportConfig cfg{};
    cfg.channel_name = make_unique_shm_name("brdml");
    cfg.preferred_backend = RdmaBackendKind::kLoopbackEmulation;
    cfg.slot_count = 4;
    cfg.slot_capacity = static_cast<uint32_t>(rep.chunk_bytes + 4096);
    cfg.verify_crc = false;
    cfg.require_explicit_rkey_exchange = true;

    auto rx_ep = UcxRdmaTransport::create(cfg);
    auto tx_ep = UcxRdmaTransport::attach(cfg.channel_name, false, true);
    const auto rdesc = rx_ep->export_recv_ring_descriptor();
    (void)tx_ep->connect_remote_descriptor(rdesc);

    std::vector<uint8_t> src(rep.chunk_bytes, 0x5Au);
    const auto mr = tx_ep->register_rdma_mr(src.data(), src.size(), kRdmaAccessLocalWrite);

    std::vector<double> lats;
    lats.reserve(64);
    std::array<RdmaWorkCompletion, 4> wcs{};
    for (uint32_t i = 0; i < 64; ++i) {
      RdmaWorkRequest wr{};
      wr.wr_id = i + 1;
      wr.opcode = RdmaOpcode::kRdmaWriteWithImm;
      wr.local_addr = src.data();
      wr.lkey = mr.lkey;
      wr.remote_addr = rdesc.remote_addr + static_cast<uint64_t>(i & 3u) * rdesc.slot_capacity;
      wr.rkey = rdesc.rkey;
      wr.length = rep.chunk_bytes;
      wr.imm_data = i;
      wr.signaled = true;
      const auto t0 = std::chrono::steady_clock::now();
      (void)tx_ep->post_rdma_write(wr);
      (void)tx_ep->poll_send_cq(wcs);
      (void)rx_ep->poll_recv_cq(wcs);
      const auto t1 = std::chrono::steady_clock::now();
      if (i >= 4) {  // skip initial page-fault warmup
        lats.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
      }
    }
    rep.zero_copy_p50_us = percentile(lats, 0.50);
    rep.zero_copy_p99_us = percentile(lats, 0.99);
  }

  // 3. Layer-wise PipelinedTransferEngine directly over UcxRdmaTransport (zero changes).
  {
    const auto geom = ModelKvGeometry::qwen2_5_1_5b();  // 28 layers, BF16
    constexpr uint32_t kTokens = 512;                   // 512 KiB/layer * 28 = 14 MiB

    RdmaTransportConfig cfg{};
    cfg.channel_name = make_unique_shm_name("brpip");
    cfg.preferred_backend = RdmaBackendKind::kLoopbackEmulation;
    cfg.slot_count = 32;
    cfg.slot_capacity = static_cast<uint32_t>(geom.bytes_per_layer(kTokens) + 4096);
    cfg.verify_crc = false;
    cfg.require_explicit_rkey_exchange = true;

    auto rx_ep = UcxRdmaTransport::create(cfg);
    auto tx_ep = UcxRdmaTransport::attach(cfg.channel_name, false, true);
    (void)tx_ep->connect_remote_descriptor(rx_ep->export_recv_ring_descriptor());

    ThrottledTransport link(*tx_ep, 0.45);
    BackpressureConfig bp{};
    bp.initial_link_gbps = 0.45;
    bp.high_watermark_chunks = 64;
    PipelinedTransferEngine engine(link, bp);
    DecodeTransferReceiver receiver(*rx_ep);

    ReceivedRequestKv r1{}, r2{};
    std::thread rx_t([&]() {
      (void)receiver.receive_request(1, geom.num_layers, r1, 10000ms);
      (void)receiver.receive_request(2, geom.num_layers, r2, 10000ms);
    });

    auto compute_fn = [](uint32_t layer_id, std::span<uint8_t> dst) {
      if (!dst.empty()) dst[0] = static_cast<uint8_t>(layer_id);
      std::this_thread::sleep_for(1600us);
    };

    TransferRequestSpec bulk_spec{};
    bulk_spec.request_id = 1;
    bulk_spec.geometry = geom;
    bulk_spec.prompt_tokens = kTokens;
    bulk_spec.ttft_budget_ms = 500.0;
    bulk_spec.estimated_prefill_ms = 45.0;
    bulk_spec.mode = TransferMode::kBulkPostPrefill;

    TransferRequestSpec pipe_spec = bulk_spec;
    pipe_spec.request_id = 2;
    pipe_spec.mode = TransferMode::kLayerWisePipelined;

    const auto bulk = engine.execute(bulk_spec, compute_fn);
    const auto pipe = engine.execute(pipe_spec, compute_fn);
    rx_t.join();
    engine.shutdown();

    rep.pipe_bulk_wall_ms = bulk.total_wall_ms;
    rep.pipe_bulk_exposed_ms = bulk.exposed_transfer_ms;
    rep.pipe_wall_ms = pipe.total_wall_ms;
    rep.pipe_exposed_ms = pipe.exposed_transfer_ms;
    rep.pipe_overlap_pct = pipe.overlap_efficiency_pct;
    rep.pipe_ttft_reduction_pct =
        100.0 * (bulk.total_wall_ms - pipe.total_wall_ms) / std::max(bulk.total_wall_ms, 1e-6);
  }
  return rep;
}

struct QuantKernelBench {
  WirePrecision precision = WirePrecision::kFP32;
  double quant_gbps = 0.0;
  double dequant_gbps = 0.0;
  QuantErrorMetrics accuracy{};
};

std::vector<QuantKernelBench> bench_quant_kernels() {
  // 4 MiB FP32 layer = 1,048,576 floats (Qwen2.5-1.5B, L=2048 tokens).
  constexpr size_t kElems = 1024u * 1024u;
  constexpr int kIters = 20;
  const auto src = make_kv_distribution(kElems, 20261229ULL);
  std::vector<float> recon(kElems);

  std::vector<QuantKernelBench> out;
  for (WirePrecision prec :
       {WirePrecision::kFP32, WirePrecision::kFP16, WirePrecision::kBF16, WirePrecision::kFP8_E4M3}) {
    QuantKernelBench kb{};
    kb.precision = prec;
    const size_t wbytes = quantized_wire_bytes(kElems, prec, 128);
    std::vector<uint8_t> wire(wbytes);

    // Warmup
    (void)quantize_kv_to_wire(src, prec, wire, 128);
    (void)dequantize_kv_from_wire(wire, prec, recon);

    const auto q0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
      (void)quantize_kv_to_wire(src, prec, wire, 128);
    }
    const auto q1 = std::chrono::steady_clock::now();

    const auto d0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
      (void)dequantize_kv_from_wire(wire, prec, recon);
    }
    const auto d1 = std::chrono::steady_clock::now();

    const double raw_bytes_total = static_cast<double>(kElems * sizeof(float)) * kIters;
    kb.quant_gbps =
        (raw_bytes_total / std::max(std::chrono::duration<double>(q1 - q0).count(), 1e-9)) / 1e9;
    kb.dequant_gbps =
        (raw_bytes_total / std::max(std::chrono::duration<double>(d1 - d0).count(), 1e-9)) / 1e9;
    kb.accuracy = compute_quant_error(src, recon, wbytes);
    out.push_back(kb);
  }
  return out;
}

struct E2eQuantTransferRow {
  WirePrecision precision = WirePrecision::kFP32;
  uint64_t raw_kv_bytes = 0;
  uint64_t wire_kv_bytes = 0;
  double compression_ratio = 1.0;
  double wall_ms = 0.0;
  double transfer_ms = 0.0;
  double effective_f32_gbps = 0.0;
  double speedup_vs_fp32 = 1.0;
  double cosine_similarity = 1.0;
};

std::vector<E2eQuantTransferRow> bench_e2e_quant_over_throttled_rdma() {
  // 28 layers * 512 tokens FP32 (Qwen2.5-1.5B) = 28 MiB raw FP32 KV over 1.0 GB/s link.
  ModelKvGeometry geom = ModelKvGeometry::qwen2_5_1_5b();
  geom.dtype_bytes = sizeof(float);  // 2048 B/tok/layer -> 1 MiB/layer * 28 = 28 MiB
  constexpr uint32_t kTokens = 512;
  const size_t layer_floats = static_cast<size_t>(geom.bytes_per_layer(kTokens) / sizeof(float));
  const auto ref_layer = make_kv_distribution(layer_floats, 424242ULL);

  RdmaTransportConfig rcfg{};
  rcfg.channel_name = make_unique_shm_name("bqrdm");
  rcfg.preferred_backend = RdmaBackendKind::kLoopbackEmulation;
  rcfg.slot_count = 32;
  rcfg.slot_capacity = static_cast<uint32_t>(geom.bytes_per_layer(kTokens) + 4096);
  rcfg.verify_crc = true;
  auto rx_ep = UcxRdmaTransport::create(rcfg);
  auto tx_ep = UcxRdmaTransport::attach(rcfg.channel_name, true);

  // 1.0 GB/s link (typical cross-node 10 GbE / congested RoCE slice) -> transfer dominates FP32!
  ThrottledTransport link(*tx_ep, 1.0);
  BackpressureConfig bp{};
  bp.initial_link_gbps = 1.0;
  bp.high_watermark_chunks = 64;
  PipelinedTransferEngine engine(link, bp);
  DecodeTransferReceiver receiver(*rx_ep);

  std::vector<E2eQuantTransferRow> rows;
  double fp32_wall_ms = 0.0;
  uint64_t req_id = 10;

  for (WirePrecision prec :
       {WirePrecision::kFP32, WirePrecision::kFP16, WirePrecision::kBF16, WirePrecision::kFP8_E4M3}) {
    ++req_id;
    TransferRequestSpec spec{};
    spec.request_id = req_id;
    spec.geometry = geom;
    spec.prompt_tokens = kTokens;
    spec.ttft_budget_ms = 5000.0;
    spec.estimated_prefill_ms = 5.0;
    spec.mode = TransferMode::kLayerWisePipelined;
    spec.wire_precision = prec;
    spec.quant_group_size = 128;

    ReceivedRequestKv rx_kv{};
    std::thread rx_t([&]() {
      (void)receiver.receive_request(req_id, geom.num_layers, rx_kv, 10000ms,
                                     /*dequantize_to_f32=*/true);
    });

    const auto rep = engine.execute(spec, [&](uint32_t /*layer_id*/, std::span<uint8_t> dst) {
      std::memcpy(dst.data(), ref_layer.data(), dst.size());
    });
    rx_t.join();

    std::vector<float> got(layer_floats);
    std::memcpy(got.data(), rx_kv.layer_blobs[0].data(), rx_kv.layer_blobs[0].size());
    const auto err = compute_quant_error(ref_layer, got, rx_kv.wire_bytes / geom.num_layers);

    E2eQuantTransferRow row{};
    row.precision = prec;
    row.raw_kv_bytes = rep.total_kv_bytes;
    row.wire_kv_bytes = rep.wire_bytes_transferred;
    row.compression_ratio = rep.wire_compression_ratio;
    row.wall_ms = rep.total_wall_ms;
    row.transfer_ms = rep.cumulative_transfer_ms;
    row.effective_f32_gbps =
        (static_cast<double>(rep.total_kv_bytes) / std::max(rep.total_wall_ms * 1e-3, 1e-9)) / 1e9;
    row.cosine_similarity = err.cosine_similarity;
    if (prec == WirePrecision::kFP32) {
      fp32_wall_ms = row.wall_ms;
    }
    row.speedup_vs_fp32 = fp32_wall_ms / std::max(row.wall_ms, 1e-6);
    rows.push_back(row);
  }

  engine.shutdown();
  return rows;
}

std::vector<E2eQuantTransferRow> bench_e2e_quant_over_tcp() {
  // Real Linux TCP loopback with CRC32 enabled: 16 layers * 1024 tokens FP32 = 32 MiB raw KV.
  ModelKvGeometry geom = ModelKvGeometry::qwen2_5_1_5b();
  geom.num_layers = 16;
  geom.dtype_bytes = sizeof(float);  // 2 MiB/layer * 16 = 32 MiB
  constexpr uint32_t kTokens = 1024;
  const size_t layer_floats = static_cast<size_t>(geom.bytes_per_layer(kTokens) / sizeof(float));
  const auto ref_layer = make_kv_distribution(layer_floats, 777777ULL);

  TcpTransportConfig scfg{};
  scfg.host = "127.0.0.1";
  scfg.port = 0;
  scfg.verify_crc = true;
  scfg.max_recv_queue = 256;
  TcpKqueueServer server(scfg);
  (void)server.start();
  auto client = TcpSocketTransport::connect("127.0.0.1", server.bound_port(), 3000ms, true);

  BackpressureConfig bp{};
  bp.initial_link_gbps = 5.0;
  bp.high_watermark_chunks = 64;
  PipelinedTransferEngine engine(*client, bp);

  std::vector<E2eQuantTransferRow> rows;
  double fp32_wall_ms = 0.0;
  uint64_t req_id = 50;

  for (WirePrecision prec :
       {WirePrecision::kFP32, WirePrecision::kFP16, WirePrecision::kBF16, WirePrecision::kFP8_E4M3}) {
    ++req_id;
    TransferRequestSpec spec{};
    spec.request_id = req_id;
    spec.geometry = geom;
    spec.prompt_tokens = kTokens;
    spec.ttft_budget_ms = 5000.0;
    spec.estimated_prefill_ms = 2.0;
    spec.mode = TransferMode::kLayerWisePipelined;
    spec.wire_precision = prec;
    spec.quant_group_size = 128;

    std::vector<uint8_t> layer0_decoded;
    std::atomic<uint64_t> rx_wire_bytes{0};
    std::thread rx_t([&]() {
      for (uint32_t l = 0; l < geom.num_layers; ++l) {
        KvChunkPacket pkt{};
        if (server.recv_chunk(pkt, 10000ms) == TransportStatus::kOk) {
          rx_wire_bytes.fetch_add(pkt.kv_data.size(), std::memory_order_relaxed);
          if (pkt.meta.layer_id == 0) {
            const auto p = extract_wire_precision(pkt.meta.chunk_flags);
            if (is_wire_quantized(pkt.meta.chunk_flags) && p != WirePrecision::kFP32) {
              (void)dequantize_wire_to_f32_bytes(pkt.kv_data, p, layer0_decoded);
            } else {
              layer0_decoded = std::move(pkt.kv_data);
            }
          }
        }
      }
    });

    const auto t0 = std::chrono::steady_clock::now();
    const auto rep = engine.execute(spec, [&](uint32_t /*layer_id*/, std::span<uint8_t> dst) {
      std::memcpy(dst.data(), ref_layer.data(), dst.size());
    });
    rx_t.join();
    const auto t1 = std::chrono::steady_clock::now();
    const double e2e_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<float> got(layer_floats);
    if (layer0_decoded.size() == layer_floats * sizeof(float)) {
      std::memcpy(got.data(), layer0_decoded.data(), layer0_decoded.size());
    }
    const auto err =
        compute_quant_error(ref_layer, got, rx_wire_bytes.load() / geom.num_layers);

    E2eQuantTransferRow row{};
    row.precision = prec;
    row.raw_kv_bytes = rep.total_kv_bytes;
    row.wire_kv_bytes = rep.wire_bytes_transferred;
    row.compression_ratio = rep.wire_compression_ratio;
    row.wall_ms = e2e_ms;
    row.transfer_ms = rep.cumulative_transfer_ms;
    row.effective_f32_gbps =
        (static_cast<double>(rep.total_kv_bytes) / std::max(e2e_ms * 1e-3, 1e-9)) / 1e9;
    row.cosine_similarity = err.cosine_similarity;
    if (prec == WirePrecision::kFP32) {
      fp32_wall_ms = row.wall_ms;
    }
    row.speedup_vs_fp32 = fp32_wall_ms / std::max(row.wall_ms, 1e-6);
    rows.push_back(row);
  }

  engine.shutdown();
  client->close();
  server.stop();
  return rows;
}

}  // namespace

int main(int argc, char** argv) {
  std::filesystem::path out_path = "benchmarks/results/extensions_x86_64.json";
  if (argc >= 2) {
    out_path = argv[1];
  }
  std::error_code ec;
  std::filesystem::create_directories(out_path.parent_path(), ec);

  std::cout << "=== kvmesh Extensions Benchmark Suite (Linux x86_64 · 4-core Intel Xeon @ 2.30 GHz · 15 GiB RAM) ===\n";

  std::cout << "[1/4] Benchmarking UcxRdmaTransport (MR reg, 2 MiB one-sided RDMA WRITE, pipelined overlap)...\n";
  const auto rdma = bench_rdma_extension();

  std::cout << "[2/4] Benchmarking Wire KV Quantization kernels (FP32 / FP16 / BF16 / FP8_E4M3)...\n";
  const auto kernels = bench_quant_kernels();

  std::cout << "[3/4] Benchmarking E2E PipelinedTransferEngine + Wire Quantization over 1.0 GB/s RDMA link...\n";
  const auto rdma_quant = bench_e2e_quant_over_throttled_rdma();

  std::cout << "[4/4] Benchmarking E2E PipelinedTransferEngine + Wire Quantization over Linux TCP loopback (CRC32)...\n";
  const auto tcp_quant = bench_e2e_quant_over_tcp();

  // Long-context (32K & 128K) exact wire footprint calculations.
  auto calc_long_ctx = [](const ModelKvGeometry& g, uint32_t seq_len, WirePrecision prec) -> double {
    const size_t elems_per_layer =
        2u * static_cast<size_t>(g.n_kv_heads) * static_cast<size_t>(g.head_dim) * seq_len;
    const size_t wire_layer = quantized_wire_bytes(elems_per_layer, prec, 128);
    return static_cast<double>(wire_layer) * g.num_layers / (1024.0 * 1024.0);
  };
  const auto qwen = ModelKvGeometry::qwen2_5_1_5b();
  const auto llama8 = ModelKvGeometry::llama3_8b();

  std::ofstream jf(out_path);
  jf << std::fixed << std::setprecision(4);
  jf << "{\n";
  jf << "  \"hardware\": \"Linux x86_64 · 4-core Intel Xeon @ 2.30 GHz (AVX2/FMA/F16C) · 15 GiB RAM\",\n";
  jf << "  \"note\": \"Measured on CPU-only Linux x86_64 VM; existing Apple M5 Pro benchmarks in summary.json and e2e_infercore_disagg.json are untouched.\",\n";
  jf << "  \"rdma_ucx_transport\": {\n";
  jf << "    \"active_backend\": \"" << rdma.active_backend << "\",\n";
  jf << "    \"compile_time_has_ucx\": " << (rdma.has_native_ucx ? "true" : "false") << ",\n";
  jf << "    \"compile_time_has_ibverbs\": " << (rdma.has_native_ibverbs ? "true" : "false") << ",\n";
  jf << "    \"mr_register_deregister_ns\": " << rdma.mr_reg_dereg_ns << ",\n";
  jf << "    \"chunk_bytes\": " << rdma.chunk_bytes << ",\n";
  jf << "    \"rdma_write_zero_copy_no_crc_gbps\": " << rdma.zero_copy_no_crc_gbps << ",\n";
  jf << "    \"rdma_write_zero_copy_crc_gbps\": " << rdma.zero_copy_crc_gbps << ",\n";
  jf << "    \"rdma_write_p50_us\": " << rdma.zero_copy_p50_us << ",\n";
  jf << "    \"rdma_write_p99_us\": " << rdma.zero_copy_p99_us << ",\n";
  jf << "    \"pipelined_28layer_bulk_wall_ms\": " << rdma.pipe_bulk_wall_ms << ",\n";
  jf << "    \"pipelined_28layer_bulk_exposed_ms\": " << rdma.pipe_bulk_exposed_ms << ",\n";
  jf << "    \"pipelined_28layer_wall_ms\": " << rdma.pipe_wall_ms << ",\n";
  jf << "    \"pipelined_28layer_exposed_ms\": " << rdma.pipe_exposed_ms << ",\n";
  jf << "    \"pipelined_28layer_overlap_pct\": " << rdma.pipe_overlap_pct << ",\n";
  jf << "    \"pipelined_28layer_ttft_reduction_pct\": " << rdma.pipe_ttft_reduction_pct << "\n";
  jf << "  },\n";

  jf << "  \"wire_kv_quantization\": {\n";
  jf << "    \"group_size\": 128,\n";
  jf << "    \"kernel_bench_4mib_f32\": [\n";
  for (size_t i = 0; i < kernels.size(); ++i) {
    const auto& k = kernels[i];
    jf << "      {\"precision\": \"" << to_string(k.precision) << "\", "
       << "\"raw_bytes\": " << k.accuracy.raw_f32_bytes << ", "
       << "\"wire_bytes\": " << k.accuracy.wire_bytes << ", "
       << "\"compression_ratio\": " << k.accuracy.compression_ratio << ", "
       << "\"quant_f32_gbps\": " << k.quant_gbps << ", "
       << "\"dequant_f32_gbps\": " << k.dequant_gbps << ", "
       << "\"max_abs_err\": " << k.accuracy.max_abs_err << ", "
       << "\"rmse\": " << k.accuracy.rmse << ", "
       << "\"cosine_similarity\": " << std::setprecision(6) << k.accuracy.cosine_similarity
       << std::setprecision(4) << "}" << (i + 1 < kernels.size() ? "," : "") << "\n";
  }
  jf << "    ],\n";

  jf << "    \"long_context_wire_mb\": {\n";
  jf << "      \"qwen2_5_1_5b_32k\": {\"fp32_mb\": " << calc_long_ctx(qwen, 32768, WirePrecision::kFP32)
     << ", \"fp16_mb\": " << calc_long_ctx(qwen, 32768, WirePrecision::kFP16)
     << ", \"bf16_mb\": " << calc_long_ctx(qwen, 32768, WirePrecision::kBF16)
     << ", \"fp8_e4m3_mb\": " << calc_long_ctx(qwen, 32768, WirePrecision::kFP8_E4M3) << "},\n";
  jf << "      \"qwen2_5_1_5b_128k\": {\"fp32_mb\": " << calc_long_ctx(qwen, 131072, WirePrecision::kFP32)
     << ", \"fp16_mb\": " << calc_long_ctx(qwen, 131072, WirePrecision::kFP16)
     << ", \"bf16_mb\": " << calc_long_ctx(qwen, 131072, WirePrecision::kBF16)
     << ", \"fp8_e4m3_mb\": " << calc_long_ctx(qwen, 131072, WirePrecision::kFP8_E4M3) << "},\n";
  jf << "      \"llama3_8b_32k\": {\"fp32_mb\": " << calc_long_ctx(llama8, 32768, WirePrecision::kFP32)
     << ", \"fp16_mb\": " << calc_long_ctx(llama8, 32768, WirePrecision::kFP16)
     << ", \"bf16_mb\": " << calc_long_ctx(llama8, 32768, WirePrecision::kBF16)
     << ", \"fp8_e4m3_mb\": " << calc_long_ctx(llama8, 32768, WirePrecision::kFP8_E4M3) << "},\n";
  jf << "      \"llama3_8b_128k\": {\"fp32_mb\": " << calc_long_ctx(llama8, 131072, WirePrecision::kFP32)
     << ", \"fp16_mb\": " << calc_long_ctx(llama8, 131072, WirePrecision::kFP16)
     << ", \"bf16_mb\": " << calc_long_ctx(llama8, 131072, WirePrecision::kBF16)
     << ", \"fp8_e4m3_mb\": " << calc_long_ctx(llama8, 131072, WirePrecision::kFP8_E4M3) << "}\n";
  jf << "    },\n";

  auto emit_rows = [&](const char* key, const std::vector<E2eQuantTransferRow>& rows, bool comma) {
    jf << "    \"" << key << "\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
      const auto& r = rows[i];
      jf << "      {\"precision\": \"" << to_string(r.precision) << "\", "
         << "\"raw_kv_bytes\": " << r.raw_kv_bytes << ", "
         << "\"wire_kv_bytes\": " << r.wire_kv_bytes << ", "
         << "\"compression_ratio\": " << r.compression_ratio << ", "
         << "\"wall_ms\": " << r.wall_ms << ", "
         << "\"transfer_ms\": " << r.transfer_ms << ", "
         << "\"effective_f32_gbps\": " << r.effective_f32_gbps << ", "
         << "\"speedup_vs_fp32\": " << r.speedup_vs_fp32 << ", "
         << "\"cosine_similarity\": " << std::setprecision(6) << r.cosine_similarity
         << std::setprecision(4) << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    jf << "    ]" << (comma ? "," : "") << "\n";
  };

  emit_rows("e2e_pipelined_1gbps_rdma_28mib", rdma_quant, true);
  emit_rows("e2e_pipelined_tcp_loopback_crc32_32mib", tcp_quant, false);
  jf << "  }\n";
  jf << "}\n";
  jf.close();

  std::cout << "\nSaved Linux x86_64 extension benchmark results to " << out_path << "\n";
  return 0;
}
