#include "kvmesh/kv_transport.hpp"
#include "kvmesh/pipelined_transfer.hpp"
#include "kvmesh/rdma_transport.hpp"
#include "kvmesh/wire_protocol.hpp"
#include "test_framework.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>
#include <vector>

using namespace kvmesh;
using namespace std::chrono_literals;

namespace {

std::vector<uint8_t> make_pattern(size_t n, uint64_t seed) {
  std::vector<uint8_t> out(n);
  uint64_t x = seed ^ 0x9E3779B97F4A7C15ULL;
  for (size_t i = 0; i < n; ++i) {
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    out[i] = static_cast<uint8_t>((x * 0x2545F4914F6CDD1DULL) >> 56);
  }
  return out;
}

}  // namespace

KVMESH_TEST(rdma_backend_detection_and_descriptor_wire_roundtrip) {
  // Compile-time detection queries must be callable and consistent with macros.
  KVMESH_CHECK_EQ(UcxRdmaTransport::has_native_ucx(), KVMESH_HAS_UCX != 0);
  KVMESH_CHECK_EQ(UcxRdmaTransport::has_native_ibverbs(), KVMESH_HAS_IBVERBS != 0);

  // Descriptor binary serialization + framing roundtrip.
  RdmaRemoteDescriptor desc{};
  desc.remote_addr = 0x00007F1234560000ULL;
  desc.region_id = 42;
  desc.size_bytes = 32ULL * 1024ULL * 1024ULL;
  desc.rkey = 0xCAFEBABEu;
  desc.access_flags = kRdmaAccessDefault;
  desc.qp_num = 109;
  desc.slot_count = 16;
  desc.slot_capacity = 2u * 1024u * 1024u;

  std::array<uint8_t, kRdmaDescriptorBytes> payload{};
  KVMESH_CHECK(encode_rdma_descriptor(payload, desc) == WireStatus::kOk);

  std::array<uint8_t, kFrameHeaderSize + kRdmaDescriptorBytes> frame{};
  size_t written = 0;
  KVMESH_CHECK(encode_frame(frame, MessageType::kRdmaRkeyExchange, kFrameFlagVerifyCrc, 7, payload,
                            written) == WireStatus::kOk);
  KVMESH_CHECK_EQ(written, frame.size());

  FrameHeader hdr{};
  std::span<const uint8_t> decoded_payload{};
  KVMESH_CHECK(decode_frame_view(frame, hdr, decoded_payload, true) == WireStatus::kOk);
  KVMESH_CHECK(hdr.msg_type == MessageType::kRdmaRkeyExchange);

  RdmaRemoteDescriptor decoded{};
  KVMESH_CHECK(decode_rdma_descriptor(decoded_payload, decoded) == WireStatus::kOk);
  KVMESH_CHECK_EQ(decoded.remote_addr, desc.remote_addr);
  KVMESH_CHECK_EQ(decoded.region_id, desc.region_id);
  KVMESH_CHECK_EQ(decoded.size_bytes, desc.size_bytes);
  KVMESH_CHECK_EQ(decoded.rkey, desc.rkey);
  KVMESH_CHECK_EQ(decoded.access_flags, desc.access_flags);
  KVMESH_CHECK_EQ(decoded.qp_num, desc.qp_num);
  KVMESH_CHECK_EQ(decoded.slot_count, desc.slot_count);
  KVMESH_CHECK_EQ(decoded.slot_capacity, desc.slot_capacity);

  // Requesting UCX without physical IB/UCX NICs cleanly falls back to loopback emulation.
  RdmaTransportConfig cfg{};
  cfg.channel_name = make_unique_shm_name("rdmfb");
  cfg.preferred_backend = RdmaBackendKind::kUcxUcp;
  cfg.slot_count = 4;
  cfg.slot_capacity = 16 * 1024;
  TransportStatus st = TransportStatus::kOk;
  auto rdma = UcxRdmaTransport::create(cfg, &st);
  KVMESH_CHECK(rdma != nullptr);
  KVMESH_CHECK(st == TransportStatus::kOk);
  if (!UcxRdmaTransport::has_native_ucx() && !UcxRdmaTransport::has_native_ibverbs()) {
    KVMESH_CHECK(rdma->active_backend() == RdmaBackendKind::kLoopbackEmulation);
    KVMESH_CHECK_EQ(rdma->name(), std::string_view("rdma_verbs_loopback"));
  }
}

KVMESH_TEST(rdma_mr_registration_rkey_bounds_and_access_validation) {
  RdmaTransportConfig cfg{};
  cfg.channel_name = make_unique_shm_name("rdmvr");
  cfg.preferred_backend = RdmaBackendKind::kLoopbackEmulation;
  cfg.slot_count = 4;
  cfg.slot_capacity = 16 * 1024;
  cfg.remote_access_flags = kRdmaAccessDefault;
  cfg.verify_crc = true;

  auto server = UcxRdmaTransport::create(cfg);
  KVMESH_CHECK(server != nullptr);
  auto client = UcxRdmaTransport::attach(cfg.channel_name, true,
                                         /*require_explicit_rkey_exchange=*/true);
  KVMESH_CHECK(client != nullptr);
  KVMESH_CHECK(!client->is_remote_connected());

  // Before rkey exchange, one-sided RDMA WRITE must fail cleanly.
  std::vector<uint8_t> src_buf = make_pattern(4096, 123);
  std::vector<uint8_t> dst_buf(4096, 0);
  const auto src_mr = client->register_rdma_mr(src_buf.data(), src_buf.size(), kRdmaAccessLocalWrite);
  const auto dst_mr = client->register_rdma_mr(dst_buf.data(), dst_buf.size(), kRdmaAccessLocalWrite);
  const auto ro_mr = client->register_rdma_mr(dst_buf.data(), dst_buf.size(), kRdmaAccessNone);
  KVMESH_CHECK(src_mr.handle.is_registered);
  KVMESH_CHECK(src_mr.lkey != 0u);
  KVMESH_CHECK(src_mr.rkey != 0u);

  const auto rdesc = server->export_recv_ring_descriptor();
  RdmaWorkRequest wr{};
  wr.wr_id = 1;
  wr.opcode = RdmaOpcode::kRdmaWrite;
  wr.local_addr = src_buf.data();
  wr.lkey = src_mr.lkey;
  wr.remote_addr = rdesc.remote_addr;
  wr.rkey = rdesc.rkey;
  wr.length = src_buf.size();
  KVMESH_CHECK(client->post_rdma_write(wr) == TransportStatus::kInvalidArgument);

  std::array<RdmaWorkCompletion, 4> wcs{};
  KVMESH_CHECK_EQ(client->poll_send_cq(wcs), 1u);
  KVMESH_CHECK(wcs[0].status == RdmaWcStatus::kWrFlushErr);

  // Perform control-plane rkey exchange.
  KVMESH_CHECK(client->connect_remote_descriptor(rdesc) == TransportStatus::kOk);
  KVMESH_CHECK(client->is_remote_connected());
  KVMESH_CHECK_EQ(client->rdma_stats().rkey_exchanges, 1ULL);

  // 1. Wrong lkey -> kInvalidMr.
  wr.wr_id = 2;
  wr.lkey = src_mr.lkey ^ 0xFFFFu;
  KVMESH_CHECK(client->post_rdma_write(wr) == TransportStatus::kInvalidArgument);
  KVMESH_CHECK_EQ(client->poll_send_cq(wcs), 1u);
  KVMESH_CHECK(wcs[0].status == RdmaWcStatus::kInvalidMr);

  // 2. Local out-of-bounds -> kLocLenErr.
  wr.wr_id = 3;
  wr.lkey = src_mr.lkey;
  wr.length = src_buf.size() + 64u;
  KVMESH_CHECK(client->post_rdma_write(wr) == TransportStatus::kInvalidArgument);
  KVMESH_CHECK_EQ(client->poll_send_cq(wcs), 1u);
  KVMESH_CHECK(wcs[0].status == RdmaWcStatus::kLocLenErr);

  // 3. Wrong rkey -> kRemAccessErr.
  wr.wr_id = 4;
  wr.length = src_buf.size();
  wr.rkey = rdesc.rkey ^ 0x1u;
  KVMESH_CHECK(client->post_rdma_write(wr) == TransportStatus::kInvalidArgument);
  KVMESH_CHECK_EQ(client->poll_send_cq(wcs), 1u);
  KVMESH_CHECK(wcs[0].status == RdmaWcStatus::kRemAccessErr);

  // 4. Remote out-of-bounds -> kLocLenErr.
  wr.wr_id = 5;
  wr.rkey = rdesc.rkey;
  wr.remote_addr = rdesc.remote_addr + rdesc.size_bytes - 100u;
  wr.length = 512u;
  KVMESH_CHECK(client->post_rdma_write(wr) == TransportStatus::kInvalidArgument);
  KVMESH_CHECK_EQ(client->poll_send_cq(wcs), 1u);
  KVMESH_CHECK(wcs[0].status == RdmaWcStatus::kLocLenErr);

  // 5. Valid one-sided RDMA_WRITE_WITH_IMM -> succeeds and posts to BOTH send CQ and remote recv CQ!
  wr.wr_id = 6;
  wr.opcode = RdmaOpcode::kRdmaWriteWithImm;
  wr.remote_addr = rdesc.remote_addr + 128u;
  wr.length = src_buf.size();
  wr.imm_data = 0x12345678u;
  KVMESH_CHECK(client->post_rdma_write(wr) == TransportStatus::kOk);

  KVMESH_CHECK_EQ(client->poll_send_cq(wcs), 1u);
  KVMESH_CHECK(wcs[0].status == RdmaWcStatus::kSuccess);
  KVMESH_CHECK_EQ(wcs[0].wr_id, 6ULL);
  KVMESH_CHECK_EQ(wcs[0].byte_len, src_buf.size());
  KVMESH_CHECK(wcs[0].has_imm);
  KVMESH_CHECK_EQ(wcs[0].imm_data, 0x12345678u);

  std::array<RdmaWorkCompletion, 4> rwcs{};
  KVMESH_CHECK_EQ(server->poll_recv_cq(rwcs), 1u);
  KVMESH_CHECK(rwcs[0].status == RdmaWcStatus::kSuccess);
  KVMESH_CHECK_EQ(rwcs[0].wr_id, 6ULL);
  KVMESH_CHECK_EQ(rwcs[0].imm_data, 0x12345678u);

  // 6. RDMA_READ into local MR lacking kRdmaAccessLocalWrite must fail with kLocProtErr.
  RdmaWorkRequest rwr{};
  rwr.wr_id = 7;
  rwr.opcode = RdmaOpcode::kRdmaRead;
  rwr.local_addr = dst_buf.data();
  rwr.lkey = ro_mr.lkey;
  rwr.remote_addr = rdesc.remote_addr + 128u;
  rwr.rkey = rdesc.rkey;
  rwr.length = dst_buf.size();
  KVMESH_CHECK(client->post_rdma_read(rwr) == TransportStatus::kInvalidArgument);
  KVMESH_CHECK_EQ(client->poll_send_cq(wcs), 1u);
  KVMESH_CHECK(wcs[0].status == RdmaWcStatus::kLocProtErr);

  // 7. Valid RDMA_READ into writable local MR recovers exact written bytes!
  rwr.wr_id = 8;
  rwr.lkey = dst_mr.lkey;
  KVMESH_CHECK(client->post_rdma_read(rwr) == TransportStatus::kOk);
  KVMESH_CHECK_EQ(client->poll_send_cq(wcs), 1u);
  KVMESH_CHECK(wcs[0].status == RdmaWcStatus::kSuccess);
  KVMESH_CHECK(dst_buf == src_buf);

  // 8. Remote read-only channel must reject RDMA_WRITE with kRemAccessErr.
  RdmaTransportConfig ro_cfg = cfg;
  ro_cfg.channel_name = make_unique_shm_name("rdmro");
  ro_cfg.remote_access_flags = kRdmaAccessRemoteRead;  // No RemoteWrite!
  auto ro_chan = UcxRdmaTransport::create(ro_cfg);
  KVMESH_CHECK(ro_chan != nullptr);
  const auto ro_local = ro_chan->register_rdma_mr(src_buf.data(), src_buf.size(), kRdmaAccessLocalWrite);
  const auto ro_desc = ro_chan->export_recv_ring_descriptor();
  RdmaWorkRequest bad_w{};
  bad_w.wr_id = 9;
  bad_w.opcode = RdmaOpcode::kRdmaWrite;
  bad_w.local_addr = src_buf.data();
  bad_w.lkey = ro_local.lkey;
  bad_w.remote_addr = ro_desc.remote_addr;
  bad_w.rkey = ro_desc.rkey;
  bad_w.length = 256u;
  KVMESH_CHECK(ro_chan->post_rdma_write(bad_w) == TransportStatus::kInvalidArgument);
  KVMESH_CHECK_EQ(ro_chan->poll_send_cq(wcs), 1u);
  KVMESH_CHECK(wcs[0].status == RdmaWcStatus::kRemAccessErr);

  // 9. Deregistering local MR invalidates subsequent use of its lkey.
  KVMESH_CHECK(client->deregister_rdma_mr(src_mr.handle.region_id));
  KVMESH_CHECK(!client->deregister_rdma_mr(src_mr.handle.region_id));
  wr.wr_id = 10;
  wr.opcode = RdmaOpcode::kRdmaWrite;
  KVMESH_CHECK(client->post_rdma_write(wr) == TransportStatus::kInvalidArgument);
  KVMESH_CHECK(client->rdma_stats().protection_errors >= 4ULL);
  KVMESH_CHECK(client->rdma_stats().bounds_errors >= 2ULL);
}

KVMESH_TEST(rdma_zero_copy_registered_mr_and_crc_corruption_recovery) {
  RdmaTransportConfig cfg{};
  cfg.channel_name = make_unique_shm_name("rdmzc");
  cfg.preferred_backend = RdmaBackendKind::kLoopbackEmulation;
  cfg.slot_count = 8;
  cfg.slot_capacity = 32 * 1024;
  cfg.verify_crc = true;

  auto rx_ep = UcxRdmaTransport::create(cfg);
  auto tx_ep = UcxRdmaTransport::attach(cfg.channel_name, true,
                                        /*require_explicit_rkey_exchange=*/true);
  KVMESH_CHECK(rx_ep != nullptr);
  KVMESH_CHECK(tx_ep != nullptr);

  // Exchange descriptor & connect QP.
  std::array<uint8_t, kRdmaDescriptorBytes> wire_desc{};
  KVMESH_CHECK(encode_rdma_descriptor(wire_desc, rx_ep->export_recv_ring_descriptor()) ==
               WireStatus::kOk);
  RdmaRemoteDescriptor parsed{};
  KVMESH_CHECK(decode_rdma_descriptor(wire_desc, parsed) == WireStatus::kOk);
  KVMESH_CHECK(tx_ep->connect_remote_descriptor(parsed) == TransportStatus::kOk);

  // Register a KV buffer -> send_registered_chunk performs zero-copy one-sided RDMA WRITE.
  auto kv0 = make_pattern(8192, 777);
  auto kv1 = make_pattern(8192, 888);
  const auto mr0 = tx_ep->register_rdma_mr(kv0.data(), kv0.size(), kRdmaAccessLocalWrite);
  const auto mr1 = tx_ep->register_rdma_mr(kv1.data(), kv1.size(), kRdmaAccessLocalWrite);

  KvLayerChunkHeader m0{};
  m0.request_id = 42;
  m0.layer_id = 0;
  m0.num_layers = 2;
  m0.kv_bytes = kv0.size();
  KVMESH_CHECK(tx_ep->send_registered_chunk(mr0, 0, m0, 1000ms) == TransportStatus::kOk);

  KvLayerChunkHeader m1 = m0;
  m1.layer_id = 1;
  KVMESH_CHECK(tx_ep->send_registered_chunk(mr1, 0, m1, 1000ms) == TransportStatus::kOk);
  KVMESH_CHECK_EQ(tx_ep->stats().zero_copy_sends, 2ULL);

  // Inject bit flip in slot 0 -> must reject with kCorruptFrame and still deliver slot 1!
  auto raw0 = rx_ep->raw_slot_bytes_for_testing(0);
  raw0[kFrameHeaderSize + kKvLayerChunkHeaderSize + 42] ^= 0x40u;

  KvChunkPacket pkt{};
  KVMESH_CHECK(rx_ep->recv_chunk(pkt, 500ms) == TransportStatus::kCorruptFrame);
  KVMESH_CHECK_EQ(rx_ep->stats().crc_errors, 1ULL);

  KVMESH_CHECK(rx_ep->recv_chunk(pkt, 500ms) == TransportStatus::kOk);
  KVMESH_CHECK_EQ(pkt.meta.layer_id, 1u);
  KVMESH_CHECK((pkt.frame_flags & kFrameFlagZeroCopy) != 0u);
  KVMESH_CHECK(pkt.kv_data == kv1);
}

KVMESH_TEST(rdma_pipelined_transfer_engine_zero_changes_multithreaded) {
  RdmaTransportConfig cfg{};
  cfg.channel_name = make_unique_shm_name("rdmpip");
  cfg.preferred_backend = RdmaBackendKind::kLoopbackEmulation;
  cfg.slot_count = 16;
  cfg.slot_capacity = 64 * 1024;
  cfg.verify_crc = true;

  auto decode_rdma = UcxRdmaTransport::create(cfg);
  auto prefill_rdma = UcxRdmaTransport::attach(cfg.channel_name, true,
                                               /*require_explicit_rkey_exchange=*/true);
  KVMESH_CHECK(decode_rdma != nullptr);
  KVMESH_CHECK(prefill_rdma != nullptr);
  KVMESH_CHECK(prefill_rdma->connect_remote_descriptor(decode_rdma->export_recv_ring_descriptor()) ==
               TransportStatus::kOk);

  // Plug UcxRdmaTransport directly into PipelinedTransferEngine with ZERO changes!
  PipelinedTransferEngine engine(*prefill_rdma);
  DecodeTransferReceiver receiver(*decode_rdma);

  ModelKvGeometry geom{};
  geom.num_layers = 24;  // Exceeds 16-slot ring -> exercises full wrap-around + backpressure!
  geom.n_kv_heads = 2;
  geom.head_dim = 128;
  geom.dtype_bytes = 2;

  TransferRequestSpec spec{};
  spec.request_id = 303;
  spec.geometry = geom;
  spec.prompt_tokens = 32;  // 32 KiB / layer * 24 = 768 KiB
  spec.ttft_budget_ms = 500.0;
  spec.estimated_prefill_ms = 20.0;
  spec.mode = TransferMode::kLayerWisePipelined;

  ReceivedRequestKv rx_kv{};
  std::atomic<bool> rx_ok{false};
  std::thread decode_t([&]() {
    rx_ok.store(receiver.receive_request(303, geom.num_layers, rx_kv, 3000ms) == TransportStatus::kOk);
  });

  const auto rep = engine.execute(spec, [](uint32_t layer_id, std::span<uint8_t> dst) {
    const auto pat = make_pattern(dst.size(), 5000 + layer_id);
    std::memcpy(dst.data(), pat.data(), pat.size());
  });
  decode_t.join();
  engine.shutdown();

  KVMESH_CHECK(rx_ok.load());
  KVMESH_CHECK(!rep.fell_back_to_colocated);
  KVMESH_CHECK(rep.last_status == TransportStatus::kOk);
  KVMESH_CHECK_EQ(rep.layers_transferred, geom.num_layers);
  KVMESH_CHECK(rx_kv.complete());
  KVMESH_CHECK_EQ(decode_rdma->stats().crc_errors, 0ULL);
  KVMESH_CHECK_EQ(prefill_rdma->rdma_stats().rdma_write_imm_posted, geom.num_layers);
  KVMESH_CHECK_EQ(prefill_rdma->rdma_stats().protection_errors, 0ULL);

  for (uint32_t l = 0; l < geom.num_layers; ++l) {
    const auto expected = make_pattern(32768, 5000 + l);
    KVMESH_CHECK(rx_kv.layer_blobs[l] == expected);
  }
}

int main() {
  return kvmesh::test::run_all_tests();
}
