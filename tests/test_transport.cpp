#include "kvmesh/kv_transport.hpp"
#include "kvmesh/wire_protocol.hpp"
#include "test_framework.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <limits>
#include <set>
#include <string>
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

KVMESH_TEST(wire_crc32_standard_vector) {
  const std::string input = "123456789";
  const std::span<const uint8_t> bytes(
      reinterpret_cast<const uint8_t*>(input.data()), input.size());
  // IEEE 802.3 CRC32 standard check value for "123456789" is 0xCBF43926.
  KVMESH_CHECK_EQ(crc32_compute(bytes), 0xCBF43926u);

  // Incremental update must match one-shot computation.
  uint32_t inc = crc32_compute(bytes.subspan(0, 4));
  inc = crc32_update(inc, bytes.subspan(4));
  KVMESH_CHECK_EQ(inc, 0xCBF43926u);
}

KVMESH_TEST(wire_frame_roundtrip_and_corruption_rejection) {
  KvLayerChunkHeader meta{};
  meta.request_id = 42;
  meta.layer_id = 7;
  meta.num_layers = 28;
  meta.token_start = 0;
  meta.num_tokens = 2048;
  meta.n_kv_heads = 2;
  meta.head_dim = 128;
  meta.dtype_bytes = 2;
  meta.kv_bytes = meta.expected_kv_bytes();
  meta.emit_timestamp_ns = 123456789ULL;

  // Qwen2.5-1.5B GQA: 2 * 2 * 128 * 2048 * 2 = 2,097,152 bytes (2 MiB / layer).
  KVMESH_CHECK_EQ(meta.kv_bytes, 2097152ULL);

  std::vector<uint8_t> payload(kKvLayerChunkHeaderSize + 1024);
  meta.kv_bytes = 1024;
  KVMESH_CHECK(encode_kv_layer_chunk_header(payload, meta) == WireStatus::kOk);
  auto kv = make_pattern(1024, 99);
  std::memcpy(payload.data() + kKvLayerChunkHeaderSize, kv.data(), kv.size());

  std::vector<uint8_t> frame(kFrameHeaderSize + payload.size());
  size_t written = 0;
  KVMESH_CHECK(encode_frame(frame, MessageType::kKvLayerChunk, kFrameFlagVerifyCrc,
                            101, payload, written) == WireStatus::kOk);
  KVMESH_CHECK_EQ(written, frame.size());

  FrameHeader decoded_hdr{};
  std::span<const uint8_t> decoded_payload{};
  KVMESH_CHECK(decode_frame_view(frame, decoded_hdr, decoded_payload) == WireStatus::kOk);
  KVMESH_CHECK_EQ(decoded_hdr.seq_id, 101ULL);
  KVMESH_CHECK_EQ(decoded_payload.size(), payload.size());

  KvLayerChunkHeader decoded_meta{};
  KVMESH_CHECK(decode_kv_layer_chunk_header(decoded_payload, decoded_meta) == WireStatus::kOk);
  KVMESH_CHECK_EQ(decoded_meta.request_id, 42ULL);
  KVMESH_CHECK_EQ(decoded_meta.layer_id, 7u);
  KVMESH_CHECK_EQ(decoded_meta.emit_timestamp_ns, 123456789ULL);

  // Flip a bit in payload -> must reject with kPayloadCrcMismatch.
  auto bad_payload = frame;
  bad_payload[kFrameHeaderSize + kKvLayerChunkHeaderSize + 17] ^= 0x04u;
  KVMESH_CHECK(decode_frame_view(bad_payload, decoded_hdr, decoded_payload) ==
               WireStatus::kPayloadCrcMismatch);

  // Flip a bit in header -> must reject with kHeaderCrcMismatch.
  auto bad_hdr = frame;
  bad_hdr[16] ^= 0x01u;
  KVMESH_CHECK(decode_frame_view(bad_hdr, decoded_hdr, decoded_payload) ==
               WireStatus::kHeaderCrcMismatch);

  // Corrupt magic -> kBadMagic.
  auto bad_magic = frame;
  bad_magic[0] ^= 0xFFu;
  KVMESH_CHECK(decode_frame_view(bad_magic, decoded_hdr, decoded_payload) ==
               WireStatus::kBadMagic);

  // Truncated frame -> kTruncated.
  KVMESH_CHECK(decode_frame_view(std::span<const uint8_t>(frame.data(), frame.size() - 5),
                                 decoded_hdr, decoded_payload) == WireStatus::kTruncated);

  // Request & Control headers roundtrip.
  RequestHeader req{};
  req.request_id = 777;
  req.prefix_hash = 0xDEADBEEFCAFEBABEULL;
  req.prompt_tokens = 4096;
  req.max_output_tokens = 256;
  req.ttft_slo_ms = 200;
  req.tpot_slo_ms = 25;
  req.priority = 3;
  std::array<uint8_t, kRequestHeaderSize> req_buf{};
  KVMESH_CHECK(encode_request_header(req_buf, req) == WireStatus::kOk);
  RequestHeader req_out{};
  KVMESH_CHECK(decode_request_header(req_buf, req_out) == WireStatus::kOk);
  KVMESH_CHECK_EQ(req_out.prefix_hash, req.prefix_hash);
  KVMESH_CHECK_EQ(req_out.prompt_tokens, 4096u);

  ControlHeader ctrl{};
  ctrl.request_id = 888;
  ctrl.control_code = 2;
  ctrl.queue_depth = 14;
  ctrl.available_bytes = 64ULL * 1024ULL * 1024ULL;
  std::array<uint8_t, kControlHeaderSize> ctrl_buf{};
  KVMESH_CHECK(encode_control_header(ctrl_buf, ctrl) == WireStatus::kOk);
  ControlHeader ctrl_out{};
  KVMESH_CHECK(decode_control_header(ctrl_buf, ctrl_out) == WireStatus::kOk);
  KVMESH_CHECK_EQ(ctrl_out.available_bytes, ctrl.available_bytes);
}

KVMESH_TEST(posix_shm_zero_copy_roundtrip_and_raii_cleanup) {
  const std::string shm_name = make_unique_shm_name("zc");
  {
    ShmTransportConfig cfg{};
    cfg.shm_name = shm_name;
    cfg.slot_count = 8;
    cfg.slot_capacity = 64 * 1024;
    cfg.verify_crc = true;

    TransportStatus st = TransportStatus::kOk;
    auto producer = PosixShmTransport::create(cfg, &st);
    KVMESH_CHECK(producer != nullptr);
    KVMESH_CHECK(st == TransportStatus::kOk);

    auto consumer = PosixShmTransport::attach(shm_name, true, &st);
    KVMESH_CHECK(consumer != nullptr);
    KVMESH_CHECK(st == TransportStatus::kOk);

    auto reg = producer->register_memory_region(producer.get(), 4096);
    KVMESH_CHECK(reg.is_registered);

    // Zero-copy write directly into mmap'd slot.
    PosixShmTransport::ZeroCopyWriteSlot wslot;
    KVMESH_CHECK(producer->acquire_write_slot(wslot, 500ms) == TransportStatus::kOk);
    const auto pattern = make_pattern(32768, 12345);
    std::memcpy(wslot.kv_payload_buffer().data(), pattern.data(), pattern.size());

    KvLayerChunkHeader meta{};
    meta.request_id = 9001;
    meta.layer_id = 3;
    meta.num_layers = 28;
    meta.num_tokens = 64;
    meta.n_kv_heads = 2;
    meta.head_dim = 128;
    meta.dtype_bytes = 2;
    meta.kv_bytes = pattern.size();
    KVMESH_CHECK(wslot.commit(meta) == TransportStatus::kOk);

    // Zero-copy read directly from mmap'd slot.
    PosixShmTransport::ZeroCopyReadSlot rslot;
    KVMESH_CHECK(consumer->acquire_read_slot(rslot, 500ms) == TransportStatus::kOk);
    KVMESH_CHECK_EQ(rslot.meta().request_id, 9001ULL);
    KVMESH_CHECK_EQ(rslot.meta().layer_id, 3u);
    KVMESH_CHECK_EQ(rslot.kv_payload().size(), pattern.size());
    KVMESH_CHECK(std::equal(pattern.begin(), pattern.end(), rslot.kv_payload().begin()));
    rslot.release();

    KVMESH_CHECK_EQ(producer->stats().zero_copy_sends, 1ULL);
    KVMESH_CHECK_EQ(consumer->stats().zero_copy_recvs, 1ULL);
  }

  // Verify creator destructor executed shm_unlink cleanly.
  TransportStatus st = TransportStatus::kOk;
  auto ghost = PosixShmTransport::attach(shm_name, true, &st);
  KVMESH_CHECK(ghost == nullptr);
  KVMESH_CHECK(st == TransportStatus::kSystemError);
}

KVMESH_TEST(posix_shm_crc_corruption_rejection_and_recovery) {
  ShmTransportConfig cfg{};
  cfg.shm_name = make_unique_shm_name("crc");
  cfg.slot_count = 4;
  cfg.slot_capacity = 16 * 1024;
  cfg.verify_crc = true;

  auto shm = PosixShmTransport::create(cfg);
  KVMESH_CHECK(shm != nullptr);

  const auto p0 = make_pattern(4096, 1);
  const auto p1 = make_pattern(4096, 2);

  KvLayerChunkHeader m0{};
  m0.request_id = 1;
  m0.layer_id = 0;
  m0.kv_bytes = p0.size();
  KVMESH_CHECK(shm->send_chunk(m0, p0, 200ms) == TransportStatus::kOk);

  KvLayerChunkHeader m1 = m0;
  m1.layer_id = 1;
  KVMESH_CHECK(shm->send_chunk(m1, p1, 200ms) == TransportStatus::kOk);

  // Corrupt one byte inside slot 0's KV payload in flight.
  auto raw_slot0 = shm->raw_slot_bytes_for_testing(0);
  raw_slot0[kFrameHeaderSize + kKvLayerChunkHeaderSize + 100] ^= 0x80u;

  KvChunkPacket pkt{};
  KVMESH_CHECK(shm->recv_chunk(pkt, 200ms) == TransportStatus::kCorruptFrame);
  KVMESH_CHECK_EQ(shm->stats().crc_errors, 1ULL);

  // Subsequent intact slot 1 must still be readable without deadlocking the ring.
  KVMESH_CHECK(shm->recv_chunk(pkt, 200ms) == TransportStatus::kOk);
  KVMESH_CHECK_EQ(pkt.meta.layer_id, 1u);
  KVMESH_CHECK(pkt.kv_data == p1);
}

KVMESH_TEST(posix_shm_multithreaded_ring_wraparound) {
  ShmTransportConfig cfg{};
  cfg.shm_name = make_unique_shm_name("mt");
  cfg.slot_count = 8;
  cfg.slot_capacity = 32 * 1024;
  cfg.verify_crc = true;

  auto shm = PosixShmTransport::create(cfg);
  KVMESH_CHECK(shm != nullptr);

  constexpr uint32_t kTotalChunks = 64;  // 8 full wrap-arounds of 8-slot ring.
  constexpr size_t kChunkBytes = 16384;

  std::atomic<bool> producer_ok{true};
  std::thread producer([&]() {
    for (uint32_t i = 0; i < kTotalChunks; ++i) {
      auto data = make_pattern(kChunkBytes, 1000 + i);
      KvLayerChunkHeader meta{};
      meta.request_id = 55;
      meta.layer_id = i;
      meta.num_layers = kTotalChunks;
      meta.kv_bytes = kChunkBytes;
      if (shm->send_chunk(meta, data, 2000ms) != TransportStatus::kOk) {
        producer_ok.store(false);
        return;
      }
    }
  });

  uint32_t received = 0;
  for (uint32_t i = 0; i < kTotalChunks; ++i) {
    KvChunkPacket pkt{};
    KVMESH_CHECK(shm->recv_chunk(pkt, 2000ms) == TransportStatus::kOk);
    KVMESH_CHECK_EQ(pkt.meta.layer_id, i);
    const auto expected = make_pattern(kChunkBytes, 1000 + i);
    KVMESH_CHECK(pkt.kv_data == expected);
    ++received;
  }

  producer.join();
  KVMESH_CHECK(producer_ok.load());
  KVMESH_CHECK_EQ(received, kTotalChunks);
  KVMESH_CHECK_EQ(shm->stats().crc_errors, 0ULL);
}

KVMESH_TEST(tcp_kqueue_multithreaded_transfer_and_corruption_rejection) {
  TcpTransportConfig server_cfg{};
  server_cfg.host = "127.0.0.1";
  server_cfg.port = 0;  // ephemeral
  server_cfg.verify_crc = true;

  TcpKqueueServer server(server_cfg);
  KVMESH_CHECK(server.start() == TransportStatus::kOk);
  const uint16_t port = server.bound_port();
  KVMESH_CHECK(port > 0);

  constexpr int kNumClients = 4;
  constexpr int kChunksPerClient = 12;
  constexpr size_t kPayloadBytes = 8192;

  std::atomic<int> send_failures{0};
  std::vector<std::thread> clients;
  for (int c = 0; c < kNumClients; ++c) {
    clients.emplace_back([&, c]() {
      auto client = TcpSocketTransport::connect("127.0.0.1", port, 2000ms, true);
      if (!client) {
        send_failures.fetch_add(1);
        return;
      }
      for (int l = 0; l < kChunksPerClient; ++l) {
        KvLayerChunkHeader meta{};
        meta.request_id = static_cast<uint64_t>(c + 1);
        meta.layer_id = static_cast<uint32_t>(l);
        meta.num_layers = kChunksPerClient;
        meta.kv_bytes = kPayloadBytes;
        auto data = make_pattern(kPayloadBytes, static_cast<uint64_t>(c * 100 + l));
        if (client->send_chunk(meta, data, 2000ms) != TransportStatus::kOk) {
          send_failures.fetch_add(1);
          return;
        }
      }
    });
  }

  // Also test partial-byte framing + CRC corruption rejection on a separate client.
  std::thread corrupt_client([&]() {
    auto client = TcpSocketTransport::connect("127.0.0.1", port, 2000ms, true);
    if (!client) {
      return;
    }
    std::vector<uint8_t> payload(kKvLayerChunkHeaderSize + 256, 0xAB);
    KvLayerChunkHeader meta{};
    meta.request_id = 999;
    meta.layer_id = 0;
    meta.kv_bytes = 256;
    (void)encode_kv_layer_chunk_header(payload, meta);
    std::vector<uint8_t> raw(kFrameHeaderSize + payload.size());
    size_t written = 0;
    (void)encode_frame(raw, MessageType::kKvLayerChunk, kFrameFlagVerifyCrc, 1, payload, written);
    // Flip a bit in the payload so the server must reject it on CRC check.
    raw[kFrameHeaderSize + kKvLayerChunkHeaderSize + 10] ^= 0xFFu;
    // Drip-feed in 11-byte slices to test partial TCP stream reassembly too.
    for (size_t off = 0; off < written; off += 11) {
      const size_t n = std::min<size_t>(11, written - off);
      if (client->send_raw_bytes(std::span<const uint8_t>(raw.data() + off, n), 1000ms) !=
          TransportStatus::kOk) {
        break;
      }
    }
  });

  std::set<std::pair<uint64_t, uint32_t>> seen;
  const int expected_total = kNumClients * kChunksPerClient;
  for (int i = 0; i < expected_total; ++i) {
    KvChunkPacket pkt{};
    KVMESH_CHECK(server.recv_chunk(pkt, 5000ms) == TransportStatus::kOk);
    KVMESH_CHECK(pkt.meta.request_id >= 1 && pkt.meta.request_id <= kNumClients);
    const auto expected =
        make_pattern(kPayloadBytes, (pkt.meta.request_id - 1) * 100 + pkt.meta.layer_id);
    KVMESH_CHECK(pkt.kv_data == expected);
    seen.insert({pkt.meta.request_id, pkt.meta.layer_id});
  }

  for (auto& t : clients) {
    t.join();
  }
  corrupt_client.join();

  // Wait briefly for server to process corrupt connection's CRC failure.
  for (int retry = 0; retry < 50 && server.stats().crc_errors == 0; ++retry) {
    std::this_thread::sleep_for(10ms);
  }

  KVMESH_CHECK_EQ(send_failures.load(), 0);
  KVMESH_CHECK_EQ(seen.size(), static_cast<size_t>(expected_total));
  KVMESH_CHECK(server.stats().crc_errors >= 1ULL);

  server.stop();
}

KVMESH_TEST(posix_shm_overflow_and_truncated_segment_safety) {
  // Reject overflowing slot_capacity (align_up_64 overflow / > kMaxFramePayloadBytes).
  ShmTransportConfig bad_cfg{};
  bad_cfg.shm_name = make_unique_shm_name("ovf");
  bad_cfg.slot_count = 4;
  bad_cfg.slot_capacity = std::numeric_limits<uint32_t>::max() - 16u;
  TransportStatus st = TransportStatus::kOk;
  KVMESH_CHECK(PosixShmTransport::create(bad_cfg, &st) == nullptr);
  KVMESH_CHECK(st == TransportStatus::kInvalidArgument);

  // Create a 0-byte POSIX SHM segment -> attach() must fail safely without SIGBUS!
  const std::string trunc_name = make_unique_shm_name("trn");
  ::shm_unlink(trunc_name.c_str());
  const int raw_fd = ::shm_open(trunc_name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
  KVMESH_CHECK(raw_fd >= 0);
  ::close(raw_fd);

  auto attached = PosixShmTransport::attach(trunc_name, true, &st);
  KVMESH_CHECK(attached == nullptr);
  KVMESH_CHECK(st == TransportStatus::kSystemError);
  ::shm_unlink(trunc_name.c_str());

  // Verify buffered send_chunk/recv_chunk preserve frame_flags and do not
  // falsely increment zero_copy_sends / zero_copy_recvs.
  ShmTransportConfig ok_cfg{};
  ok_cfg.shm_name = make_unique_shm_name("buf");
  ok_cfg.slot_count = 4;
  ok_cfg.slot_capacity = 8192;
  ok_cfg.verify_crc = true;
  auto shm = PosixShmTransport::create(ok_cfg);
  KVMESH_CHECK(shm != nullptr);

  auto data = make_pattern(1024, 55);
  KvLayerChunkHeader meta{};
  meta.request_id = 7;
  meta.layer_id = 0;
  meta.kv_bytes = data.size();
  KVMESH_CHECK(shm->send_chunk(meta, data, 200ms) == TransportStatus::kOk);
  KvChunkPacket pkt{};
  KVMESH_CHECK(shm->recv_chunk(pkt, 200ms) == TransportStatus::kOk);
  KVMESH_CHECK_EQ(shm->stats().zero_copy_sends, 0ULL);
  KVMESH_CHECK_EQ(shm->stats().zero_copy_recvs, 0ULL);
  KVMESH_CHECK((pkt.frame_flags & kFrameFlagVerifyCrc) != 0u);
  KVMESH_CHECK((pkt.frame_flags & kFrameFlagZeroCopy) == 0u);
}

KVMESH_TEST(tcp_kqueue_backpressure_and_empty_timeout_status) {
  TcpTransportConfig scfg{};
  scfg.host = "127.0.0.1";
  scfg.port = 0;
  scfg.verify_crc = true;
  scfg.max_recv_queue = 4;  // Small queue to exercise real EVFILT_READ pause/resume

  TcpKqueueServer server(scfg);
  KVMESH_CHECK(server.start() == TransportStatus::kOk);

  // Empty queue recv must return kTimeout, never spurious kOk!
  KvChunkPacket empty_pkt{};
  KVMESH_CHECK(server.recv_chunk(empty_pkt, 20ms) == TransportStatus::kTimeout);

  // Concurrent sends over a shared TcpSocketTransport (verifying send_mu_ safety)
  // while triggering server backpressure high-watermark (> 4 queued frames).
  auto client = TcpSocketTransport::connect("127.0.0.1", server.bound_port(), 2000ms, true);
  KVMESH_CHECK(client != nullptr);

  constexpr int kTotal = 20;
  std::atomic<int> send_errs{0};
  std::thread t1([&]() {
    auto p = make_pattern(2048, 1);
    for (int i = 0; i < kTotal / 2; ++i) {
      KvLayerChunkHeader m{};
      m.request_id = 1;
      m.layer_id = static_cast<uint32_t>(i);
      m.kv_bytes = p.size();
      if (client->send_chunk(m, p, 3000ms) != TransportStatus::kOk) {
        send_errs.fetch_add(1);
      }
    }
  });
  std::thread t2([&]() {
    auto p = make_pattern(2048, 2);
    for (int i = 0; i < kTotal / 2; ++i) {
      KvLayerChunkHeader m{};
      m.request_id = 2;
      m.layer_id = static_cast<uint32_t>(i);
      m.kv_bytes = p.size();
      if (client->send_chunk(m, p, 3000ms) != TransportStatus::kOk) {
        send_errs.fetch_add(1);
      }
    }
  });

  // Pause briefly so server hits max_recv_queue=4 and exercises read pause, then drain all 20.
  std::this_thread::sleep_for(30ms);
  int received = 0;
  bool recv_ok = true;
  for (int i = 0; i < kTotal; ++i) {
    KvChunkPacket pkt{};
    if (server.recv_chunk(pkt, 3000ms) != TransportStatus::kOk) {
      recv_ok = false;
      break;
    }
    ++received;
  }
  t1.join();
  t2.join();

  KVMESH_CHECK(recv_ok);
  KVMESH_CHECK_EQ(send_errs.load(), 0);
  KVMESH_CHECK_EQ(received, kTotal);
  KVMESH_CHECK_EQ(server.stats().crc_errors, 0ULL);
  server.stop();
}

int main() {
  return kvmesh::test::run_all_tests();
}
