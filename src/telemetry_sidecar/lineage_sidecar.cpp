#include "kvmesh/lineage_sidecar.hpp"

#include <fcntl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#if defined(__APPLE__) || defined(__FreeBSD__)
#include <sys/event.h>
#define KVMESH_SC_USE_KQUEUE 1
#else
#include <poll.h>
#define KVMESH_SC_USE_KQUEUE 0
#endif

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <iomanip>

#include "kvmesh/wire_protocol.hpp"

namespace kvmesh {

namespace {

bool set_nonblocking_fd(int fd) noexcept {
  const int flags = ::fcntl(fd, F_GETFL, 0);
  return flags >= 0 && ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

std::string_view event_name(uint16_t type) noexcept {
  switch (static_cast<LineageEventType>(type)) {
    case LineageEventType::kRouteDecision:
      return "route_decision";
    case LineageEventType::kPrefillLayer:
      return "prefill_layer";
    case LineageEventType::kKvTransfer:
      return "kv_transfer";
    case LineageEventType::kDecodeStep:
      return "decode_step";
    case LineageEventType::kTierPromote:
      return "tier_promote";
    case LineageEventType::kTierDemote:
      return "tier_demote";
    case LineageEventType::kFallbackColocated:
      return "fallback_colocated";
    case LineageEventType::kWorkerFailover:
      return "worker_failover";
  }
  return "kvmesh_event";
}

// Wire encoding for AF_UNIX batches: [uint32_t batch_count LE][LineageEvent * batch_count].
// Explicit little-endian serialization keeps IPC portable and UB-free.
void encode_event_le(uint8_t* dst, const LineageEvent& e) noexcept {
  encode_le64(dst + 0, e.timestamp_ns);
  encode_le64(dst + 8, e.duration_ns);
  encode_le64(dst + 16, e.request_id);
  encode_le64(dst + 24, e.prefix_hash);
  encode_le64(dst + 32, e.bytes_moved);
  encode_le32(dst + 40, e.worker_id);
  encode_le32(dst + 44, e.matched_tokens);
  encode_le32(dst + 48, e.prompt_tokens);
  encode_le32(dst + 52, e.output_tokens);
  encode_le32(dst + 56, e.cost_microdollars);
  encode_le16(dst + 60, e.event_type);
  dst[62] = e.tier;
  dst[63] = e.flags;
}

LineageEvent decode_event_le(const uint8_t* src) noexcept {
  LineageEvent e{};
  e.timestamp_ns = decode_le64(src + 0);
  e.duration_ns = decode_le64(src + 8);
  e.request_id = decode_le64(src + 16);
  e.prefix_hash = decode_le64(src + 24);
  e.bytes_moved = decode_le64(src + 32);
  e.worker_id = decode_le32(src + 40);
  e.matched_tokens = decode_le32(src + 44);
  e.prompt_tokens = decode_le32(src + 48);
  e.output_tokens = decode_le32(src + 52);
  e.cost_microdollars = decode_le32(src + 56);
  e.event_type = decode_le16(src + 60);
  e.tier = src[62];
  e.flags = src[63];
  return e;
}

}  // namespace

std::string make_unique_unix_socket_path(std::string_view tag) {
  static std::atomic<uint64_t> seq{1};
  const uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
  const uint32_t pid = static_cast<uint32_t>(::getpid()) % 100000u;
  std::string clean;
  clean.reserve(8);
  for (char c : tag) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
        (c >= '0' && c <= '9') || c == '_') {
      clean.push_back(c);
      if (clean.size() == 8) {
        break;
      }
    }
  }
  if (clean.empty()) {
    clean = "sc";
  }
  // Keep well under macOS sockaddr_un.sun_path limit (104 bytes).
  return "/tmp/kvm_" + clean + "_" + std::to_string(pid) + "_" + std::to_string(id) + ".sock";
}

// ============================================================================
// LineageSidecarCollector
// ============================================================================
struct LineageSidecarCollector::ClientBuffer {
  int fd = -1;
  std::vector<uint8_t> rx;
  size_t off = 0;

  explicit ClientBuffer(int client_fd) : fd(client_fd) { rx.reserve(64 * 1024); }
  ~ClientBuffer() {
    if (fd >= 0) {
      ::close(fd);
    }
  }
};

LineageSidecarCollector::LineageSidecarCollector(SidecarCollectorConfig cfg)
    : cfg_(std::move(cfg)) {
  if (cfg_.socket_path.empty()) {
    cfg_.socket_path = make_unique_unix_socket_path("col");
  }
}

LineageSidecarCollector::~LineageSidecarCollector() {
  stop();
}

bool LineageSidecarCollector::start() {
  if (running_.load(std::memory_order_acquire)) {
    return true;
  }

  if (cfg_.socket_path.size() >= sizeof(sockaddr_un::sun_path)) {
    return false;
  }

  ::unlink(cfg_.socket_path.c_str());

  listen_fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (listen_fd_ < 0) {
    return false;
  }
  if (!set_nonblocking_fd(listen_fd_)) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    return false;
  }

  struct sockaddr_un addr {};
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, cfg_.socket_path.c_str(), sizeof(addr.sun_path) - 1);

  if (::bind(listen_fd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 ||
      ::listen(listen_fd_, 32) != 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    return false;
  }

  if (::pipe(wakeup_pipe_) != 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    ::unlink(cfg_.socket_path.c_str());
    return false;
  }
  (void)set_nonblocking_fd(wakeup_pipe_[0]);
  (void)set_nonblocking_fd(wakeup_pipe_[1]);

#if KVMESH_SC_USE_KQUEUE
  // Allocate kqueue synchronously in start() so creation failure reports cleanly.
  kq_fd_ = ::kqueue();
  if (kq_fd_ < 0) {
    ::close(wakeup_pipe_[0]);
    ::close(wakeup_pipe_[1]);
    wakeup_pipe_[0] = wakeup_pipe_[1] = -1;
    ::close(listen_fd_);
    listen_fd_ = -1;
    ::unlink(cfg_.socket_path.c_str());
    return false;
  }
#endif

  running_.store(true, std::memory_order_release);
  reactor_thread_ = std::thread([this]() { reactor_loop(); });
  return true;
}

void LineageSidecarCollector::stop() {
  running_.store(false, std::memory_order_release);
  if (wakeup_pipe_[1] >= 0) {
    const uint8_t b = 1;
    const ssize_t n = ::write(wakeup_pipe_[1], &b, 1);
    (void)n;
  }
  // Always join unconditionally so even if reactor_loop() exited early we
  // never trigger std::terminate() from ~std::thread().
  if (reactor_thread_.joinable()) {
    reactor_thread_.join();
  }
  clients_.clear();
  if (kq_fd_ >= 0) {
    ::close(kq_fd_);
    kq_fd_ = -1;
  }
  if (listen_fd_ >= 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
  if (wakeup_pipe_[0] >= 0) {
    ::close(wakeup_pipe_[0]);
    wakeup_pipe_[0] = -1;
  }
  if (wakeup_pipe_[1] >= 0) {
    ::close(wakeup_pipe_[1]);
    wakeup_pipe_[1] = -1;
  }
  if (!cfg_.socket_path.empty()) {
    ::unlink(cfg_.socket_path.c_str());
  }
}

void LineageSidecarCollector::ingest_batch(std::span<const LineageEvent> events) {
  if (events.empty()) {
    return;
  }
  std::lock_guard<std::mutex> lock(agg_mu_);
  for (const auto& ev : events) {
    DedupKey key{};
    key.event_type = ev.event_type;
    key.tier = ev.tier;
    key.flags = ev.flags;
    key.worker_id = ev.worker_id;
    key.prefix_hash = ev.prefix_hash;

    auto& b = buckets_[key];
    b.count += 1;
    b.sum_duration_ns += ev.duration_ns;
    b.min_duration_ns = std::min(b.min_duration_ns, ev.duration_ns);
    b.max_duration_ns = std::max(b.max_duration_ns, ev.duration_ns);
    b.sum_matched_tokens += ev.matched_tokens;
    b.sum_prompt_tokens += ev.prompt_tokens;
    b.sum_output_tokens += ev.output_tokens;
    b.sum_bytes_moved += ev.bytes_moved;
    b.sum_cost_microdollars += ev.cost_microdollars;
    b.first_ts_ns = std::min(b.first_ts_ns, ev.timestamp_ns);
    b.last_ts_ns = std::max(b.last_ts_ns, ev.timestamp_ns);

    if (cfg_.max_trace_spans > 0) {
      if (trace_spans_.size() < cfg_.max_trace_spans) {
        if ((raw_events_ % trace_stride_) == 0) {
          trace_spans_.push_back(ev);
        }
      } else if ((raw_events_ % (trace_stride_ * 2)) == 0) {
        // Uniform downsampling keeps trace file strictly bounded (<500 KB).
        std::vector<LineageEvent> compacted;
        compacted.reserve(cfg_.max_trace_spans);
        for (size_t i = 0; i < trace_spans_.size(); i += 2) {
          compacted.push_back(trace_spans_[i]);
        }
        trace_spans_ = std::move(compacted);
        trace_stride_ *= 2;
        trace_spans_.push_back(ev);
      }
    }
    ++raw_events_;
  }
}

void LineageSidecarCollector::accept_clients(int kq_fd) {
  while (true) {
    const int cfd = ::accept(listen_fd_, nullptr, nullptr);
    if (cfd < 0) {
      if (errno == EAGAIN || errno == EWOULDBLOCK) {
        break;
      }
      if (errno == EINTR) {
        continue;
      }
      break;
    }
    if (!set_nonblocking_fd(cfd)) {
      ::close(cfd);
      continue;
    }
#if KVMESH_SC_USE_KQUEUE
    struct kevent ev {};
    EV_SET(&ev, static_cast<uintptr_t>(cfd), EVFILT_READ, EV_ADD | EV_ENABLE, 0, 0, nullptr);
    if (::kevent(kq_fd, &ev, 1, nullptr, 0, nullptr) != 0) {
      ::close(cfd);
      continue;
    }
#else
    (void)kq_fd;
#endif
    clients_.push_back(std::make_unique<ClientBuffer>(cfd));
  }
}

void LineageSidecarCollector::close_client(int client_fd, int kq_fd) {
#if KVMESH_SC_USE_KQUEUE
  struct kevent ev {};
  EV_SET(&ev, static_cast<uintptr_t>(client_fd), EVFILT_READ, EV_DELETE, 0, 0, nullptr);
  (void)::kevent(kq_fd, &ev, 1, nullptr, 0, nullptr);
#else
  (void)kq_fd;
#endif
  auto it = std::find_if(clients_.begin(), clients_.end(),
                         [client_fd](const std::unique_ptr<ClientBuffer>& c) {
                           return c->fd == client_fd;
                         });
  if (it != clients_.end()) {
    clients_.erase(it);
  }
}

void LineageSidecarCollector::read_client(int client_fd, int kq_fd) {
  auto it = std::find_if(clients_.begin(), clients_.end(),
                         [client_fd](const std::unique_ptr<ClientBuffer>& c) {
                           return c->fd == client_fd;
                         });
  if (it == clients_.end()) {
    return;
  }
  ClientBuffer& c = **it;

  std::array<uint8_t, 65536> tmp{};
  bool peer_closed = false;
  while (true) {
    const ssize_t n = ::recv(client_fd, tmp.data(), tmp.size(), 0);
    if (n > 0) {
      c.rx.insert(c.rx.end(), tmp.data(), tmp.data() + n);
      continue;
    }
    if (n == 0) {
      peer_closed = true;
      break;
    }
    if (errno == EINTR) {
      continue;
    }
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      break;
    }
    peer_closed = true;
    break;
  }

  std::vector<LineageEvent> parsed;
  bool bad_stream = false;
  while (c.rx.size() - c.off >= 4u) {
    const uint32_t count = decode_le32(c.rx.data() + c.off);
    if (count == 0 || count > 16384u) {
      bad_stream = true;
      break;
    }
    const size_t total = 4u + static_cast<size_t>(count) * sizeof(LineageEvent);
    if (c.rx.size() - c.off < total) {
      break;
    }
    parsed.clear();
    parsed.reserve(count);
    const uint8_t* ptr = c.rx.data() + c.off + 4u;
    for (uint32_t i = 0; i < count; ++i) {
      parsed.push_back(decode_event_le(ptr + static_cast<size_t>(i) * sizeof(LineageEvent)));
    }
    ingest_batch(parsed);
    c.off += total;
  }

  if (c.off > 0) {
    if (c.off == c.rx.size()) {
      c.rx.clear();
      c.off = 0;
    } else if (c.off >= 65536u) {
      c.rx.erase(c.rx.begin(), c.rx.begin() + static_cast<ptrdiff_t>(c.off));
      c.off = 0;
    }
  }

  if (peer_closed || bad_stream) {
    close_client(client_fd, kq_fd);
  }
}

void LineageSidecarCollector::reactor_loop() {
#if KVMESH_SC_USE_KQUEUE
  const int kq = kq_fd_;
  if (kq < 0) {
    running_.store(false, std::memory_order_release);
    return;
  }
  std::array<struct kevent, 2> init{};
  EV_SET(&init[0], static_cast<uintptr_t>(listen_fd_), EVFILT_READ, EV_ADD | EV_ENABLE, 0, 0,
         nullptr);
  EV_SET(&init[1], static_cast<uintptr_t>(wakeup_pipe_[0]), EVFILT_READ, EV_ADD | EV_ENABLE, 0,
         0, nullptr);
  (void)::kevent(kq, init.data(), 2, nullptr, 0, nullptr);

  std::array<struct kevent, 64> events{};
  while (running_.load(std::memory_order_acquire)) {
    struct timespec ts {};
    ts.tv_sec = 0;
    ts.tv_nsec = 25 * 1000 * 1000;
    const int n = ::kevent(kq, nullptr, 0, events.data(), static_cast<int>(events.size()), &ts);
    if (n <= 0) {
      continue;
    }
    for (int i = 0; i < n; ++i) {
      const int fd = static_cast<int>(events[static_cast<size_t>(i)].ident);
      if (fd == wakeup_pipe_[0]) {
        std::array<uint8_t, 32> drain{};
        while (::read(wakeup_pipe_[0], drain.data(), drain.size()) > 0) {
        }
        continue;
      }
      if (fd == listen_fd_) {
        accept_clients(kq);
      } else {
        read_client(fd, kq);
      }
    }
  }
#else
  while (running_.load(std::memory_order_acquire)) {
    std::vector<struct pollfd> pfds;
    pfds.push_back({listen_fd_, POLLIN, 0});
    pfds.push_back({wakeup_pipe_[0], POLLIN, 0});
    for (const auto& c : clients_) {
      pfds.push_back({c->fd, POLLIN, 0});
    }
    if (::poll(pfds.data(), pfds.size(), 25) <= 0) {
      continue;
    }
    if ((pfds[1].revents & POLLIN) != 0) {
      std::array<uint8_t, 32> drain{};
      while (::read(wakeup_pipe_[0], drain.data(), drain.size()) > 0) {
      }
    }
    if ((pfds[0].revents & POLLIN) != 0) {
      accept_clients(-1);
    }
    std::vector<int> ready;
    for (size_t i = 2; i < pfds.size(); ++i) {
      if ((pfds[i].revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
        ready.push_back(pfds[i].fd);
      }
    }
    for (int cfd : ready) {
      read_client(cfd, -1);
    }
  }
#endif
}

SidecarStatsSnapshot LineageSidecarCollector::stats() const {
  std::lock_guard<std::mutex> lock(agg_mu_);
  SidecarStatsSnapshot s{};
  s.raw_events_ingested = raw_events_;
  s.raw_bytes_ingested = raw_events_ * sizeof(LineageEvent);
  s.unique_dedup_buckets = buckets_.size();
  // Compact serialized bucket size = 16B key + 64B aggregate counters = 80B.
  constexpr size_t kSerializedBucketBytes = 80u;
  s.compact_bucket_bytes = buckets_.size() * kSerializedBucketBytes;
  if (s.unique_dedup_buckets > 0) {
    s.event_dedup_ratio =
        static_cast<double>(s.raw_events_ingested) / static_cast<double>(s.unique_dedup_buckets);
    s.byte_compression_ratio =
        static_cast<double>(s.raw_bytes_ingested) / static_cast<double>(s.compact_bucket_bytes);
  }

  uint64_t total_matched = 0;
  uint64_t total_prompt = 0;
  uint64_t total_cost_micro = 0;
  uint64_t xfer_count = 0;
  uint64_t xfer_dur_ns = 0;

  for (const auto& [k, b] : buckets_) {
    total_cost_micro += b.sum_cost_microdollars;
    if ((k.flags & kLineageFlagSloMet) != 0u) {
      s.slo_met_events += b.count;
    }
    if ((k.flags & kLineageFlagSloViolated) != 0u) {
      s.slo_violated_events += b.count;
    }
    if (static_cast<LineageEventType>(k.event_type) == LineageEventType::kRouteDecision) {
      s.route_events += b.count;
      total_matched += b.sum_matched_tokens;
      total_prompt += b.sum_prompt_tokens;
    } else if (static_cast<LineageEventType>(k.event_type) == LineageEventType::kKvTransfer) {
      xfer_count += b.count;
      xfer_dur_ns += b.sum_duration_ns;
    }
  }

  if (total_prompt > 0) {
    s.prefix_hit_ratio =
        static_cast<double>(total_matched) / static_cast<double>(total_prompt);
  }
  s.total_cost_usd = static_cast<double>(total_cost_micro) * 1e-6;
  if (xfer_count > 0) {
    s.avg_transfer_us =
        (static_cast<double>(xfer_dur_ns) / static_cast<double>(xfer_count)) * 1e-3;
  }
  s.retained_trace_spans = trace_spans_.size();
  return s;
}

bool LineageSidecarCollector::export_perfetto_json(
    const std::filesystem::path& output_path) const {
  std::vector<LineageEvent> spans_copy;
  {
    std::lock_guard<std::mutex> lock(agg_mu_);
    spans_copy = trace_spans_;
  }

  if (output_path.has_parent_path()) {
    std::error_code ec;
    std::filesystem::create_directories(output_path.parent_path(), ec);
  }
  std::ofstream out(output_path);
  if (!out.is_open()) {
    return false;
  }

  uint64_t base_ns = UINT64_MAX;
  for (const auto& e : spans_copy) {
    base_ns = std::min(base_ns, e.timestamp_ns);
  }
  if (base_ns == UINT64_MAX) {
    base_ns = 0;
  }

  out << "{\n  \"displayTimeUnit\": \"ms\",\n  \"traceEvents\": [\n";
  for (size_t i = 0; i < spans_copy.size(); ++i) {
    const auto& e = spans_copy[i];
    const double ts_us = static_cast<double>(e.timestamp_ns - base_ns) * 1e-3;
    const double dur_us = std::max(0.1, static_cast<double>(e.duration_ns) * 1e-3);
    out << "    {\"name\":\"" << event_name(e.event_type) << "\","
        << "\"cat\":\"kvmesh\","
        << "\"ph\":\"X\","
        << "\"pid\":1,"
        << "\"tid\":" << e.worker_id << ","
        << "\"ts\":" << std::fixed << std::setprecision(2) << ts_us << ","
        << "\"dur\":" << dur_us << ","
        << "\"args\":{"
        << "\"req\":" << e.request_id << ","
        << "\"prefix\":" << e.prefix_hash << ","
        << "\"matched_tok\":" << e.matched_tokens << ","
        << "\"bytes\":" << e.bytes_moved << ","
        << "\"tier\":" << static_cast<uint32_t>(e.tier)
        << "}}";
    if (i + 1 < spans_copy.size()) {
      out << ",";
    }
    out << "\n";
  }
  out << "  ]\n}\n";
  return out.good();
}

// ============================================================================
// TelemetrySidecarClient
// ============================================================================
TelemetrySidecarClient::TelemetrySidecarClient(std::string socket_path)
    : socket_path_(std::move(socket_path)) {}

TelemetrySidecarClient::~TelemetrySidecarClient() {
  flush_and_stop();
}

bool TelemetrySidecarClient::start() {
  if (running_.load(std::memory_order_acquire)) {
    return true;
  }
  if (socket_path_.size() >= sizeof(sockaddr_un::sun_path)) {
    return false;
  }

  sock_fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (sock_fd_ < 0) {
    return false;
  }
#if defined(SO_NOSIGPIPE)
  int one = 1;
  (void)::setsockopt(sock_fd_, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
  // Bounded send timeout guarantees a wedged/stalled out-of-process sidecar
  // can never hang the shipper thread or flush_and_stop() indefinitely.
  struct timeval snd_tv {};
  snd_tv.tv_sec = 0;
  snd_tv.tv_usec = 100 * 1000;  // 100 ms
  (void)::setsockopt(sock_fd_, SOL_SOCKET, SO_SNDTIMEO, &snd_tv, sizeof(snd_tv));

  struct sockaddr_un addr {};
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, socket_path_.c_str(), sizeof(addr.sun_path) - 1);

  if (::connect(sock_fd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(sock_fd_);
    sock_fd_ = -1;
    return false;
  }

  stop_requested_.store(false, std::memory_order_release);
  running_.store(true, std::memory_order_release);
  shipper_thread_ = std::thread([this]() { shipper_loop(); });
  return true;
}

void TelemetrySidecarClient::flush_and_stop() {
  if (!running_.load(std::memory_order_acquire)) {
    return;
  }
  stop_requested_.store(true, std::memory_order_release);
  if (shipper_thread_.joinable()) {
    shipper_thread_.join();
  }
  running_.store(false, std::memory_order_release);
  if (sock_fd_ >= 0) {
    ::close(sock_fd_);
    sock_fd_ = -1;
  }
}

bool TelemetrySidecarClient::send_batch_fd(int fd, std::span<const LineageEvent> batch) {
  if (batch.empty() || fd < 0) {
    return true;
  }
  std::vector<uint8_t> wire(4u + batch.size() * sizeof(LineageEvent));
  encode_le32(wire.data(), static_cast<uint32_t>(batch.size()));
  for (size_t i = 0; i < batch.size(); ++i) {
    encode_event_le(wire.data() + 4u + i * sizeof(LineageEvent), batch[i]);
  }

  size_t off = 0;
#if defined(MSG_NOSIGNAL)
  const int flags = MSG_NOSIGNAL;
#else
  const int flags = 0;
#endif
  while (off < wire.size()) {
    const ssize_t n = ::send(fd, wire.data() + off, wire.size() - off, flags);
    if (n > 0) {
      off += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    return false;
  }
  return true;
}

void TelemetrySidecarClient::shipper_loop() {
  std::vector<LineageEvent> batch(512);
  bool socket_broken = false;
  while (true) {
    const size_t n = ring_.pop_batch(batch.data(), batch.size());
    if (n > 0) {
      if (!socket_broken) {
        if (send_batch_fd(sock_fd_, std::span<const LineageEvent>(batch.data(), n))) {
          shipped_.fetch_add(n, std::memory_order_relaxed);
        } else {
          // Stop attempting blocking writes if sidecar timed out or disconnected.
          socket_broken = true;
        }
      }
      continue;
    }
    if (stop_requested_.load(std::memory_order_acquire)) {
      if (!socket_broken) {
        // Final drain pass after stop signal.
        while (true) {
          const size_t rem = ring_.pop_batch(batch.data(), batch.size());
          if (rem == 0) {
            break;
          }
          if (send_batch_fd(sock_fd_, std::span<const LineageEvent>(batch.data(), rem))) {
            shipped_.fetch_add(rem, std::memory_order_relaxed);
          } else {
            break;
          }
        }
      }
      break;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

}  // namespace kvmesh
