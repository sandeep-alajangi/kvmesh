#include "kvmesh/kv_transport.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#if defined(__APPLE__) || defined(__FreeBSD__)
#include <sys/event.h>
#define KVMESH_USE_KQUEUE 1
#else
#define KVMESH_USE_KQUEUE 0
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>

namespace kvmesh {

namespace {

bool set_nonblocking(int fd) noexcept {
  const int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags < 0) {
    return false;
  }
  return ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

void configure_tcp_socket(int fd, int buf_bytes) noexcept {
  int one = 1;
  (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#if defined(SO_NOSIGPIPE)
  (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
  if (buf_bytes > 0) {
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_bytes, sizeof(buf_bytes));
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_bytes, sizeof(buf_bytes));
  }
}

int send_flags() noexcept {
#if defined(MSG_NOSIGNAL)
  return MSG_NOSIGNAL;
#else
  return 0;
#endif
}

TransportStatus wait_single_fd(int fd, bool want_write, std::chrono::milliseconds timeout) {
  if (timeout.count() < 0) {
    return TransportStatus::kTimeout;
  }
  // Use lightweight POSIX poll() for single-fd deadline waits to avoid
  // creating and closing a fresh kqueue kernel object on every EAGAIN.
  struct pollfd pfd {};
  pfd.fd = fd;
  pfd.events = want_write ? POLLOUT : POLLIN;
  const int n = ::poll(&pfd, 1, static_cast<int>(timeout.count()));
  if (n < 0) {
    if (errno == EINTR) {
      return TransportStatus::kWouldBlock;
    }
    return TransportStatus::kSystemError;
  }
  if (n == 0) {
    return TransportStatus::kTimeout;
  }
  if ((pfd.revents & POLLNVAL) != 0) {
    return TransportStatus::kClosed;
  }
  return TransportStatus::kOk;
}

}  // namespace

// ============================================================================
// TcpSocketTransport
// ============================================================================
TcpSocketTransport::TcpSocketTransport(int fd, bool verify_crc)
    : fd_(fd), verify_crc_(verify_crc) {}

TcpSocketTransport::~TcpSocketTransport() {
  close();
}

void TcpSocketTransport::close() noexcept {
  const int fd = fd_.exchange(-1, std::memory_order_acq_rel);
  if (fd >= 0) {
    ::shutdown(fd, SHUT_RDWR);
    ::close(fd);
  }
}

std::unique_ptr<TcpSocketTransport> TcpSocketTransport::connect(
    const std::string& host,
    uint16_t port,
    std::chrono::milliseconds timeout,
    bool verify_crc,
    TransportStatus* out_status) {
  auto set_status = [&](TransportStatus s) {
    if (out_status != nullptr) {
      *out_status = s;
    }
  };

  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    set_status(TransportStatus::kSystemError);
    return nullptr;
  }
  if (!set_nonblocking(fd)) {
    ::close(fd);
    set_status(TransportStatus::kSystemError);
    return nullptr;
  }
  configure_tcp_socket(fd, 4 * 1024 * 1024);

  struct sockaddr_in addr {};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
    ::close(fd);
    set_status(TransportStatus::kInvalidArgument);
    return nullptr;
  }

  const int rc = ::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr));
  if (rc != 0) {
    if (errno != EINPROGRESS) {
      ::close(fd);
      set_status(TransportStatus::kSystemError);
      return nullptr;
    }
    const TransportStatus wst = wait_single_fd(fd, /*want_write=*/true, timeout);
    if (wst != TransportStatus::kOk) {
      ::close(fd);
      set_status(wst);
      return nullptr;
    }
    int sock_err = 0;
    socklen_t err_len = sizeof(sock_err);
    if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &sock_err, &err_len) != 0 || sock_err != 0) {
      ::close(fd);
      set_status(TransportStatus::kSystemError);
      return nullptr;
    }
  }

  set_status(TransportStatus::kOk);
  return std::unique_ptr<TcpSocketTransport>(new TcpSocketTransport(fd, verify_crc));
}

std::unique_ptr<TcpSocketTransport> TcpSocketTransport::adopt_fd(int fd, bool verify_crc) {
  if (fd < 0) {
    return nullptr;
  }
  (void)set_nonblocking(fd);
  configure_tcp_socket(fd, 4 * 1024 * 1024);
  return std::unique_ptr<TcpSocketTransport>(new TcpSocketTransport(fd, verify_crc));
}

MemoryRegionHandle TcpSocketTransport::register_memory_region(void* ptr, size_t size_bytes) {
  MemoryRegionHandle h{};
  h.region_id = next_region_id_.fetch_add(1, std::memory_order_relaxed);
  h.base_ptr = ptr;
  h.size_bytes = size_bytes;
  h.is_registered = (ptr != nullptr && size_bytes > 0);
  return h;
}

TransportStatus TcpSocketTransport::wait_fd(int fd,
                                            bool want_write,
                                            std::chrono::milliseconds remaining) {
  return wait_single_fd(fd, want_write, remaining);
}

TransportStatus TcpSocketTransport::write_exact(int fd,
                                                std::span<const uint8_t> src,
                                                std::chrono::steady_clock::time_point deadline) {
  size_t offset = 0;
  while (offset < src.size()) {
    const ssize_t n = ::send(fd, src.data() + offset, src.size() - offset, send_flags());
    if (n > 0) {
      offset += static_cast<size_t>(n);
      continue;
    }
    if (n == 0) {
      return TransportStatus::kClosed;
    }
    if (errno == EINTR) {
      continue;
    }
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) {
        return TransportStatus::kTimeout;
      }
      backpressure_waits_.fetch_add(1, std::memory_order_relaxed);
      const auto rem =
          std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
      const TransportStatus wst =
          wait_fd(fd, /*want_write=*/true, std::max(rem, std::chrono::milliseconds(1)));
      if (wst != TransportStatus::kOk && wst != TransportStatus::kWouldBlock) {
        return wst;
      }
      continue;
    }
    return TransportStatus::kClosed;
  }
  return TransportStatus::kOk;
}

TransportStatus TcpSocketTransport::read_exact(int fd,
                                               std::span<uint8_t> dst,
                                               std::chrono::steady_clock::time_point deadline) {
  size_t offset = 0;
  while (offset < dst.size()) {
    const ssize_t n = ::recv(fd, dst.data() + offset, dst.size() - offset, 0);
    if (n > 0) {
      offset += static_cast<size_t>(n);
      continue;
    }
    if (n == 0) {
      return TransportStatus::kClosed;
    }
    if (errno == EINTR) {
      continue;
    }
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) {
        return TransportStatus::kTimeout;
      }
      const auto rem =
          std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
      const TransportStatus wst =
          wait_fd(fd, /*want_write=*/false, std::max(rem, std::chrono::milliseconds(1)));
      if (wst != TransportStatus::kOk && wst != TransportStatus::kWouldBlock) {
        return wst;
      }
      continue;
    }
    return TransportStatus::kClosed;
  }
  return TransportStatus::kOk;
}

TransportStatus TcpSocketTransport::send_chunk(const KvLayerChunkHeader& meta,
                                               std::span<const uint8_t> kv_payload,
                                               std::chrono::milliseconds timeout) {
  std::lock_guard<std::mutex> send_lock(send_mu_);
  const int fd = fd_.load(std::memory_order_acquire);
  if (fd < 0) {
    return TransportStatus::kClosed;
  }

  const size_t payload_len = kKvLayerChunkHeaderSize + kv_payload.size();
  if (payload_len > kMaxFramePayloadBytes) {
    return TransportStatus::kBufferTooSmall;
  }

  KvLayerChunkHeader adjusted = meta;
  adjusted.kv_bytes = kv_payload.size();

  // Stack-allocated 80-byte combined header avoids copying the KV payload
  // buffer before sending over the socket.
  std::array<uint8_t, kFrameHeaderSize + kKvLayerChunkHeaderSize> header_buf{};
  const WireStatus mst = encode_kv_layer_chunk_header(
      std::span<uint8_t>(header_buf.data() + kFrameHeaderSize, kKvLayerChunkHeaderSize),
      adjusted);
  if (mst != WireStatus::kOk) {
    return TransportStatus::kInvalidArgument;
  }

  FrameHeader hdr{};
  hdr.msg_type = MessageType::kKvLayerChunk;
  hdr.flags = verify_crc_ ? kFrameFlagVerifyCrc : kFrameFlagNone;
  hdr.payload_len = static_cast<uint32_t>(payload_len);
  hdr.seq_id = send_seq_.fetch_add(1, std::memory_order_relaxed);
  if (verify_crc_) {
    uint32_t crc = crc32_compute(
        std::span<const uint8_t>(header_buf.data() + kFrameHeaderSize, kKvLayerChunkHeaderSize));
    crc = crc32_update(crc, kv_payload);
    hdr.payload_crc32 = crc;
  }
  const WireStatus hst = encode_frame_header(
      std::span<uint8_t>(header_buf.data(), kFrameHeaderSize), hdr);
  if (hst != WireStatus::kOk) {
    return TransportStatus::kInvalidArgument;
  }

  const auto deadline = std::chrono::steady_clock::now() + timeout;
  TransportStatus st = write_exact(fd, header_buf, deadline);
  if (st != TransportStatus::kOk) {
    // Close stream on mid-frame timeout/error to prevent TCP framing desync.
    close();
    return st;
  }
  if (!kv_payload.empty()) {
    st = write_exact(fd, kv_payload, deadline);
    if (st != TransportStatus::kOk) {
      close();
      return st;
    }
  }

  chunks_sent_.fetch_add(1, std::memory_order_relaxed);
  bytes_sent_.fetch_add(header_buf.size() + kv_payload.size(), std::memory_order_relaxed);
  return TransportStatus::kOk;
}

TransportStatus TcpSocketTransport::send_raw_bytes(std::span<const uint8_t> data,
                                                   std::chrono::milliseconds timeout) {
  std::lock_guard<std::mutex> send_lock(send_mu_);
  const int fd = fd_.load(std::memory_order_acquire);
  if (fd < 0) {
    return TransportStatus::kClosed;
  }
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  return write_exact(fd, data, deadline);
}

TransportStatus TcpSocketTransport::recv_chunk(KvChunkPacket& out_packet,
                                               std::chrono::milliseconds timeout) {
  std::lock_guard<std::mutex> recv_lock(recv_mu_);
  const int fd = fd_.load(std::memory_order_acquire);
  if (fd < 0) {
    return TransportStatus::kClosed;
  }
  const auto deadline = std::chrono::steady_clock::now() + timeout;

  std::array<uint8_t, kFrameHeaderSize> raw_hdr{};
  TransportStatus st = read_exact(fd, raw_hdr, deadline);
  if (st != TransportStatus::kOk) {
    if (st == TransportStatus::kClosed || st == TransportStatus::kSystemError) {
      close();
    }
    return st;
  }

  FrameHeader hdr{};
  const WireStatus hst = decode_frame_header(raw_hdr, hdr);
  if (hst != WireStatus::kOk || hdr.msg_type != MessageType::kKvLayerChunk ||
      hdr.payload_len < kKvLayerChunkHeaderSize) {
    crc_errors_.fetch_add(1, std::memory_order_relaxed);
    close();
    return TransportStatus::kCorruptFrame;
  }

  std::vector<uint8_t> payload(hdr.payload_len);
  st = read_exact(fd, payload, deadline);
  if (st != TransportStatus::kOk) {
    // Header already consumed -> close socket so stream cannot desynchronize.
    close();
    return st;
  }

  if (verify_crc_ && ((hdr.flags & kFrameFlagVerifyCrc) != 0u)) {
    if (crc32_compute(payload) != hdr.payload_crc32) {
      crc_errors_.fetch_add(1, std::memory_order_relaxed);
      close();
      return TransportStatus::kCorruptFrame;
    }
  }

  KvLayerChunkHeader meta{};
  const WireStatus mst = decode_kv_layer_chunk_header(payload, meta);
  if (mst != WireStatus::kOk ||
      payload.size() != kKvLayerChunkHeaderSize + static_cast<size_t>(meta.kv_bytes)) {
    crc_errors_.fetch_add(1, std::memory_order_relaxed);
    close();
    return TransportStatus::kCorruptFrame;
  }

  out_packet.meta = meta;
  out_packet.seq_id = hdr.seq_id;
  out_packet.frame_flags = hdr.flags;
  out_packet.kv_data.assign(payload.begin() + static_cast<ptrdiff_t>(kKvLayerChunkHeaderSize),
                            payload.end());

  chunks_recv_.fetch_add(1, std::memory_order_relaxed);
  bytes_recv_.fetch_add(kFrameHeaderSize + payload.size(), std::memory_order_relaxed);
  return TransportStatus::kOk;
}

TransportStatsSnapshot TcpSocketTransport::stats() const noexcept {
  TransportStatsSnapshot snap{};
  snap.chunks_sent = chunks_sent_.load(std::memory_order_relaxed);
  snap.chunks_recv = chunks_recv_.load(std::memory_order_relaxed);
  snap.bytes_sent = bytes_sent_.load(std::memory_order_relaxed);
  snap.bytes_recv = bytes_recv_.load(std::memory_order_relaxed);
  snap.crc_errors = crc_errors_.load(std::memory_order_relaxed);
  snap.backpressure_waits = backpressure_waits_.load(std::memory_order_relaxed);
  return snap;
}

// ============================================================================
// TcpKqueueServer (Async Multi-Connection kqueue Multiplexer)
// ============================================================================
struct TcpKqueueServer::ClientConn {
  int fd = -1;
  std::vector<uint8_t> rx_buf;
  size_t rx_offset = 0;

  explicit ClientConn(int client_fd) : fd(client_fd) { rx_buf.reserve(64 * 1024); }

  ~ClientConn() {
    if (fd >= 0) {
      ::close(fd);
    }
  }
};

TcpKqueueServer::TcpKqueueServer(TcpTransportConfig cfg) : cfg_(std::move(cfg)) {}

TcpKqueueServer::~TcpKqueueServer() {
  stop();
}

TransportStatus TcpKqueueServer::start() {
  if (running_.load(std::memory_order_acquire)) {
    return TransportStatus::kOk;
  }

  listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd_ < 0) {
    return TransportStatus::kSystemError;
  }

  int one = 1;
  (void)::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  if (!set_nonblocking(listen_fd_)) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    return TransportStatus::kSystemError;
  }

  struct sockaddr_in addr {};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(cfg_.port);
  if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    return TransportStatus::kInvalidArgument;
  }

  if (::bind(listen_fd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 ||
      ::listen(listen_fd_, 128) != 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    return TransportStatus::kSystemError;
  }

  socklen_t addr_len = sizeof(addr);
  if (::getsockname(listen_fd_, reinterpret_cast<struct sockaddr*>(&addr), &addr_len) != 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    return TransportStatus::kSystemError;
  }
  bound_port_ = ntohs(addr.sin_port);

  if (::pipe(wakeup_pipe_) != 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    return TransportStatus::kSystemError;
  }
  (void)set_nonblocking(wakeup_pipe_[0]);
  (void)set_nonblocking(wakeup_pipe_[1]);

#if KVMESH_USE_KQUEUE
  // Allocate kqueue synchronously in start() so creation failure surfaces
  // immediately rather than asynchronously inside reactor_thread_.
  kq_fd_ = ::kqueue();
  if (kq_fd_ < 0) {
    ::close(wakeup_pipe_[0]);
    ::close(wakeup_pipe_[1]);
    wakeup_pipe_[0] = wakeup_pipe_[1] = -1;
    ::close(listen_fd_);
    listen_fd_ = -1;
    return TransportStatus::kSystemError;
  }
#endif

  reads_paused_.store(false, std::memory_order_release);
  running_.store(true, std::memory_order_release);
  reactor_thread_ = std::thread([this]() { reactor_loop(); });
  return TransportStatus::kOk;
}

void TcpKqueueServer::notify_reactor() noexcept {
  if (wakeup_pipe_[1] >= 0) {
    const uint8_t b = 1;
    const ssize_t n = ::write(wakeup_pipe_[1], &b, 1);
    (void)n;
  }
}

void TcpKqueueServer::stop() {
  running_.store(false, std::memory_order_release);
  notify_reactor();
  // Always join unconditionally so even if reactor_loop() exited early we
  // never invoke std::terminate() from ~std::thread().
  if (reactor_thread_.joinable()) {
    reactor_thread_.join();
  }
  conns_.clear();
  active_connections_.store(0, std::memory_order_release);
  reads_paused_.store(false, std::memory_order_release);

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
  queue_cv_.notify_all();
}

TransportStatus TcpKqueueServer::recv_chunk(KvChunkPacket& out_packet,
                                            std::chrono::milliseconds timeout) {
  bool should_resume_reads = false;
  {
    std::unique_lock<std::mutex> lock(queue_mu_);
    (void)queue_cv_.wait_for(lock, timeout, [&]() {
      return !recv_queue_.empty() || !running_.load(std::memory_order_acquire);
    });
    if (!recv_queue_.empty()) {
      out_packet = std::move(recv_queue_.front());
      recv_queue_.pop_front();
      const size_t low_wm = std::max<size_t>(1, cfg_.max_recv_queue / 2);
      if (reads_paused_.load(std::memory_order_acquire) && recv_queue_.size() <= low_wm) {
        should_resume_reads = true;
      }
    } else if (!running_.load(std::memory_order_acquire)) {
      return TransportStatus::kClosed;
    } else {
      return TransportStatus::kTimeout;
    }
  }
  if (should_resume_reads) {
    notify_reactor();
  }
  return TransportStatus::kOk;
}

TransportStatsSnapshot TcpKqueueServer::stats() const noexcept {
  TransportStatsSnapshot snap{};
  snap.chunks_recv = chunks_recv_.load(std::memory_order_relaxed);
  snap.bytes_recv = bytes_recv_.load(std::memory_order_relaxed);
  snap.crc_errors = crc_errors_.load(std::memory_order_relaxed);
  snap.backpressure_waits = backpressure_waits_.load(std::memory_order_relaxed);
  return snap;
}

void TcpKqueueServer::handle_accept(int event_fd) {
  while (true) {
    struct sockaddr_in client_addr {};
    socklen_t len = sizeof(client_addr);
    const int cfd =
        ::accept(listen_fd_, reinterpret_cast<struct sockaddr*>(&client_addr), &len);
    if (cfd < 0) {
      if (errno == EAGAIN || errno == EWOULDBLOCK) {
        break;
      }
      if (errno == EINTR) {
        continue;
      }
      break;
    }

    if (!set_nonblocking(cfd)) {
      ::close(cfd);
      continue;
    }
    configure_tcp_socket(cfd, cfg_.socket_buf_bytes);

#if KVMESH_USE_KQUEUE
    struct kevent ev {};
    const uint16_t flags =
        reads_paused_.load(std::memory_order_acquire)
            ? static_cast<uint16_t>(EV_ADD | EV_DISABLE)
            : static_cast<uint16_t>(EV_ADD | EV_ENABLE);
    EV_SET(&ev, static_cast<uintptr_t>(cfd), EVFILT_READ, flags, 0, 0, nullptr);
    if (::kevent(event_fd, &ev, 1, nullptr, 0, nullptr) != 0) {
      ::close(cfd);
      continue;
    }
#else
    (void)event_fd;
#endif
    conns_.push_back(std::make_unique<ClientConn>(cfd));
    active_connections_.store(conns_.size(), std::memory_order_release);
  }
}

void TcpKqueueServer::set_clients_read_enabled(int event_fd, bool enabled) {
  reads_paused_.store(!enabled, std::memory_order_release);
#if KVMESH_USE_KQUEUE
  if (event_fd < 0 || conns_.empty()) {
    return;
  }
  std::vector<struct kevent> changes;
  changes.reserve(conns_.size());
  const uint16_t flag = enabled ? EV_ENABLE : EV_DISABLE;
  for (const auto& c : conns_) {
    struct kevent ev {};
    EV_SET(&ev, static_cast<uintptr_t>(c->fd), EVFILT_READ, flag, 0, 0, nullptr);
    changes.push_back(ev);
  }
  (void)::kevent(event_fd, changes.data(), static_cast<int>(changes.size()), nullptr, 0, nullptr);
#else
  (void)event_fd;
#endif
}

void TcpKqueueServer::close_client(int client_fd, int event_fd) {
#if KVMESH_USE_KQUEUE
  struct kevent ev {};
  EV_SET(&ev, static_cast<uintptr_t>(client_fd), EVFILT_READ, EV_DELETE, 0, 0, nullptr);
  (void)::kevent(event_fd, &ev, 1, nullptr, 0, nullptr);
#else
  (void)event_fd;
#endif
  auto it = std::find_if(conns_.begin(), conns_.end(),
                         [client_fd](const std::unique_ptr<ClientConn>& c) {
                           return c->fd == client_fd;
                         });
  if (it != conns_.end()) {
    conns_.erase(it);
    active_connections_.store(conns_.size(), std::memory_order_release);
  }
}

bool TcpKqueueServer::parse_client_frames(ClientConn& conn,
                                          int event_fd,
                                          bool& out_protocol_error) {
  out_protocol_error = false;
  bool paused_now = false;

  while (conn.rx_buf.size() - conn.rx_offset >= kFrameHeaderSize) {
    const std::span<const uint8_t> avail(conn.rx_buf.data() + conn.rx_offset,
                                         conn.rx_buf.size() - conn.rx_offset);
    FrameHeader hdr{};
    const WireStatus hst = decode_frame_header(avail, hdr);
    if (hst != WireStatus::kOk) {
      crc_errors_.fetch_add(1, std::memory_order_relaxed);
      out_protocol_error = true;
      break;
    }

    const size_t frame_total = kFrameHeaderSize + static_cast<size_t>(hdr.payload_len);
    if (avail.size() < frame_total) {
      break;  // Wait for remaining payload bytes.
    }

    std::span<const uint8_t> payload{};
    const WireStatus fst = decode_frame_view(avail.subspan(0, frame_total), hdr, payload,
                                             cfg_.verify_crc);
    if (fst != WireStatus::kOk || hdr.msg_type != MessageType::kKvLayerChunk) {
      crc_errors_.fetch_add(1, std::memory_order_relaxed);
      out_protocol_error = true;
      break;
    }

    KvLayerChunkHeader meta{};
    const WireStatus mst = decode_kv_layer_chunk_header(payload, meta);
    if (mst != WireStatus::kOk ||
        payload.size() != kKvLayerChunkHeaderSize + static_cast<size_t>(meta.kv_bytes)) {
      crc_errors_.fetch_add(1, std::memory_order_relaxed);
      out_protocol_error = true;
      break;
    }

    KvChunkPacket pkt{};
    pkt.meta = meta;
    pkt.seq_id = hdr.seq_id;
    pkt.frame_flags = hdr.flags;
    pkt.kv_data.assign(payload.begin() + static_cast<ptrdiff_t>(kKvLayerChunkHeaderSize),
                       payload.end());

    conn.rx_offset += frame_total;
    chunks_recv_.fetch_add(1, std::memory_order_relaxed);
    bytes_recv_.fetch_add(frame_total, std::memory_order_relaxed);

    bool hit_high_wm = false;
    {
      std::lock_guard<std::mutex> lock(queue_mu_);
      recv_queue_.push_back(std::move(pkt));
      if (recv_queue_.size() >= cfg_.max_recv_queue) {
        hit_high_wm = true;
        backpressure_waits_.fetch_add(1, std::memory_order_relaxed);
      }
    }
    queue_cv_.notify_one();
    if (hit_high_wm) {
      if (!reads_paused_.load(std::memory_order_acquire)) {
        set_clients_read_enabled(event_fd, false);
      }
      paused_now = true;
      break;
    }
  }

  if (conn.rx_offset > 0) {
    if (conn.rx_offset == conn.rx_buf.size()) {
      conn.rx_buf.clear();
      conn.rx_offset = 0;
    } else if (conn.rx_offset >= 64 * 1024) {
      conn.rx_buf.erase(conn.rx_buf.begin(),
                        conn.rx_buf.begin() + static_cast<ptrdiff_t>(conn.rx_offset));
      conn.rx_offset = 0;
    }
  }
  return paused_now;
}

void TcpKqueueServer::handle_client_read(int client_fd, int event_fd) {
  auto it = std::find_if(conns_.begin(), conns_.end(),
                         [client_fd](const std::unique_ptr<ClientConn>& c) {
                           return c->fd == client_fd;
                         });
  if (it == conns_.end()) {
    return;
  }
  ClientConn& conn = **it;

  std::array<uint8_t, 64 * 1024> tmp{};
  bool peer_closed = false;

  while (true) {
    const ssize_t n = ::recv(client_fd, tmp.data(), tmp.size(), 0);
    if (n > 0) {
      conn.rx_buf.insert(conn.rx_buf.end(), tmp.data(), tmp.data() + n);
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

  bool protocol_error = false;
  const bool paused_now = parse_client_frames(conn, event_fd, protocol_error);

  // Only close on EOF once all already-received frames in rx_buf have been parsed!
  if (protocol_error || (peer_closed && !paused_now)) {
    close_client(client_fd, event_fd);
  }
}

void TcpKqueueServer::reactor_loop() {
  auto maybe_resume_reads = [&](int ev_fd) {
    if (!reads_paused_.load(std::memory_order_acquire)) {
      return;
    }
    size_t qsz = 0;
    {
      std::lock_guard<std::mutex> lock(queue_mu_);
      qsz = recv_queue_.size();
    }
    const size_t low_wm = std::max<size_t>(1, cfg_.max_recv_queue / 2);
    if (qsz > low_wm) {
      return;
    }

    // Re-enable kernel reads and immediately drain any complete frames already
    // buffered in user-space `conn->rx_buf` from prior recv() bursts!
    set_clients_read_enabled(ev_fd, true);
    std::vector<int> bad_fds;
    for (auto& c : conns_) {
      if (c->rx_buf.size() - c->rx_offset < kFrameHeaderSize) {
        continue;
      }
      bool proto_err = false;
      const bool hit_pause = parse_client_frames(*c, ev_fd, proto_err);
      if (proto_err) {
        bad_fds.push_back(c->fd);
      }
      if (hit_pause) {
        break;
      }
    }
    for (int fd : bad_fds) {
      close_client(fd, ev_fd);
    }
  };

#if KVMESH_USE_KQUEUE
  const int kq = kq_fd_;
  if (kq < 0) {
    running_.store(false, std::memory_order_release);
    return;
  }

  std::array<struct kevent, 2> init_ev{};
  EV_SET(&init_ev[0], static_cast<uintptr_t>(listen_fd_), EVFILT_READ, EV_ADD | EV_ENABLE, 0,
         0, nullptr);
  EV_SET(&init_ev[1], static_cast<uintptr_t>(wakeup_pipe_[0]), EVFILT_READ,
         EV_ADD | EV_ENABLE, 0, 0, nullptr);
  (void)::kevent(kq, init_ev.data(), 2, nullptr, 0, nullptr);

  std::array<struct kevent, 64> events{};
  while (running_.load(std::memory_order_acquire)) {
    maybe_resume_reads(kq);
    struct timespec ts {};
    ts.tv_sec = 0;
    ts.tv_nsec = 50 * 1000 * 1000;  // 50 ms poll cap for clean shutdown responsiveness
    const int n = ::kevent(kq, nullptr, 0, events.data(), static_cast<int>(events.size()), &ts);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      break;
    }
    for (int i = 0; i < n; ++i) {
      const int fd = static_cast<int>(events[static_cast<size_t>(i)].ident);
      if (fd == wakeup_pipe_[0]) {
        std::array<uint8_t, 64> drain{};
        while (::read(wakeup_pipe_[0], drain.data(), drain.size()) > 0) {
        }
        maybe_resume_reads(kq);
        continue;
      }
      if (fd == listen_fd_) {
        handle_accept(kq);
      } else {
        handle_client_read(fd, kq);
      }
    }
  }
#else
  while (running_.load(std::memory_order_acquire)) {
    maybe_resume_reads(-1);
    std::vector<struct pollfd> pfds;
    pfds.reserve(2 + conns_.size());
    pfds.push_back({listen_fd_, POLLIN, 0});
    pfds.push_back({wakeup_pipe_[0], POLLIN, 0});
    if (!reads_paused_.load(std::memory_order_acquire)) {
      for (const auto& c : conns_) {
        pfds.push_back({c->fd, POLLIN, 0});
      }
    }
    const int n = ::poll(pfds.data(), pfds.size(), 50);
    if (n <= 0) {
      continue;
    }
    if ((pfds[1].revents & POLLIN) != 0) {
      std::array<uint8_t, 64> drain{};
      while (::read(wakeup_pipe_[0], drain.data(), drain.size()) > 0) {
      }
      maybe_resume_reads(-1);
    }
    if ((pfds[0].revents & POLLIN) != 0) {
      handle_accept(-1);
    }
    std::vector<int> ready_fds;
    for (size_t i = 2; i < pfds.size(); ++i) {
      if ((pfds[i].revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
        ready_fds.push_back(pfds[i].fd);
      }
    }
    for (int cfd : ready_fds) {
      handle_client_read(cfd, -1);
    }
  }
#endif
}

}  // namespace kvmesh
