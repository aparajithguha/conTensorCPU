// Non-destructive storage test: creates one new file in the chosen folder,
// reads it back bypassing the OS cache, and deletes it. Never opens or
// overwrites an existing file.
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <thread>
#include <vector>

#include "benchmarks/bench.hpp"

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace ate {

namespace fs = std::filesystem;

namespace {

#ifdef _WIN32
class File {
 public:
  File(const fs::path& p, bool create) {
    h_ = CreateFileW(p.wstring().c_str(), create ? GENERIC_WRITE : GENERIC_READ,
                     FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, create ? CREATE_NEW : OPEN_EXISTING,
                     FILE_FLAG_NO_BUFFERING, nullptr);
    if (h_ == INVALID_HANDLE_VALUE)
      throw std::runtime_error("cannot open test file (Windows error " + std::to_string(GetLastError()) + ")");
  }
  ~File() { CloseHandle(h_); }
  void write_at(const void* p, size_t n, uint64_t off) {
    OVERLAPPED o = at(off);
    DWORD done = 0;
    if (!WriteFile(h_, p, static_cast<DWORD>(n), &done, &o) || done != n)
      throw std::runtime_error("write failed (Windows error " + std::to_string(GetLastError()) + ")");
  }
  void read_at(void* p, size_t n, uint64_t off) {
    OVERLAPPED o = at(off);
    DWORD done = 0;
    if (!ReadFile(h_, p, static_cast<DWORD>(n), &done, &o) || done != n)
      throw std::runtime_error("read failed (Windows error " + std::to_string(GetLastError()) + ")");
  }
  void flush() { FlushFileBuffers(h_); }
  static const char* bypass() { return "FILE_FLAG_NO_BUFFERING"; }

 private:
  static OVERLAPPED at(uint64_t off) {
    OVERLAPPED o{};
    o.Offset = static_cast<DWORD>(off);
    o.OffsetHigh = static_cast<DWORD>(off >> 32);
    return o;
  }
  HANDLE h_;
};
#else
class File {
 public:
  File(const fs::path& p, bool create) {
    int flags = create ? (O_WRONLY | O_CREAT | O_EXCL) : O_RDONLY;
#if defined(__linux__) && defined(O_DIRECT)
    flags |= O_DIRECT;
#endif
    fd_ = ::open(p.c_str(), flags, 0600);
    if (fd_ < 0) throw std::runtime_error(std::string("cannot open test file: ") + std::strerror(errno));
#ifdef __APPLE__
    fcntl(fd_, F_NOCACHE, 1);
#endif
  }
  ~File() { ::close(fd_); }
  void write_at(const void* p, size_t n, uint64_t off) {
    if (::pwrite(fd_, p, n, static_cast<off_t>(off)) != static_cast<ssize_t>(n))
      throw std::runtime_error(std::string("write failed: ") + std::strerror(errno));
  }
  void read_at(void* p, size_t n, uint64_t off) {
    if (::pread(fd_, p, n, static_cast<off_t>(off)) != static_cast<ssize_t>(n))
      throw std::runtime_error(std::string("read failed: ") + std::strerror(errno));
  }
  void flush() {
#ifdef __APPLE__
    fcntl(fd_, F_FULLFSYNC);
#else
    fsync(fd_);
#endif
  }
  static const char* bypass() {
#ifdef __APPLE__
    return "F_NOCACHE (best effort)";
#else
    return "O_DIRECT";
#endif
  }

 private:
  int fd_;
};
#endif

struct RemoveOnExit {
  fs::path path;
  bool armed = false;
  ~RemoveOnExit() {
    if (!armed) return;
    std::error_code ec;
    fs::remove(path, ec);
    if (ec) progress("warning: could not delete the test file ate-storage-test-*.bin");
  }
};

double percentile(std::vector<double>& v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[static_cast<size_t>(p * static_cast<double>(v.size() - 1))];
}

void test_directory(const std::string& dir, const Options& opt, Json& rows) {
  if (!fs::is_directory(fs_path(dir))) throw UsageError("--dir '" + dir + "' is not a folder");
  const uint64_t bytes = opt.file_mb << 20;
  const auto space = fs::space(fs_path(dir));
  if (space.available < bytes + (2ull << 30))
    throw UsageError("not enough free space in '" + dir + "' (needs file size plus 2 GB headroom)");

  RemoveOnExit guard;
  guard.path = fs_path(dir) /
               ("ate-storage-test-" + std::to_string(static_cast<uint64_t>(now_seconds() * 1000)) + ".bin");

  constexpr size_t kBlock = 1u << 20;
  AlignedBuf block(kBlock, 4096);
  Rng rng(7);
  uint64_t* words = reinterpret_cast<uint64_t*>(block.data());
  for (size_t i = 0; i < kBlock / 8; ++i) words[i] = rng.next();
  const uint64_t blocks = bytes / kBlock;

  auto row = [&](const char* test, const char* unit, int threads, uint64_t size, double v) {
    Json r = Json::object();
    r.set("section", "storage").set("test", test).set("backend", File::bypass());
    r.set("threads", threads).set("size_bytes", size).set("unit", unit);
    r.set("median", v).set("min", v).set("max", v).set("samples", 1).set("dir", dir);
    rows.push(r);
  };

  progress("storage: writing " + std::to_string(opt.file_mb) + " MB test file in " + dir);
  {
    File f(guard.path, true);
    guard.armed = true;
    const double start = now_seconds();
    for (uint64_t i = 0; i < blocks; ++i) {
      throw_if_cancelled();
      words[0] = i;
      f.write_at(block.data(), kBlock, i * kBlock);
    }
    f.flush();
    row("sequential_write", "MB/s", 1, bytes, static_cast<double>(bytes) / 1e6 / (now_seconds() - start));
  }

  progress("storage: sequential read");
  {
    File f(guard.path, false);
    const double start = now_seconds();
    for (uint64_t i = 0; i < blocks; ++i) {
      throw_if_cancelled();
      f.read_at(block.data(), kBlock, i * kBlock);
    }
    row("sequential_read", "MB/s", 1, bytes, static_cast<double>(bytes) / 1e6 / (now_seconds() - start));
  }

  for (size_t io : {size_t{4096}, kBlock}) {
    for (int threads : {1, 8}) {
      const std::string label = io == 4096 ? "random_read_4k" : "random_read_1m";
      progress("storage: " + label + ", " + std::to_string(threads) + " thread(s)");
      std::vector<std::vector<double>> lat(static_cast<size_t>(threads));
      std::vector<uint64_t> count(static_cast<size_t>(threads), 0);
      std::vector<std::string> errors(static_cast<size_t>(threads));
      std::vector<std::thread> pool;
      const double start = now_seconds();
      const double seconds = std::max(0.2, opt.seconds * 3);
      for (int t = 0; t < threads; ++t)
        pool.emplace_back([&, t] {
          const size_t ti = static_cast<size_t>(t);
          try {
            File f(guard.path, false);
            AlignedBuf buf(io, 4096);
            Rng r(1000 + static_cast<uint64_t>(t));
            while (now_seconds() - start < seconds && !g_cancel.load()) {
              const uint64_t off = (r.next() % (bytes / io)) * io;
              const double t0 = now_seconds();
              f.read_at(buf.data(), io, off);
              lat[ti].push_back((now_seconds() - t0) * 1e6);
              ++count[ti];
            }
          } catch (const std::exception& e) {
            errors[ti] = e.what();
          }
        });
      for (auto& th : pool) th.join();
      const double elapsed = now_seconds() - start;
      throw_if_cancelled();
      std::vector<double> all;
      uint64_t n = 0;
      for (int t = 0; t < threads; ++t) {
        if (!errors[static_cast<size_t>(t)].empty()) throw std::runtime_error(errors[static_cast<size_t>(t)]);
        n += count[static_cast<size_t>(t)];
        all.insert(all.end(), lat[static_cast<size_t>(t)].begin(), lat[static_cast<size_t>(t)].end());
      }
      row((label + "_throughput").c_str(), "MB/s", threads, io,
          static_cast<double>(n) * static_cast<double>(io) / 1e6 / elapsed);
      row((label + "_p50_latency").c_str(), "us", threads, io, percentile(all, 0.50));
      row((label + "_p95_latency").c_str(), "us", threads, io, percentile(all, 0.95));
    }
  }
}

}  // namespace

void bench_storage(const Options& opt, Json& rows) {
  if (opt.dirs.empty()) throw UsageError("storage benchmark needs --dir <folder> (repeat for more drives)");
  if (opt.file_mb < 16) throw UsageError("--file-mb must be at least 16");
  for (const auto& d : opt.dirs) test_directory(d, opt, rows);
}

}  // namespace ate
