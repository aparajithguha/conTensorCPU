#include "hardware/scan.hpp"

#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "benchmarks/bench.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#define ATE_X86 1
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#ifdef _WIN32
#include <windows.h>
#include <dxgi.h>
#include <pdh.h>
#include <psapi.h>
#include <winioctl.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/resource.h>
#include <sys/mount.h>
#include <sys/sysctl.h>
#include <sys/utsname.h>
#include <unistd.h>
#else
#include <fstream>
#include <sys/utsname.h>
#include <unistd.h>
#endif

namespace ate {

#ifdef ATE_X86
static void cpuid(unsigned leaf, unsigned sub, unsigned r[4]) {
#ifdef _MSC_VER
  int regs[4];
  __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(sub));
  for (int i = 0; i < 4; ++i) r[i] = static_cast<unsigned>(regs[i]);
#else
  __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
}

static unsigned long long xcr0() {
#ifdef _MSC_VER
  return _xgetbv(0);
#else
  unsigned lo, hi;
  __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
  return (static_cast<unsigned long long>(hi) << 32) | lo;
#endif
}
#endif

CpuFeatures cpu_features() {
  CpuFeatures f;
#ifdef ATE_X86
  unsigned r[4];
  cpuid(0, 0, r);
  const unsigned max_leaf = r[0];
  cpuid(1, 0, r);
  const bool osxsave = r[2] & (1u << 27);
  const unsigned long long x = osxsave ? xcr0() : 0;
  const bool ymm = (x & 0x6) == 0x6;
  f.avx = ymm && (r[2] & (1u << 28));
  f.fma = ymm && (r[2] & (1u << 12));
  f.f16c = ymm && (r[2] & (1u << 29));
  if (max_leaf >= 7) {
    cpuid(7, 0, r);
    f.avx2 = ymm && (r[1] & (1u << 5));
    f.avx512f = (x & 0xE6) == 0xE6 && (r[1] & (1u << 16));
  }
#elif defined(__aarch64__) || defined(_M_ARM64)
  f.neon = true;
#ifdef __APPLE__
  int v = 0;
  size_t n = sizeof v;
  if (sysctlbyname("hw.optional.arm.FEAT_DotProd", &v, &n, nullptr, 0) == 0) f.dotprod = v != 0;
#endif
#endif
  return f;
}

#ifdef ATE_X86
// Cache levels from CPUID leaf 4 (Intel). An L4 entry is the on-package eDRAM.
static Json cpuid_caches() {
  Json out = Json::array();
  unsigned r[4];
  cpuid(0, 0, r);
  if (r[0] < 4) return out;
  for (unsigned sub = 0; sub < 16; ++sub) {
    cpuid(4, sub, r);
    const unsigned type = r[0] & 0x1F;
    if (!type) break;
    const uint64_t ways = ((r[1] >> 22) & 0x3FF) + 1;
    const uint64_t partitions = ((r[1] >> 12) & 0x3FF) + 1;
    const uint64_t line = (r[1] & 0xFFF) + 1;
    const uint64_t sets = static_cast<uint64_t>(r[2]) + 1;
    Json c = Json::object();
    c.set("level", (r[0] >> 5) & 0x7);
    c.set("type", type == 1 ? "data" : type == 2 ? "instruction" : "unified");
    c.set("size_bytes", ways * partitions * line * sets);
    c.set("line_bytes", line);
    out.push(c);
  }
  return out;
}

static std::string cpu_brand() {
  unsigned r[4];
  cpuid(0x80000000u, 0, r);
  if (r[0] < 0x80000004u) return "unavailable";
  char name[49] = {};
  for (unsigned i = 0; i < 3; ++i) {
    cpuid(0x80000002u + i, 0, r);
    std::memcpy(name + 16 * i, r, 16);
  }
  std::string s(name);
  while (!s.empty() && s.front() == ' ') s.erase(s.begin());
  return s;
}
#endif

#ifdef _WIN32

static std::string narrow(const wchar_t* w) {
  const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
  if (n <= 1) return "";
  std::string s(static_cast<size_t>(n - 1), '\0');
  WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
  return s;
}

uint64_t total_ram_bytes() {
  MEMORYSTATUSEX m{};
  m.dwLength = sizeof m;
  return GlobalMemoryStatusEx(&m) ? m.ullTotalPhys : 0;
}

uint64_t available_ram_bytes() {
  MEMORYSTATUSEX m{};
  m.dwLength = sizeof m;
  return GlobalMemoryStatusEx(&m) ? m.ullAvailPhys : 0;
}

uint64_t peak_memory_bytes() {
  PROCESS_MEMORY_COUNTERS c{};
  return K32GetProcessMemoryInfo(GetCurrentProcess(), &c, sizeof c) ? c.PeakWorkingSetSize : 0;
}

static Json os_info() {
  Json o = Json::object();
  o.set("name", "Windows");
  using Fn = LONG(WINAPI*)(OSVERSIONINFOW*);
  auto fn = reinterpret_cast<Fn>(reinterpret_cast<void*>(
      GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "RtlGetVersion")));
  OSVERSIONINFOW v{};
  v.dwOSVersionInfoSize = sizeof v;
  if (fn && fn(&v) == 0)
    o.set("version", std::to_string(v.dwMajorVersion) + "." + std::to_string(v.dwMinorVersion) +
                         "." + std::to_string(v.dwBuildNumber));
  return o;
}

static int physical_cores() {
  DWORD len = 0;
  GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
  if (!len) return 0;
  std::vector<uint8_t> buf(len);
  auto* first = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data());
  if (!GetLogicalProcessorInformationEx(RelationProcessorCore, first, &len)) return 0;
  int cores = 0;
  for (DWORD off = 0; off < len; ++cores)
    off += reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off)->Size;
  return cores;
}

// SMBIOS type 17: one record per memory slot. Serial numbers are not read.
static Json memory_modules() {
  Json out = Json::array();
  const DWORD provider = 0x52534D42;  // 'RSMB'
  const UINT size = GetSystemFirmwareTable(provider, 0, nullptr, 0);
  if (size < 8) return out;
  std::vector<uint8_t> buf(size);
  if (GetSystemFirmwareTable(provider, 0, buf.data(), size) != size) return out;
  const uint8_t* p = buf.data() + 8;
  const uint8_t* end = buf.data() + buf.size();
  while (p + 4 <= end) {
    const uint8_t type = p[0], len = p[1];
    if (len < 4 || p + len > end) break;
    std::vector<std::string> strings;
    const uint8_t* q = p + len;
    while (q < end && *q) {
      const char* s = reinterpret_cast<const char*>(q);
      size_t n = 0;
      while (q + n < end && q[n]) ++n;
      strings.emplace_back(s, n);
      q += n + 1;
    }
    q += strings.empty() ? 2 : 1;
    auto word = [&](unsigned off) -> unsigned {
      return off + 1 < len ? static_cast<unsigned>(p[off] | (p[off + 1] << 8)) : 0;
    };
    auto text = [&](unsigned off) -> std::string {
      const unsigned idx = off < len ? p[off] : 0;
      return idx && idx <= strings.size() ? strings[idx - 1] : "";
    };
    if (type == 17) {
      uint64_t mb = word(0x0C);
      if (mb == 0x7FFF && len >= 0x20) mb = word(0x1C) | (static_cast<uint64_t>(word(0x1E)) << 16);
      else if (mb & 0x8000) mb = (mb & 0x7FFF) / 1024;
      if (mb && mb != 0xFFFF) {
        Json m = Json::object();
        m.set("locator", text(0x10)).set("bank", text(0x11)).set("size_mb", mb);
        m.set("rated_mts", word(0x15)).set("configured_mts", word(0x20));
        m.set("manufacturer", text(0x17)).set("part_number", text(0x1A));
        out.push(m);
      }
    }
    if (type == 127) break;
    p = q;
  }
  return out;
}

static Json display_adapters() {
  Json out = Json::array();
  IDXGIFactory1* factory = nullptr;
  if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))))
    return out;
  IDXGIAdapter1* adapter = nullptr;
  for (UINT i = 0; factory->EnumAdapters1(i, &adapter) == S_OK; ++i) {
    DXGI_ADAPTER_DESC1 d{};
    if (SUCCEEDED(adapter->GetDesc1(&d)) && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
      Json a = Json::object();
      a.set("name", narrow(d.Description)).set("vendor_id", d.VendorId).set("device_id", d.DeviceId);
      a.set("dedicated_video_bytes", static_cast<uint64_t>(d.DedicatedVideoMemory));
      a.set("shared_system_bytes", static_cast<uint64_t>(d.SharedSystemMemory));
      LARGE_INTEGER umd{};
      if (SUCCEEDED(adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd))) {
        const uint64_t v = static_cast<uint64_t>(umd.QuadPart);
        a.set("driver_version", std::to_string(v >> 48) + "." + std::to_string((v >> 32) & 0xFFFF) +
                                    "." + std::to_string((v >> 16) & 0xFFFF) + "." +
                                    std::to_string(v & 0xFFFF));
      }
      out.push(a);
    }
    adapter->Release();
  }
  factory->Release();
  return out;
}

static Json volumes() {
  Json out = Json::array();
  const DWORD drives = GetLogicalDrives();
  for (int i = 0; i < 26; ++i) {
    if (!(drives & (1u << i))) continue;
    const wchar_t letter = static_cast<wchar_t>(L'A' + i);
    const wchar_t root[] = {letter, L':', L'\\', 0};
    if (GetDriveTypeW(root) != DRIVE_FIXED) continue;
    Json v = Json::object();
    v.set("mount", narrow(root));
    ULARGE_INTEGER avail{}, total{}, free_bytes{};
    if (GetDiskFreeSpaceExW(root, &avail, &total, &free_bytes))
      v.set("total_bytes", total.QuadPart).set("free_bytes", avail.QuadPart);
    const wchar_t dev[] = {L'\\', L'\\', L'.', L'\\', letter, L':', 0};
    HANDLE h = CreateFileW(dev, 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
      STORAGE_PROPERTY_QUERY q{};
      q.PropertyId = StorageDeviceProperty;
      q.QueryType = PropertyStandardQuery;
      alignas(8) uint8_t buf[1024] = {};
      DWORD got = 0;
      if (DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof q, buf, sizeof buf, &got, nullptr)) {
        const auto* d = reinterpret_cast<const STORAGE_DEVICE_DESCRIPTOR*>(buf);
        if (d->ProductIdOffset && d->ProductIdOffset < got)
          v.set("model", std::string(reinterpret_cast<const char*>(buf) + d->ProductIdOffset));
        const int bus = static_cast<int>(d->BusType);
        v.set("bus", bus == 17 ? "NVMe" : bus == 11 ? "SATA" : bus == 7 ? "USB"
                                                    : "bus type " + std::to_string(bus));
      }
      CloseHandle(h);
    }
    out.push(v);
  }
  return out;
}

struct FreqSampler::Impl {
  PDH_HQUERY query = nullptr;
  PDH_HCOUNTER counter = nullptr;
  double base_mhz = 0;
};

FreqSampler::FreqSampler() : impl_(new Impl) {
  struct PowerInfo { ULONG number, max_mhz, current_mhz, limit_mhz, max_idle, cur_idle; };
  SYSTEM_INFO si{};
  GetSystemInfo(&si);
  std::vector<PowerInfo> info(si.dwNumberOfProcessors);
  using PowerFn = LONG(WINAPI*)(int, void*, ULONG, void*, ULONG);
  HMODULE dll = LoadLibraryW(L"powrprof.dll");
  PowerFn power = dll ? reinterpret_cast<PowerFn>(
                            reinterpret_cast<void*>(GetProcAddress(dll, "CallNtPowerInformation")))
                      : nullptr;
  constexpr int kProcessorInformation = 11;
  if (power && !info.empty() &&
      power(kProcessorInformation, nullptr, 0, info.data(),
            static_cast<ULONG>(info.size() * sizeof(PowerInfo))) == 0)
    impl_->base_mhz = info[0].max_mhz;
  if (PdhOpenQueryW(nullptr, 0, &impl_->query) != ERROR_SUCCESS) return;
  if (PdhAddEnglishCounterW(impl_->query, L"\\Processor Information(_Total)\\% Processor Performance", 0,
                            &impl_->counter) != ERROR_SUCCESS)
    impl_->counter = nullptr;
  else
    PdhCollectQueryData(impl_->query);
}

FreqSampler::~FreqSampler() {
  if (impl_->query) PdhCloseQuery(impl_->query);
}

double FreqSampler::sample_mhz() {
  if (!impl_->counter || PdhCollectQueryData(impl_->query) != ERROR_SUCCESS) return 0;
  PDH_FMT_COUNTERVALUE v{};
  if (PdhGetFormattedCounterValue(impl_->counter, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, nullptr, &v) !=
      ERROR_SUCCESS)
    return 0;
  return impl_->base_mhz * v.doubleValue / 100.0;
}

#else  // macOS and Linux

struct FreqSampler::Impl {};
FreqSampler::FreqSampler() = default;
FreqSampler::~FreqSampler() = default;
double FreqSampler::sample_mhz() { return 0; }

#ifdef __APPLE__
static uint64_t sysctl_u64(const char* name) {
  uint64_t v = 0;
  size_t n = sizeof v;
  return sysctlbyname(name, &v, &n, nullptr, 0) == 0 ? v : 0;
}

[[maybe_unused]] static std::string sysctl_str(const char* name) {
  char buf[256] = {};
  size_t n = sizeof buf - 1;
  return sysctlbyname(name, buf, &n, nullptr, 0) == 0 ? std::string(buf) : std::string("unavailable");
}

uint64_t total_ram_bytes() { return sysctl_u64("hw.memsize"); }

uint64_t available_ram_bytes() {
  vm_statistics64_data_t s{};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&s), &count) !=
      KERN_SUCCESS)
    return 0;
  const uint64_t pages = static_cast<uint64_t>(s.free_count) + s.inactive_count + s.purgeable_count;
  return pages * static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
}

uint64_t peak_memory_bytes() {
  rusage u{};
  return getrusage(RUSAGE_SELF, &u) == 0 ? static_cast<uint64_t>(u.ru_maxrss) : 0;  // bytes on macOS
}
#else
static uint64_t meminfo_kb(const std::string& key) {
  std::ifstream in("/proc/meminfo");
  std::string k, unit;
  uint64_t v = 0;
  while (in >> k >> v) {
    std::getline(in, unit);
    if (k == key) return v;
  }
  return 0;
}
uint64_t total_ram_bytes() { return meminfo_kb("MemTotal:") * 1024; }
uint64_t available_ram_bytes() { return meminfo_kb("MemAvailable:") * 1024; }
uint64_t peak_memory_bytes() { return 0; }  // not read on Linux
#endif

static Json os_info() {
  Json o = Json::object();
  utsname u{};
  if (uname(&u) == 0) o.set("name", u.sysname).set("version", u.release).set("machine", u.machine);
  return o;
}

#endif

Json scan_hardware() {
  Json scan = Json::object();
  scan.set("os", os_info());

  const CpuFeatures f = cpu_features();
  Json cpu = Json::object();
#if defined(ATE_X86)
  cpu.set("arch", "x86_64").set("model", cpu_brand());
#elif defined(__APPLE__)
  cpu.set("arch", "arm64").set("model", sysctl_str("machdep.cpu.brand_string"));
#else
  cpu.set("arch", "other").set("model", "unavailable");
#endif
#ifdef _WIN32
  cpu.set("physical_cores", physical_cores());
#elif defined(__APPLE__)
  cpu.set("physical_cores", sysctl_u64("hw.physicalcpu"));
#endif
  cpu.set("logical_processors", std::thread::hardware_concurrency());
  Json feat = Json::object();
  feat.set("avx", f.avx).set("avx2", f.avx2).set("fma", f.fma).set("f16c", f.f16c);
  feat.set("avx512f", f.avx512f).set("neon", f.neon).set("dotprod", f.dotprod);
  cpu.set("features", feat);
#if defined(ATE_X86)
  cpu.set("caches", cpuid_caches());
#elif defined(__APPLE__)
  Json caches = Json::object();
  caches.set("l1d_bytes", sysctl_u64("hw.l1dcachesize")).set("l2_bytes", sysctl_u64("hw.l2cachesize"));
  caches.set("line_bytes", sysctl_u64("hw.cachelinesize"));
  cpu.set("caches", caches);
#endif
  scan.set("cpu", cpu);

  Json mem = Json::object();
  mem.set("total_bytes", total_ram_bytes()).set("available_bytes", available_ram_bytes());
#ifdef _WIN32
  Json modules = memory_modules();
  mem.set("modules", modules);
  mem.set("populated_slots", static_cast<int>(modules.items().size()));
#else
  mem.set("modules", "unavailable on this OS");
#endif
  mem.set("channel_mode", "not reported by the OS; judge from module count and measured bandwidth");
  scan.set("memory", mem);

  Json gpu = Json::object();
#ifdef _WIN32
  gpu.set("adapters", display_adapters());
#endif
  gpu.set("opencl", opencl_probe());
  gpu.set("vulkan", vulkan_probe());
  scan.set("gpu", gpu);

#ifdef _WIN32
  scan.set("volumes", volumes());
#elif defined(__APPLE__)
  struct statfs fs{};
  Json vols = Json::array();
  if (statfs("/", &fs) == 0) {
    Json v = Json::object();
    v.set("mount", "/").set("filesystem", fs.f_fstypename);
    v.set("total_bytes", static_cast<uint64_t>(fs.f_blocks) * fs.f_bsize);
    v.set("free_bytes", static_cast<uint64_t>(fs.f_bavail) * fs.f_bsize);
    vols.push(v);
  }
  scan.set("volumes", vols);
#endif

  Json sensors = Json::object();
  sensors.set("cpu_temperature", "unavailable (needs a vendor driver)");
  sensors.set("package_power", "unavailable (needs a vendor driver)");
#ifdef _WIN32
  sensors.set("cpu_frequency", "effective clock via performance counter during sustained test");
#else
  sensors.set("cpu_frequency", "unavailable");
#endif
  scan.set("sensors", sensors);
  return scan;
}

}  // namespace ate
