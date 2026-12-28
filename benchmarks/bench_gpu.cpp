// Integrated GPU probe through OpenCL, loaded at run time so no SDK is needed.
// Vulkan is only detected here; its compute benchmarks come with the ggml
// backend in Phase 3. Each GPU command is kept short to respect the Windows
// display watchdog.
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "benchmarks/bench.hpp"

#ifdef _WIN32
#include <windows.h>
#define ATE_CALL __stdcall
#else
#include <dlfcn.h>
#define ATE_CALL
#endif

namespace ate {

namespace {

struct Library {
  void* handle = nullptr;
  explicit Library(std::initializer_list<const char*> names) {
    for (const char* n : names) {
#ifdef _WIN32
      handle = reinterpret_cast<void*>(LoadLibraryA(n));
#else
      handle = dlopen(n, RTLD_NOW | RTLD_LOCAL);
#endif
      if (handle) break;
    }
  }
  ~Library() {
    // Deliberately not unloaded: GPU drivers may keep threads alive.
  }
  template <class F>
  bool load(F& fn, const char* name) const {
#ifdef _WIN32
    fn = reinterpret_cast<F>(reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle), name)));
#else
    fn = reinterpret_cast<F>(dlsym(handle, name));
#endif
    return fn != nullptr;
  }
};

using cl_int = int32_t;
using cl_uint = uint32_t;
using cl_ulong = uint64_t;
using cl_bitfield = uint64_t;
using cl_platform_id = void*;
using cl_device_id = void*;
using cl_context = void*;
using cl_queue = void*;
using cl_program = void*;
using cl_kernel = void*;
using cl_mem = void*;

constexpr cl_bitfield kDeviceGpu = 1u << 2;
constexpr cl_uint kDeviceComputeUnits = 0x1002, kDeviceClock = 0x100C, kDeviceMaxAlloc = 0x1010,
                  kDeviceGlobalMem = 0x101F, kDeviceName = 0x102B, kDeviceVendor = 0x102C,
                  kDriverVersion = 0x102D, kDeviceVersion = 0x102F, kDeviceExtensions = 0x1030,
                  kDeviceUnified = 0x1035, kPlatformName = 0x0902, kProgramBuildLog = 0x1183;

struct Cl {
  Library lib{
#ifdef _WIN32
      "OpenCL.dll"
#elif defined(__APPLE__)
      "/System/Library/Frameworks/OpenCL.framework/OpenCL"
#else
      "libOpenCL.so.1", "libOpenCL.so"
#endif
  };
  cl_int(ATE_CALL* GetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*);
  cl_int(ATE_CALL* GetPlatformInfo)(cl_platform_id, cl_uint, size_t, void*, size_t*);
  cl_int(ATE_CALL* GetDeviceIDs)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id*, cl_uint*);
  cl_int(ATE_CALL* GetDeviceInfo)(cl_device_id, cl_uint, size_t, void*, size_t*);
  cl_context(ATE_CALL* CreateContext)(const void*, cl_uint, const cl_device_id*, void*, void*, cl_int*);
  cl_queue(ATE_CALL* CreateCommandQueue)(cl_context, cl_device_id, cl_bitfield, cl_int*);
  cl_program(ATE_CALL* CreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
  cl_int(ATE_CALL* BuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*);
  cl_int(ATE_CALL* GetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*);
  cl_kernel(ATE_CALL* CreateKernel)(cl_program, const char*, cl_int*);
  cl_mem(ATE_CALL* CreateBuffer)(cl_context, cl_bitfield, size_t, void*, cl_int*);
  cl_int(ATE_CALL* SetKernelArg)(cl_kernel, cl_uint, size_t, const void*);
  cl_int(ATE_CALL* EnqueueNDRangeKernel)(cl_queue, cl_kernel, cl_uint, const size_t*, const size_t*,
                                         const size_t*, cl_uint, const void*, void*);
  cl_int(ATE_CALL* EnqueueReadBuffer)(cl_queue, cl_mem, cl_uint, size_t, size_t, void*, cl_uint,
                                      const void*, void*);
  cl_int(ATE_CALL* EnqueueWriteBuffer)(cl_queue, cl_mem, cl_uint, size_t, size_t, const void*, cl_uint,
                                       const void*, void*);
  cl_int(ATE_CALL* Finish)(cl_queue);
  cl_int(ATE_CALL* ReleaseMemObject)(cl_mem);
  cl_int(ATE_CALL* ReleaseKernel)(cl_kernel);
  cl_int(ATE_CALL* ReleaseProgram)(cl_program);
  cl_int(ATE_CALL* ReleaseCommandQueue)(cl_queue);
  cl_int(ATE_CALL* ReleaseContext)(cl_context);
  bool ok = false;

  Cl() {
    if (!lib.handle) return;
#define L(n) lib.load(n, "cl" #n)
    ok = L(GetPlatformIDs) && L(GetPlatformInfo) && L(GetDeviceIDs) && L(GetDeviceInfo) && L(CreateContext) &&
         L(CreateCommandQueue) && L(CreateProgramWithSource) && L(BuildProgram) && L(GetProgramBuildInfo) &&
         L(CreateKernel) && L(CreateBuffer) && L(SetKernelArg) && L(EnqueueNDRangeKernel) &&
         L(EnqueueReadBuffer) && L(EnqueueWriteBuffer) && L(Finish) && L(ReleaseMemObject) &&
         L(ReleaseKernel) && L(ReleaseProgram) && L(ReleaseCommandQueue) && L(ReleaseContext);
#undef L
  }

  void check(cl_int err, const char* what) const {
    if (err) throw std::runtime_error(std::string("OpenCL ") + what + " failed (" + std::to_string(err) + ")");
  }

  std::string text(cl_device_id d, cl_uint what) const {
    size_t n = 0;
    if (GetDeviceInfo(d, what, 0, nullptr, &n) || !n) return "";
    std::string s(n, '\0');
    GetDeviceInfo(d, what, n, s.data(), nullptr);
    s.resize(std::strlen(s.c_str()));
    return s;
  }
  template <class T>
  T value(cl_device_id d, cl_uint what) const {
    T v{};
    GetDeviceInfo(d, what, sizeof v, &v, nullptr);
    return v;
  }

  std::vector<std::pair<std::string, cl_device_id>> gpus() const {
    std::vector<std::pair<std::string, cl_device_id>> out;
    cl_uint np = 0;
    if (!ok || GetPlatformIDs(0, nullptr, &np) || !np) return out;
    std::vector<cl_platform_id> platforms(np);
    GetPlatformIDs(np, platforms.data(), nullptr);
    for (cl_platform_id p : platforms) {
      char name[256] = {};
      GetPlatformInfo(p, kPlatformName, sizeof name - 1, name, nullptr);
      cl_uint nd = 0;
      if (GetDeviceIDs(p, kDeviceGpu, 0, nullptr, &nd) || !nd) continue;
      std::vector<cl_device_id> devices(nd);
      GetDeviceIDs(p, kDeviceGpu, nd, devices.data(), nullptr);
      for (cl_device_id d : devices) out.emplace_back(name, d);
    }
    return out;
  }
};

const char* kSource = R"(
__kernel void add1(__global const float* in, __global float* out) {
  size_t i = get_global_id(0);
  out[i] = in[i] + 1.0f;
}
__kernel void mad_chains(__global float* out, const int iters) {
  float4 a = (float4)(get_global_id(0) * 0.001f);
  float4 b = a + 0.01f, c = a + 0.02f, d = a + 0.03f;
  const float4 m = (float4)(0.999f), k = (float4)(0.001f);
  for (int i = 0; i < iters; ++i) {
    a = mad(a, m, k); b = mad(b, m, k); c = mad(c, m, k); d = mad(d, m, k);
  }
  float4 s = a + b + c + d;
  out[get_global_id(0)] = s.x + s.y + s.z + s.w;
}
// Neighbouring work items read neighbouring values, and each group of 16 walks
// its block from start to end, so memory is read in order.
__kernel void read_sum(__global const float4* in, __global float* out, const int per_item) {
  size_t id = get_global_id(0);
  size_t base = (id / 16) * 16 * per_item + id % 16;
  float4 s = (float4)(0.0f);
  for (int i = 0; i < per_item; ++i) s += in[base + (size_t)i * 16];
  out[get_global_id(0)] = s.x + s.y + s.z + s.w;
}
)";

}  // namespace

Json opencl_probe() {
  Json out = Json::object();
  Cl cl;
  out.set("library_found", cl.ok);
  Json devices = Json::array();
  for (const auto& [platform, d] : cl.gpus()) {
    Json j = Json::object();
    j.set("platform", platform).set("name", cl.text(d, kDeviceName)).set("vendor", cl.text(d, kDeviceVendor));
    j.set("version", cl.text(d, kDeviceVersion)).set("driver", cl.text(d, kDriverVersion));
    j.set("compute_units", cl.value<cl_uint>(d, kDeviceComputeUnits));
    j.set("max_clock_mhz", cl.value<cl_uint>(d, kDeviceClock));
    j.set("global_mem_bytes", cl.value<cl_ulong>(d, kDeviceGlobalMem));
    j.set("max_alloc_bytes", cl.value<cl_ulong>(d, kDeviceMaxAlloc));
    j.set("unified_memory", cl.value<cl_uint>(d, kDeviceUnified) != 0);
    const std::string ext = cl.text(d, kDeviceExtensions);
    j.set("fp16", ext.find("cl_khr_fp16") != std::string::npos);
    j.set("subgroups", ext.find("subgroups") != std::string::npos);
    devices.push(j);
  }
  out.set("gpu_devices", devices);
  return out;
}

Json vulkan_probe() {
  Json out = Json::object();
  Library lib{
#ifdef _WIN32
      "vulkan-1.dll"
#elif defined(__APPLE__)
      "libvulkan.1.dylib"
#else
      "libvulkan.so.1"
#endif
  };
  out.set("loader_found", lib.handle != nullptr);
  if (!lib.handle) return out;

  struct InstanceInfo {
    int32_t sType;
    const void* pNext;
    uint32_t flags;
    const void* app;
    uint32_t layerCount;
    const char* const* layers;
    uint32_t extCount;
    const char* const* exts;
  } info{1, nullptr, 0, nullptr, 0, nullptr, 0, nullptr};
  int32_t(ATE_CALL * create)(const InstanceInfo*, const void*, void**) = nullptr;
  void(ATE_CALL * destroy)(void*, const void*) = nullptr;
  int32_t(ATE_CALL * enumerate)(void*, uint32_t*, void**) = nullptr;
  void(ATE_CALL * properties)(void*, void*) = nullptr;
  if (!(lib.load(create, "vkCreateInstance") && lib.load(destroy, "vkDestroyInstance") &&
        lib.load(enumerate, "vkEnumeratePhysicalDevices") &&
        lib.load(properties, "vkGetPhysicalDeviceProperties")))
    return out;
  void* instance = nullptr;
  if (create(&info, nullptr, &instance) != 0) return out;
  uint32_t n = 0;
  enumerate(instance, &n, nullptr);
  std::vector<void*> devices(n);
  if (n) enumerate(instance, &n, devices.data());
  Json list = Json::array();
  for (uint32_t i = 0; i < n; ++i) {
    // VkPhysicalDeviceProperties starts with five 32-bit fields and a 256-byte
    // name; the whole struct is under 1 KiB, so 4 KiB is a safe target.
    alignas(8) uint8_t p[4096] = {};
    properties(devices[i], p);
    uint32_t head[5];
    std::memcpy(head, p, sizeof head);
    char name[257] = {};
    std::memcpy(name, p + sizeof head, 256);
    Json j = Json::object();
    j.set("name", name);
    j.set("api_version", std::to_string((head[0] >> 22) & 0x7F) + "." + std::to_string((head[0] >> 12) & 0x3FF));
    j.set("driver_version_raw", head[1]).set("vendor_id", head[2]);
    j.set("type", head[4] == 1 ? "integrated" : head[4] == 2 ? "discrete" : "other");
    list.push(j);
  }
  destroy(instance, nullptr);
  out.set("devices", list);
  return out;
}

void bench_gpu(const Options& opt, Json& rows) {
  Cl cl;
  if (!cl.ok) throw Unavailable("OpenCL is not available on this machine");
  const auto gpus = cl.gpus();
  if (gpus.empty()) throw Unavailable("no OpenCL GPU device found");
  const cl_device_id d = gpus.front().second;

  cl_int err = 0;
  cl_context ctx = cl.CreateContext(nullptr, 1, &d, nullptr, nullptr, &err);
  cl.check(err, "context");
  cl_queue q = cl.CreateCommandQueue(ctx, d, 0, &err);
  cl.check(err, "queue");
  const char* src = kSource;
  cl_program prog = cl.CreateProgramWithSource(ctx, 1, &src, nullptr, &err);
  cl.check(err, "program");
  if (cl.BuildProgram(prog, 1, &d, "", nullptr, nullptr)) {
    char log[4096] = {};
    cl.GetProgramBuildInfo(prog, d, kProgramBuildLog, sizeof log - 1, log, nullptr);
    throw std::runtime_error(std::string("OpenCL build failed: ") + log);
  }
  auto kernel = [&](const char* name) {
    cl_kernel k = cl.CreateKernel(prog, name, &err);
    cl.check(err, name);
    return k;
  };
  auto buffer = [&](size_t bytes) {
    cl_mem m = cl.CreateBuffer(ctx, 1 /* read-write */, bytes, nullptr, &err);
    cl.check(err, "buffer");
    return m;
  };
  auto arg = [&](cl_kernel k, cl_uint i, const auto& v) { cl.check(cl.SetKernelArg(k, i, sizeof v, &v), "arg"); };
  auto run = [&](cl_kernel k, size_t global) {
    cl.check(cl.EnqueueNDRangeKernel(q, k, 1, nullptr, &global, nullptr, 0, nullptr, nullptr), "enqueue");
    cl.check(cl.Finish(q), "finish");
  };

  progress("gpu: correctness check");
  cl_kernel add1 = kernel("add1");
  std::vector<float> in(4096), out(4096);
  for (size_t i = 0; i < in.size(); ++i) in[i] = static_cast<float>(i);
  const size_t check_bytes = in.size() * sizeof(float);
  cl_mem a = buffer(check_bytes), b = buffer(check_bytes);
  cl.check(cl.EnqueueWriteBuffer(q, a, 1, 0, check_bytes, in.data(), 0, nullptr, nullptr), "write");
  arg(add1, 0, a);
  arg(add1, 1, b);
  run(add1, in.size());
  cl.check(cl.EnqueueReadBuffer(q, b, 1, 0, check_bytes, out.data(), 0, nullptr, nullptr), "read");
  for (size_t i = 0; i < in.size(); ++i)
    if (out[i] != in[i] + 1.0f) throw std::runtime_error("GPU returned wrong results; do not use this backend");

  progress("gpu: dispatch latency");
  rows.push(measure("gpu", "dispatch_and_wait", "us", 1, 4, "opencl", opt.repeat, [&] {
    const double start = now_seconds();
    int n = 0;
    do {
      run(add1, 1);
      ++n;
    } while (now_seconds() - start < opt.seconds);
    return (now_seconds() - start) / n * 1e6;
  }));

  progress("gpu: f32 multiply-add");
  cl_kernel mad = kernel("mad_chains");
  constexpr size_t kItems = 4096;
  cl_mem sink = buffer(kItems * sizeof(float));
  int iters = 256;
  arg(mad, 0, sink);
  for (;;) {  // grow until one command takes about 20 ms
    arg(mad, 1, iters);
    const double t0 = now_seconds();
    run(mad, kItems);
    if (now_seconds() - t0 > 0.02 || iters >= (1 << 20)) break;
    throw_if_cancelled();
    iters *= 2;
  }
  rows.push(measure("gpu", "f32_fma", "GFLOP/s", 1, 0, "opencl", opt.repeat, [&] {
    const double start = now_seconds();
    double flops = 0;
    do {
      throw_if_cancelled();
      run(mad, kItems);
      flops += static_cast<double>(kItems) * iters * 4 /*chains*/ * 4 /*lanes*/ * 2;
    } while (now_seconds() - start < opt.seconds);
    return flops / (now_seconds() - start) / 1e9;
  }));

  progress("gpu: memory read and transfer");
  const uint64_t max_alloc = cl.value<cl_ulong>(d, kDeviceMaxAlloc);
  const size_t big = static_cast<size_t>(
      std::min<uint64_t>(opt.memory_mb ? opt.memory_mb << 20 : 256u << 20, max_alloc ? max_alloc / 2 : 64u << 20));
  cl_mem data = buffer(big);
  std::vector<uint8_t> host(big, 0);
  rows.push(measure("gpu", "host_to_device_copy", "GB/s", 1, big, "opencl", opt.repeat, [&] {
    const double start = now_seconds();
    double bytes = 0;
    do {
      throw_if_cancelled();
      cl.check(cl.EnqueueWriteBuffer(q, data, 1, 0, big, host.data(), 0, nullptr, nullptr), "write");
      cl.check(cl.Finish(q), "finish");
      bytes += static_cast<double>(big);
    } while (now_seconds() - start < opt.seconds);
    return bytes / (now_seconds() - start) / 1e9;
  }));

  cl_kernel reader = kernel("read_sum");
  constexpr size_t kReadItems = 4096;
  const int per_item = static_cast<int>(big / 16 / kReadItems);
  cl_mem partial = buffer(kReadItems * sizeof(float));
  arg(reader, 0, data);
  arg(reader, 1, partial);
  arg(reader, 2, per_item);
  rows.push(measure("gpu", "memory_read", "GB/s", 1, big, "opencl", opt.repeat, [&] {
    const double start = now_seconds();
    double bytes = 0;
    do {
      throw_if_cancelled();
      run(reader, kReadItems);
      bytes += static_cast<double>(per_item) * 16 * kReadItems;
    } while (now_seconds() - start < opt.seconds);
    return bytes / (now_seconds() - start) / 1e9;
  }));

  for (cl_mem m : {a, b, sink, data, partial}) cl.ReleaseMemObject(m);
  for (cl_kernel k : {add1, mad, reader}) cl.ReleaseKernel(k);
  cl.ReleaseProgram(prog);
  cl.ReleaseCommandQueue(q);
  cl.ReleaseContext(ctx);
}

}  // namespace ate
