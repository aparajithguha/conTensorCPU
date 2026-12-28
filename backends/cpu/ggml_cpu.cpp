#include "backends/cpu/ggml_cpu.hpp"

#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "core/util.hpp"
#include "ggml-alloc.h"

namespace ate {

ggml_type parse_type(const std::string& name) {
  if (name == "f32") return GGML_TYPE_F32;
  if (name == "f16") return GGML_TYPE_F16;
  if (name == "q8_0") return GGML_TYPE_Q8_0;
  if (name == "q4_0") return GGML_TYPE_Q4_0;
  if (name == "q4_k") return GGML_TYPE_Q4_K;
  if (name == "q6_k") return GGML_TYPE_Q6_K;
  if (name == "mxfp4") return GGML_TYPE_MXFP4;
  throw UsageError("unknown tensor type '" + name + "'");
}

std::string type_label(ggml_type t) {
  std::string s = ggml_type_name(t);
  for (auto& c : s) c = static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
  return s;
}

// ggml does not check this everywhere, and a partial block computes nonsense.
static void check_width(ggml_type type, int64_t n_per_row) {
  if (n_per_row % ggml_blck_size(type) != 0)
    throw std::runtime_error(std::string(ggml_type_name(type)) + " cannot store rows of " + std::to_string(n_per_row) +
                             " values");
}

std::vector<uint8_t> quantize(ggml_type type, const float* src, int64_t n_per_row, int64_t nrows) {
  check_width(type, n_per_row);
  std::vector<uint8_t> out(ggml_row_size(type, n_per_row) * static_cast<size_t>(nrows));
  if (type == GGML_TYPE_F32) std::memcpy(out.data(), src, out.size());
  else ggml_quantize_chunk(type, src, out.data(), 0, nrows, n_per_row, nullptr);
  return out;
}

static void log_problems_only(ggml_log_level level, const char* text, void*) {
  if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
}

Cpu::Cpu(int threads) : threads_(threads) {
  ggml_log_set(log_problems_only, nullptr);
  backend_ = ggml_backend_cpu_init();
  if (!backend_) throw std::runtime_error("ggml CPU backend could not start");
  ggml_threadpool_params p = ggml_threadpool_params_default(threads);
  pool_ = ggml_threadpool_new(&p);
  if (!pool_) {
    ggml_backend_free(backend_);
    throw std::runtime_error("ggml thread pool could not start");
  }
  ggml_backend_cpu_set_n_threads(backend_, threads);
  ggml_backend_cpu_set_threadpool(backend_, pool_);
}

Cpu::~Cpu() {
  ggml_backend_free(backend_);
  ggml_threadpool_free(pool_);
}

void Cpu::compute(ggml_cgraph* graph) {
  if (ggml_backend_graph_compute(backend_, graph) != GGML_STATUS_SUCCESS)
    throw std::runtime_error("ggml graph computation failed");
}

ggml_backend_buffer_type_t Cpu::repack_type() const {
  ggml_backend_dev_t dev = ggml_backend_get_device(backend_);
  ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
  auto extra = reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
      ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts"));
  if (!extra) return nullptr;
  ggml_backend_buffer_type_t* list = extra(dev);
  for (; list && *list; ++list)
    if (std::strstr(ggml_backend_buft_name(*list), "REPACK")) return *list;
  return nullptr;
}

static ggml_context* make_context(size_t tensors, size_t graph_nodes) {
  ggml_init_params p{};
  p.mem_size = ggml_tensor_overhead() * tensors + (graph_nodes ? ggml_graph_overhead_custom(graph_nodes, false) : 0) + 4096;
  p.no_alloc = true;
  ggml_context* ctx = ggml_init(p);
  if (!ctx) throw std::runtime_error("ggml context allocation failed");
  return ctx;
}

Store::Store(size_t max_tensors, ggml_backend_buffer_type_t type)
    : ctx_(make_context(max_tensors, 0)), type_(type ? type : ggml_backend_cpu_buffer_type()) {}

Store::~Store() {
  if (buffer_) ggml_backend_buffer_free(buffer_);
  ggml_free(ctx_);
}

ggml_tensor* Store::add(ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2) {
  check_width(type, ne0);
  return ne2 > 1 ? ggml_new_tensor_3d(ctx_, type, ne0, ne1, ne2) : ggml_new_tensor_2d(ctx_, type, ne0, ne1);
}

void Store::allocate() {
  buffer_ = ggml_backend_alloc_ctx_tensors_from_buft(ctx_, type_);
  if (!buffer_) throw std::runtime_error("not enough memory for the test tensors; lower --memory-mb");
}

size_t Store::bytes() const { return buffer_ ? ggml_backend_buffer_get_size(buffer_) : 0; }

void set_tensor(ggml_tensor* t, const void* data) { ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t)); }

std::vector<float> get_f32(const ggml_tensor* t) {
  std::vector<float> v(static_cast<size_t>(ggml_nelements(t)));
  ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
  return v;
}

std::vector<int32_t> get_i32(const ggml_tensor* t) {
  std::vector<int32_t> v(static_cast<size_t>(ggml_nelements(t)));
  ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(int32_t));
  return v;
}

Graph::Graph(size_t max_nodes) : ctx_(make_context(max_nodes * 3, max_nodes)) {
  graph_ = ggml_new_graph_custom(ctx_, max_nodes, false);
}

Graph::~Graph() {
  if (alloc_) ggml_gallocr_free(alloc_);
  ggml_free(ctx_);
}

void Graph::output(ggml_tensor* t) {
  ggml_set_output(t);
  ggml_build_forward_expand(graph_, t);
}

void Graph::run(Cpu& cpu) {
  if (!alloc_) {
    alloc_ = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    if (!ggml_gallocr_alloc_graph(alloc_, graph_)) throw std::runtime_error("ggml graph allocation failed");
  }
  cpu.compute(graph_);
}

}  // namespace ate
