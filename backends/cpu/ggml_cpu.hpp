// Thin owner types around ggml's CPU backend.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

namespace ate {

ggml_type parse_type(const std::string& name);  // "f32", "f16", "q8_0", "q4_0", "q4_k", "q6_k", "mxfp4"
std::string type_label(ggml_type t);

// Encodes nrows rows of n_per_row floats into ggml's format for `type`.
std::vector<uint8_t> quantize(ggml_type type, const float* src, int64_t n_per_row, int64_t nrows);

class Cpu {
 public:
  explicit Cpu(int threads);
  ~Cpu();
  Cpu(const Cpu&) = delete;
  Cpu& operator=(const Cpu&) = delete;
  ggml_backend_t backend() const { return backend_; }
  int threads() const { return threads_; }
  void compute(ggml_cgraph* graph);
  // Buffer type that rearranges 4-bit weights for faster kernels, as llama.cpp
  // does; nullptr when this CPU has none.
  ggml_backend_buffer_type_t repack_type() const;

 private:
  ggml_backend_t backend_;
  ggml_threadpool* pool_;
  int threads_;
};

// Long-lived tensors (weights and inputs) with their own memory.
class Store {
 public:
  explicit Store(size_t max_tensors, ggml_backend_buffer_type_t type = nullptr);
  ~Store();
  Store(const Store&) = delete;
  Store& operator=(const Store&) = delete;
  ggml_tensor* add(ggml_type type, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1);
  void allocate();  // once, after all add() calls
  size_t bytes() const;

 private:
  ggml_context* ctx_;
  ggml_backend_buffer_type_t type_;
  ggml_backend_buffer_t buffer_ = nullptr;
};

// A tensor in the repacked buffer can only be written if ggml has a repacked
// kernel for its type; check this first, or writing it crashes.
inline bool repack_ready(const ggml_tensor* t) { return t->extra != nullptr; }

void set_tensor(ggml_tensor* t, const void* data);
std::vector<float> get_f32(const ggml_tensor* t);
std::vector<int32_t> get_i32(const ggml_tensor* t);

// A computation graph over stored tensors.
class Graph {
 public:
  explicit Graph(size_t max_nodes = 256);
  ~Graph();
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;
  ggml_context* ctx() const { return ctx_; }
  void output(ggml_tensor* t);  // keeps t readable after compute
  void run(Cpu& cpu);

 private:
  ggml_context* ctx_;
  ggml_cgraph* graph_;
  ggml_gallocr_t alloc_ = nullptr;
};

}  // namespace ate
