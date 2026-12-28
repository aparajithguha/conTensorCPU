// Minimal ordered JSON value: enough to write reports and read them back.
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace ate {

class Json {
 public:
  enum class Type { Null, Bool, Number, String, Array, Object };

  Json() = default;
  Json(bool b) : type_(Type::Bool), bool_(b) {}
  Json(int v) : type_(Type::Number), num_(v) {}
  Json(long v) : type_(Type::Number), num_(static_cast<double>(v)) {}
  Json(long long v) : type_(Type::Number), num_(static_cast<double>(v)) {}
  Json(unsigned v) : type_(Type::Number), num_(v) {}
  Json(unsigned long v) : type_(Type::Number), num_(static_cast<double>(v)) {}
  Json(unsigned long long v) : type_(Type::Number), num_(static_cast<double>(v)) {}
  Json(double v) : type_(Type::Number), num_(v) {}
  Json(const char* s) : type_(Type::String), str_(s ? s : "") {}
  Json(std::string s) : type_(Type::String), str_(std::move(s)) {}

  static Json array() { Json j; j.type_ = Type::Array; return j; }
  static Json object() { Json j; j.type_ = Type::Object; return j; }

  Type type() const { return type_; }
  bool is_null() const { return type_ == Type::Null; }
  double number(double fallback = 0) const { return type_ == Type::Number ? num_ : fallback; }
  bool boolean(bool fallback = false) const { return type_ == Type::Bool ? bool_ : fallback; }
  const std::string& str() const { return str_; }

  // Object access. set() appends or replaces; get() returns null when absent.
  Json& set(const std::string& key, Json value);
  const Json& get(const std::string& key) const;
  const std::vector<std::pair<std::string, Json>>& members() const { return obj_; }

  // Array access.
  Json& push(Json value);
  const std::vector<Json>& items() const { return arr_; }

  std::string dump(int indent = 2) const;
  static Json parse(const std::string& text);  // throws std::runtime_error

 private:
  void write(std::string& out, int indent, int depth) const;

  Type type_ = Type::Null;
  bool bool_ = false;
  double num_ = 0;
  std::string str_;
  std::vector<Json> arr_;
  std::vector<std::pair<std::string, Json>> obj_;
};

}  // namespace ate
