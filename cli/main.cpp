#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "backends/cpu/tensor.hpp"
#include "benchmarks/bench.hpp"
#include "benchmarks/kernels.hpp"
#include "core/json.hpp"
#include "core/util.hpp"
#include "hardware/scan.hpp"
#include "planner/estimate.hpp"

using namespace ate;

namespace {

const char* kHelp = R"(ate - Adaptive Tensor Engine, Phase 1 (maths checks, tensor baseline, estimator)

Usage:
  ate hardware scan              Detect hardware (fast, no load)
  ate hardware profile           Scan, run every benchmark, sustained test, save a report
  ate benchmark cpu              Multiply-add, int8 dot and 4-bit probe by thread count
  ate benchmark memory           Bandwidth and latency
  ate benchmark storage --dir D  Sequential and random reads (creates and deletes one file)
  ate benchmark gpu              Integrated GPU probe through OpenCL
  ate benchmark tensor           ggml baseline at real model shapes, synthetic weights
  ate validate                   Check ggml against independent reference maths
  ate estimate --profile FILE    Estimated speed per model [--tensor FILE]
  ate report FILE...             Summarise saved JSON reports
  ate --help | --version

Options:
  --format text|json|csv   Output format (default text). Progress goes to stderr.
  --out FILE               Also write the full JSON report to FILE
  --threads 1,2,4          Thread counts (default 1,2,3,4,6,8 up to the machine)
  --seconds N              Length of each sample (default 1)
  --repeat N               Samples per measurement (default 3)
  --memory-mb N            Test buffer size (default up to 1024, never over half of free RAM;
                           benchmark tensor: up to 4096, a third of free RAM)
  --backend NAME           auto, avx2, neon or portable
  --dir FOLDER             Storage test folder; repeat for each drive
  --file-mb N              Storage test file size (default 1024)
  --sustained-seconds N    Sustained test length in profile (default 120, 0 to skip)
  --workloads FOLDER       Model shape files (default ./workloads)
  --context N              Estimate: conversation length in tokens (default 4096)
  --target N               Estimate: tokens per second wanted (default 20)
  --config FILE            Read options as key=value lines; command line wins

Exit codes: 0 ok, 1 error, 2 bad usage, 3 not available here, 130 cancelled.
No command downloads anything or loads a model.
)";

struct Cli {
  std::vector<std::string> words;
  Options opt;
  std::string format = "text";
  std::string out;
};

double to_number(const std::string& key, const std::string& v, double lo, double hi) {
  char* end = nullptr;
  const double d = std::strtod(v.c_str(), &end);
  if (v.empty() || *end || !(d >= lo && d <= hi)) {
    std::ostringstream m;
    m << "--" << key << " needs a number from " << lo << " to " << hi << ", got '" << v << "'";
    throw UsageError(m.str());
  }
  return d;
}

double to_count(const std::string& key, const std::string& v, double lo, double hi) {
  const double d = to_number(key, v, lo, hi);
  if (d != std::floor(d)) throw UsageError("--" + key + " needs a whole number, got '" + v + "'");
  return d;
}

void apply(Cli& c, const std::string& key, const std::string& v) {
  if (key == "format") {
    if (v != "text" && v != "json" && v != "csv") throw UsageError("--format is text, json or csv");
    c.format = v;
  } else if (key == "out") {
    c.out = v;
  } else if (key == "threads") {
    c.opt.threads.clear();
    std::istringstream in(v);
    std::string part;
    while (std::getline(in, part, ','))
      c.opt.threads.push_back(static_cast<int>(to_count(key, part, 1, 256)));
    if (c.opt.threads.empty()) throw UsageError("--threads needs a list such as 1,2,4");
  } else if (key == "seconds") {
    c.opt.seconds = to_number(key, v, 0.01, 600);
  } else if (key == "repeat") {
    c.opt.repeat = static_cast<int>(to_count(key, v, 1, 100));
  } else if (key == "memory-mb") {
    c.opt.memory_mb = static_cast<uint64_t>(to_count(key, v, 16, 1 << 20));
  } else if (key == "backend") {
    c.opt.backend = v;
  } else if (key == "dir") {
    c.opt.dirs.push_back(v);
  } else if (key == "file-mb") {
    c.opt.file_mb = static_cast<uint64_t>(to_count(key, v, 16, 1 << 20));
  } else if (key == "sustained-seconds") {
    c.opt.sustained_seconds = to_number(key, v, 0, 7200);
  } else if (key == "workloads") {
    c.opt.workloads = v;
  } else if (key == "profile") {
    c.opt.profile = v;
  } else if (key == "tensor") {
    c.opt.tensor = v;
  } else if (key == "context") {
    c.opt.context = static_cast<int>(to_count(key, v, 0, 1 << 20));
  } else if (key == "target") {
    c.opt.target = to_number(key, v, 0.1, 1000);
  } else {
    throw UsageError("unknown option --" + key);
  }
}

std::string read_file(const std::string& path) {
  std::ifstream in(fs_path(path), std::ios::binary);
  if (!in) throw UsageError("cannot read " + path);
  std::ostringstream s;
  s << in.rdbuf();
  return s.str();
}

void write_file(const std::string& path, const std::string& text) {
  const auto p = fs_path(path);
  if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
  std::ofstream out(p, std::ios::binary);
  out << text;
  out.flush();
  if (!out) throw std::runtime_error("cannot write " + path);
}

std::string g_program_dir;

Cli parse(const std::vector<std::string>& args) {
  Cli c;
  c.opt.program_dir = g_program_dir;
  std::vector<std::pair<std::string, std::string>> given;
  std::string config;
  for (size_t i = 0; i < args.size(); ++i) {
    const std::string& a = args[i];
    if (a.rfind("--", 0) != 0) {
      c.words.push_back(a);
      continue;
    }
    if (i + 1 >= args.size()) throw UsageError(a + " needs a value");
    const std::string key = a.substr(2), value = args[++i];
    if (key == "config") config = value;
    else given.emplace_back(key, value);
  }
  if (!config.empty()) {
    std::istringstream in(read_file(config));
    std::string line;
    while (std::getline(in, line)) {
      while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
      if (line.empty() || line[0] == '#') continue;
      const size_t eq = line.find('=');
      if (eq == std::string::npos) throw UsageError("config line without '=': " + line);
      const std::string key = line.substr(0, eq);
      bool overridden = false;
      for (const auto& g : given) overridden |= g.first == key;
      if (!overridden) apply(c, key, line.substr(eq + 1));
    }
  }
  for (const auto& g : given) apply(c, g.first, g.second);
  return c;
}

// ---------------------------------------------------------------- rendering

std::string human_size(double bytes) {
  if (bytes <= 0) return "-";
  const char* unit[] = {"B", "KiB", "MiB", "GiB", "TiB"};
  int u = 0;
  while (bytes >= 1024 && u < 4) { bytes /= 1024; ++u; }
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.0f %s", bytes, unit[u]);
  return buf;
}

std::string check_line(const Json& r) {
  char line[200];
  std::snprintf(line, sizeof line, "%-4s %-45s %-5s error %9.2e  limit %8.1e\n",
                r.get("result").str() == "pass" ? "pass" : "FAIL", r.get("test").str().c_str(),
                r.get("backend").str().c_str(), r.get("median").number(), r.get("tolerance").number());
  return line;
}

std::string table(const Json& rows) {
  std::string s;
  char line[256];
  std::snprintf(line, sizeof line, "%-8s %-40s %3s %9s %11s %11s %11s  %s\n", "section", "test", "thr", "size",
                "median", "min", "max", "unit");
  s += line;
  for (const Json& r : rows.items()) {
    if (r.get("section").str() == "validate") {  // errors are tiny: show them in full
      s += check_line(r);
      continue;
    }
    // Calculated rows have no range; a printed 0.00 would read as a measurement.
    auto range = [&](const char* key) {
      char value[32] = "-";
      if (!r.get(key).is_null()) std::snprintf(value, sizeof value, "%.2f", r.get(key).number());
      return std::string(value);
    };
    std::snprintf(line, sizeof line, "%-8s %-40s %3.0f %9s %11.2f %11s %11s  %s", r.get("section").str().c_str(),
                  r.get("test").str().c_str(), r.get("threads").number(),
                  human_size(r.get("size_bytes").number()).c_str(), r.get("median").number(), range("min").c_str(),
                  range("max").c_str(), r.get("unit").str().c_str());
    s += line;
    if (r.get("section").str() == "tensor") s += "  [" + r.get("backend").str() + "]";
    if (!r.get("p95").is_null()) {
      std::snprintf(line, sizeof line, "  p95 %.2f", r.get("p95").number());
      s += line;
    }
    if (!r.get("elapsed_s").is_null()) {
      std::snprintf(line, sizeof line, "  at %.0fs", r.get("elapsed_s").number());
      s += line;
    }
    if (!r.get("effective_mhz").is_null()) {
      std::snprintf(line, sizeof line, " %.0f MHz", r.get("effective_mhz").number());
      s += line;
    }
    if (!r.get("dir").is_null()) s += "  [" + r.get("dir").str() + "]";
    s += '\n';
  }
  return s;
}

std::string csv_field(const std::string& v) {
  if (v.find_first_of(",\"\n") == std::string::npos) return v;
  std::string q = "\"";
  for (char ch : v) q += ch == '"' ? std::string("\"\"") : std::string(1, ch);
  return q + "\"";
}

const char* kCsvColumns[] = {"section", "test",   "backend", "threads", "size_bytes",    "unit", "median",
                             "min",     "max",    "samples", "dir",     "elapsed_s",     "effective_mhz", "p50", "p95", "tolerance", "result",
                             "experts_in_test", "layers_in_memory"};

std::string csv_header() {
  std::string s = "source";
  for (const char* k : kCsvColumns) s += std::string(",") + k;
  return s + "\n";
}

std::string csv_rows(const std::string& source, const Json& rows) {
  std::string s;
  for (const Json& r : rows.items()) {
    s += csv_field(source);
    for (const char* k : kCsvColumns) {
      const Json& v = r.get(k);
      s += ',';
      if (v.type() == Json::Type::String) s += csv_field(v.str());
      else if (!v.is_null()) s += v.dump(0);
    }
    s += '\n';
  }
  return s;
}

void flatten(const Json& j, const std::string& path, std::string& s) {
  if (j.type() == Json::Type::Object) {
    for (const auto& [k, v] : j.members()) flatten(v, path.empty() ? k : path + "." + k, s);
  } else if (j.type() == Json::Type::Array) {
    for (size_t i = 0; i < j.items().size(); ++i) flatten(j.items()[i], path + "." + std::to_string(i), s);
  } else {
    s += csv_field(path) + "," + csv_field(j.type() == Json::Type::String ? j.str() : j.dump(0)) + "\n";
  }
}

void tree(const Json& j, int depth, std::string& s) {
  const std::string pad(static_cast<size_t>(depth) * 2, ' ');
  auto scalar = [](const Json& v) { return v.type() == Json::Type::String ? v.str() : v.dump(0); };
  auto nested = [](const Json& v) {
    return (v.type() == Json::Type::Object && !v.members().empty()) ||
           (v.type() == Json::Type::Array && !v.items().empty());
  };
  if (j.type() == Json::Type::Object) {
    for (const auto& [k, v] : j.members()) {
      if (nested(v)) {
        s += pad + k + ":\n";
        tree(v, depth + 1, s);
      } else {
        s += pad + k + ": " + scalar(v) + "\n";
      }
    }
  } else {
    int n = 0;
    for (const Json& v : j.items()) {
      if (nested(v)) {
        s += pad + "#" + std::to_string(++n) + "\n";
        tree(v, depth + 1, s);
      } else {
        s += pad + "- " + scalar(v) + "\n";
      }
    }
  }
}

std::string render(const Json& doc, const std::string& format, const std::string& source) {
  if (format == "json") return doc.dump() + "\n";
  const Json& rows = doc.get("results");
  if (format == "csv") {
    if (!rows.items().empty() || doc.get("hardware").is_null()) return csv_header() + csv_rows(source, rows);
    std::string flat = "key,value\n";
    flatten(doc.get("hardware"), "", flat);
    return flat;
  }
  std::string s;
  s += "command: " + doc.get("command").str() + "   status: " + doc.get("status").str() + "   " +
       doc.get("timestamp").str() + "\n";
  // The tensor report stores the hardware for the record but does not print it.
  const std::string command = doc.get("command").str();
  if (!doc.get("hardware").is_null() && command != "benchmark tensor" && command != "validate")
    tree(doc.get("hardware"), 0, s);
  if (!rows.items().empty()) s += table(rows);
  for (const Json& n : doc.get("notes").items()) s += "note: " + n.str() + "\n";
  return s;
}

Json new_document(const std::string& command, const Cli& c) {
  Json config = Json::object();
  Json threads = Json::array();
  for (int t : thread_list(c.opt)) threads.push(t);
  config.set("threads", threads).set("seconds", c.opt.seconds).set("repeat", c.opt.repeat);
  config.set("memory_mb", c.opt.memory_mb).set("backend", c.opt.backend).set("file_mb", c.opt.file_mb);
  config.set("sustained_seconds", c.opt.sustained_seconds);
  Json doc = Json::object();
  doc.set("tool", "ate").set("schema", 1).set("command", command).set("timestamp", utc_timestamp());
  doc.set("status", "complete").set("build", build_info()).set("config", config);
  doc.set("results", Json::array()).set("notes", Json::array());
  return doc;
}

void append(Json& doc, const Json& rows) {
  Json all = doc.get("results");
  for (const Json& r : rows.items()) all.push(r);
  doc.set("results", all);
}

void note(Json& doc, const std::string& text) {
  Json all = doc.get("notes");
  all.push(text);
  doc.set("notes", all);
}

void standard_notes(Json& doc) {
  note(doc, "Synthetic kernels only. Nothing here is a token-per-second measurement.");
  note(doc, "The 4-bit probe is not ggml Q4_K: no block scales, so real kernels will differ.");
}

int finish(const Cli& c, const Json& doc) {
  if (!c.out.empty()) write_file(c.out, doc.dump() + "\n");
  std::fputs(render(doc, c.format, c.out.empty() ? "live" : c.out).c_str(), stdout);
  return doc.get("status").str() == "cancelled" ? kCancelled : kOk;
}

// ---------------------------------------------------------------- commands

int report(const Cli& c) {
  if (c.words.size() < 2) throw UsageError("report needs at least one JSON file");
  Json docs = Json::array();
  std::string text, csv = csv_header();
  for (size_t i = 1; i < c.words.size(); ++i) {
    Json doc;
    try {
      doc = Json::parse(read_file(c.words[i]));
    } catch (const UsageError&) {
      throw;
    } catch (const std::exception& e) {
      throw std::runtime_error(c.words[i] + ": " + e.what());
    }
    if (doc.get("tool").str() != "ate") throw std::runtime_error(c.words[i] + " is not an ate report");
    docs.push(doc);
    text += "== " + c.words[i] + "\n" + render(doc, "text", c.words[i]) + "\n";
    csv += csv_rows(c.words[i], doc.get("results"));
    if (c.format == "csv" && doc.get("results").items().empty())
      progress(c.words[i] + " has no benchmark rows; use text or json to see it");
  }
  const std::string output = c.format == "json" ? docs.dump() + "\n" : c.format == "csv" ? csv : text;
  if (!c.out.empty()) write_file(c.out, output);
  std::fputs(output.c_str(), stdout);
  return kOk;
}

int profile(Cli c) {
  if (c.out.empty()) {
    std::string stamp = utc_timestamp();
    std::replace(stamp.begin(), stamp.end(), ':', '-');
    c.out = "reports/profile-" + stamp + ".json";
  }
  if (c.opt.dirs.empty()) c.opt.dirs.push_back(".");
  // Reject bad input before spending minutes measuring.
  resolve_backend(c.opt.backend);
  for (const auto& d : c.opt.dirs)
    if (!std::filesystem::is_directory(fs_path(d))) throw UsageError("--dir '" + d + "' is not a folder");
  Json doc = new_document("hardware profile", c);
  standard_notes(doc);
  progress("scanning hardware");
  doc.set("hardware", scan_hardware());

  auto stage = [&](const std::string& name, void (*fn)(const Options&, Json&), const Options& opt) {
    if (g_cancel.load()) return;
    Json rows = Json::array();
    try {
      fn(opt, rows);
    } catch (const Cancelled&) {
    } catch (const Unavailable& e) {
      // Expected on some machines; recorded, and not a failure.
      note(doc, name + " unavailable: " + e.what());
    } catch (const std::exception& e) {
      progress(name + " failed: " + e.what());
      note(doc, name + " stopped early: " + e.what());
      doc.set("status", "incomplete");
    }
    append(doc, rows);
    // Save after every stage so a later failure does not lose earlier results.
    write_file(c.out, doc.dump() + "\n");
  };
  stage("memory", bench_memory, c.opt);
  stage("cpu", bench_cpu, c.opt);
  stage("gpu", bench_gpu, c.opt);
  for (const auto& dir : c.opt.dirs) {
    Options one = c.opt;
    one.dirs = {dir};
    stage("storage (" + dir + ")", bench_storage, one);
  }
  if (c.opt.sustained_seconds > 0) stage("sustained", bench_sustained, c.opt);
  if (g_cancel.load()) doc.set("status", "cancelled");

  write_file(c.out, doc.dump() + "\n");
  auto csv_file = fs_path(c.out);
  csv_file.replace_extension(".csv");
  if (csv_file == fs_path(c.out)) csv_file += ".csv";
  const auto csv_u8 = csv_file.u8string();
  const std::string csv_path(csv_u8.begin(), csv_u8.end());
  write_file(csv_path, csv_header() + csv_rows(c.out, doc.get("results")));
  std::fputs(render(doc, c.format, c.out).c_str(), stdout);
  progress("saved " + c.out + " and " + csv_path);
  const std::string status = doc.get("status").str();
  return status == "cancelled" ? kCancelled : status == "complete" ? kOk : kRuntimeError;
}

int run_validate(const Cli& c) {
  Json doc = new_document("validate", c);
  doc.set("hardware", scan_hardware());
  Json rows = Json::array();
  try {
    validate(c.opt, rows);
  } catch (const Cancelled&) {
    doc.set("status", "cancelled");
  }
  append(doc, rows);
  int failed = 0;
  std::string text;
  for (const Json& r : rows.items()) {
    failed += r.get("result").str() == "pass" ? 0 : 1;
    text += check_line(r);
  }
  text += std::to_string(rows.items().size() - static_cast<size_t>(failed)) + " passed, " +
          std::to_string(failed) + " failed\n";
  if (doc.get("status").str() == "cancelled") text += "CANCELLED: not every check ran.\n";
  if (!c.out.empty()) write_file(c.out, doc.dump() + "\n");
  std::fputs(c.format == "text" ? text.c_str() : render(doc, c.format, "live").c_str(), stdout);
  if (doc.get("status").str() == "cancelled") return kCancelled;
  return failed ? kRuntimeError : kOk;
}

int run_estimate(const Cli& c) {
  Json doc = new_document("estimate", c);
  Json config = doc.get("config");
  config.set("profile", c.opt.profile).set("tensor", c.opt.tensor).set("context", c.opt.context);
  config.set("target", c.opt.target).set("workloads", c.opt.workloads);
  doc.set("config", config);
  Json rows = Json::array();
  const std::string text = estimate(c.opt, rows);
  append(doc, rows);
  note(doc, "Estimates from a cost model. Not measured token generation.");
  if (!c.out.empty()) write_file(c.out, doc.dump() + "\n");
  std::fputs(c.format == "text" ? text.c_str() : render(doc, c.format, "live").c_str(), stdout);
  return kOk;
}

int run(const std::vector<std::string>& args) {
  for (const auto& a : args)
    if (a == "--help" || a == "-h") {
      std::fputs(kHelp, stdout);
      return kOk;
    }
  if (args.size() == 1 && args[0] == "--version") {
    std::printf("ate %s\n", build_info().get("version").str().c_str());
    return kOk;
  }
  if (args.empty()) {
    std::fputs(kHelp, stderr);
    return kUsageError;
  }

  Cli c = parse(args);
  if (c.words.empty()) throw UsageError("no command given");
  if (c.words[0] == "report") return report(c);
  if (c.words.size() == 1 && c.words[0] == "validate") return run_validate(c);
  if (c.words.size() == 1 && c.words[0] == "estimate") return run_estimate(c);
  if (c.words.size() != 2) throw UsageError("expected a command such as 'hardware scan' or 'benchmark cpu'");
  const std::string command = c.words[0] + " " + c.words[1];

  if (command == "hardware scan") {
    Json doc = new_document(command, c);
    doc.set("hardware", scan_hardware());
    return finish(c, doc);
  }
  if (command == "hardware profile") return profile(c);

  void (*fn)(const Options&, Json&) = nullptr;
  if (command == "benchmark cpu") fn = bench_cpu;
  else if (command == "benchmark memory") fn = bench_memory;
  else if (command == "benchmark storage") fn = bench_storage;
  else if (command == "benchmark gpu") fn = bench_gpu;
  else if (command == "benchmark tensor") fn = bench_tensor;
  else throw UsageError("unknown command '" + command + "'");

  Json doc = new_document(command, c);
  if (fn == bench_tensor) {
    note(doc, "ggml on synthetic weights. Nothing here is a token-per-second measurement.");
    doc.set("hardware", scan_hardware());
  } else {
    standard_notes(doc);
  }
  Json rows = Json::array();
  try {
    fn(c.opt, rows);
  } catch (const Cancelled&) {
    doc.set("status", "cancelled");
  } catch (const std::exception& e) {
    if (rows.items().empty()) throw;
    // Keep what was measured before the failure.
    progress(std::string("stopped early: ") + e.what());
    note(doc, std::string("stopped early: ") + e.what());
    doc.set("status", "incomplete");
  }
  append(doc, rows);
  doc.set("peak_memory_bytes", peak_memory_bytes());
  const int code = finish(c, doc);
  return doc.get("status").str() == "incomplete" ? kRuntimeError : code;
}

void on_interrupt(int) {
  g_cancel.store(true);
  std::signal(SIGINT, on_interrupt);  // Windows resets the handler after each signal
}

}  // namespace

#ifdef _WIN32
#include <windows.h>
int wmain(int argc, wchar_t** argv) {
  SetConsoleOutputCP(CP_UTF8);
  std::vector<std::string> args;
  for (int i = 1; i < argc; ++i) {
    const auto u = std::filesystem::path(argv[i]).u8string();
    args.emplace_back(u.begin(), u.end());
  }
  const auto home = std::filesystem::path(argv[0]).parent_path().u8string();
#else
int main(int argc, char** argv) {
  std::vector<std::string> args(argv + 1, argv + argc);
  const auto home = std::filesystem::path(argv[0]).parent_path().u8string();
#endif
  g_program_dir.assign(home.begin(), home.end());
  std::signal(SIGINT, on_interrupt);
  try {
    return run(args);
  } catch (const UsageError& e) {
    std::fprintf(stderr, "error: %s\nrun 'ate --help' for usage\n", e.what());
    return kUsageError;
  } catch (const Unavailable& e) {
    std::fprintf(stderr, "unavailable: %s\n", e.what());
    return kUnavailable;
  } catch (const Cancelled&) {
    std::fprintf(stderr, "cancelled\n");
    return kCancelled;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return kRuntimeError;
  }
}
