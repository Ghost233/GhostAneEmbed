// ane_trace — external, unprivileged IOReport sampler for ANE hardware-activity
// counters. It wraps a child command and records raw counter deltas during an
// idle baseline window and the workload window. It never uses the engine's
// private ANE API, so it is an independent device-activity instrument.
//
// Build: cmake --build build --target ane_trace
// Usage: ane_trace [--interval <ms>] [--idle-ms <ms>] [--output <json>] -- <command...>

#include <CoreFoundation/CoreFoundation.h>
#include <dlfcn.h>
#include <sys/sysctl.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {

using fn_copy_in_group = CFMutableDictionaryRef (*)(CFStringRef, CFStringRef, uint64_t, uint64_t,
                                                    uint64_t);
using fn_merge = void (*)(CFMutableDictionaryRef, CFDictionaryRef, CFTypeRef);
using fn_create_sub = CFDictionaryRef (*)(void *, CFMutableDictionaryRef,
                                          CFMutableDictionaryRef *, uint64_t, CFTypeRef);
using fn_create_samples = CFDictionaryRef (*)(CFDictionaryRef, CFMutableDictionaryRef, CFTypeRef);
using fn_create_delta = CFDictionaryRef (*)(CFDictionaryRef, CFDictionaryRef, CFTypeRef);
using fn_simple_get = int64_t (*)(CFDictionaryRef, int32_t);
using fn_str = CFStringRef (*)(CFDictionaryRef);
using fn_state_count = int32_t (*)(CFDictionaryRef);
using fn_state_name = CFStringRef (*)(CFDictionaryRef, int32_t);
using fn_state_res = int64_t (*)(CFDictionaryRef, int32_t);

struct Report {
  fn_copy_in_group copy_in_group = nullptr;
  fn_merge merge = nullptr;
  fn_create_sub create_sub = nullptr;
  fn_create_samples create_samples = nullptr;
  fn_create_delta create_delta = nullptr;
  fn_simple_get simple_get = nullptr;
  fn_str group = nullptr;
  fn_str subgroup = nullptr;
  fn_str name = nullptr;
  fn_str unit = nullptr;
  fn_state_count state_count = nullptr;
  fn_state_name state_name = nullptr;
  fn_state_res state_res = nullptr;
  CFDictionaryRef subscription = nullptr;
  CFMutableDictionaryRef subbed = nullptr;
};

struct ChannelAggregate {
  std::string group;
  std::string subgroup;
  std::string name;
  std::string unit;
  int64_t delta = 0;
  std::map<std::string, int64_t> states;
};

struct Window {
  double duration_ms = 0.0;
  int sample_count = 0;
  std::map<std::string, ChannelAggregate> channels;
  std::vector<std::pair<double, std::map<std::string, int64_t>>> intervals;
};

double now_ms() {
  struct timespec ts {};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<double>(ts.tv_sec) * 1000.0 + static_cast<double>(ts.tv_nsec) / 1e6;
}

std::string cf_to_string(CFStringRef value) {
  if (value == nullptr) return {};
  char buffer[512];
  buffer[0] = '\0';
  if (!CFStringGetCString(value, buffer, sizeof(buffer), kCFStringEncodingUTF8)) return {};
  return std::string(buffer);
}

std::string trim(std::string value) {
  auto is_space = [](unsigned char c) { return std::isspace(c) != 0; };
  while (!value.empty() && is_space(static_cast<unsigned char>(value.front()))) value.erase(value.begin());
  while (!value.empty() && is_space(static_cast<unsigned char>(value.back()))) value.pop_back();
  return value;
}

std::string sysctl_string(const char *name) {
  char buffer[256];
  size_t size = sizeof(buffer);
  if (::sysctlbyname(name, buffer, &size, nullptr, 0) != 0) return {};
  if (size > 0 && buffer[size - 1] == '\0') --size;
  return std::string(buffer, size);
}

bool contains_case_insensitive(const std::string &text, const std::string &needle) {
  if (needle.empty()) return true;
  std::string lower_text = text;
  std::string lower_needle = needle;
  for (char &c : lower_text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  for (char &c : lower_needle) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return lower_text.find(lower_needle) != std::string::npos;
}

bool selected_channel(const std::string &group, const std::string &subgroup, const std::string &name) {
  if (contains_case_insensitive(name, "TRIG") || contains_case_insensitive(name, "TRG")) return false;
  if (group == "AMC Stats") return true;
  if (group == "PMP0" || group == "PMP") {
    return contains_case_insensitive(name, "ANE") || contains_case_insensitive(subgroup, "ANE");
  }
  if (group.find("Interrupt Statistics") == 0) {
    return contains_case_insensitive(subgroup, "ane") || contains_case_insensitive(name, "ane");
  }
  return false;
}

std::string channel_key(const std::string &group, const std::string &subgroup,
                        const std::string &name) {
  return group + "|" + subgroup + "|" + name;
}

CFArrayRef channels_of(CFDictionaryRef dictionary) {
  if (dictionary == nullptr) return nullptr;
  CFTypeRef value = CFDictionaryGetValue(dictionary, CFSTR("IOReportChannels"));
  if (value == nullptr || CFGetTypeID(value) != CFArrayGetTypeID()) return nullptr;
  return static_cast<CFArrayRef>(value);
}

void accumulate_delta(Report &report, CFDictionaryRef previous, CFDictionaryRef current, Window &window,
                      bool record_intervals, double time_origin_ms = 0.0) {
  CFDictionaryRef delta = report.create_delta(previous, current, nullptr);
  CFArrayRef channels = channels_of(delta);
  if (channels == nullptr) {
    CFRelease(delta);
    return;
  }
  std::map<std::string, int64_t> interval_values;
  const CFIndex count = CFArrayGetCount(channels);
  for (CFIndex i = 0; i < count; ++i) {
    CFDictionaryRef channel = static_cast<CFDictionaryRef>(
        const_cast<void *>(CFArrayGetValueAtIndex(channels, i)));
    if (channel == nullptr || CFGetTypeID(channel) != CFDictionaryGetTypeID()) continue;
    std::string group = trim(cf_to_string(report.group(channel)));
    std::string subgroup = trim(cf_to_string(report.subgroup(channel)));
    std::string name = trim(cf_to_string(report.name(channel)));
    std::string unit = trim(cf_to_string(report.unit(channel)));
    if (!selected_channel(group, subgroup, name)) continue;
    int64_t total = 0;
    std::map<std::string, int64_t> state_values;
    const int32_t states = report.state_count(channel);
    if (states > 0) {
      for (int32_t s = 0; s < states; ++s) {
        const int64_t residency = report.state_res(channel, s);
        total += residency;
        std::string state_name = trim(cf_to_string(report.state_name(channel, s)));
        if (!state_name.empty()) state_values[state_name] += residency;
      }
    } else {
      total = report.simple_get(channel, 0);
    }
    if (total == 0) continue;
    const std::string key = channel_key(group, subgroup, name);
    ChannelAggregate &agg = window.channels[key];
    agg.group = group;
    agg.subgroup = subgroup;
    agg.name = name;
    agg.unit = unit;
    agg.delta += total;
    for (const auto &entry : state_values) agg.states[entry.first] += entry.second;
    if (record_intervals) interval_values[key] = total;
  }
  if (record_intervals && !interval_values.empty()) {
    window.intervals.emplace_back(std::max(0.0, now_ms() - time_origin_ms), std::move(interval_values));
  }
  CFRelease(delta);
}

CFDictionaryRef take_sample(Report &report) {
  CFDictionaryRef sample = report.create_samples(report.subscription, report.subbed, nullptr);
  return sample;
}

void json_escape(const std::string &input, std::string &out) {
  out.clear();
  out.reserve(input.size() + 8);
  for (const unsigned char c : input) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buffer[8];
          std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
          out += buffer;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
}

std::string json_string(const std::string &value) {
  std::string escaped;
  json_escape(value, escaped);
  return "\"" + escaped + "\"";
}

void write_window_json(std::ostream &out, const Window &window, bool include_intervals) {
  out << "{\n";
  out << "      \"duration_ms\": " << window.duration_ms << ",\n";
  out << "      \"sample_count\": " << window.sample_count << ",\n";
  out << "      \"channels\": [\n";
  bool first_channel = true;
  for (const auto &entry : window.channels) {
    const ChannelAggregate &channel = entry.second;
    if (!first_channel) out << ",\n";
    first_channel = false;
    out << "        {\"group\": " << json_string(channel.group)
        << ", \"subgroup\": " << json_string(channel.subgroup)
        << ", \"name\": " << json_string(channel.name)
        << ", \"unit\": " << json_string(channel.unit)
        << ", \"delta\": " << channel.delta;
    if (!channel.states.empty()) {
      out << ", \"states\": {";
      bool first_state = true;
      for (const auto &state : channel.states) {
        if (!first_state) out << ", ";
        first_state = false;
        out << json_string(state.first) << ": " << state.second;
      }
      out << "}";
    }
    out << "}";
  }
  out << "\n      ]";
  if (include_intervals) {
    out << ",\n      \"intervals\": [\n";
    bool first_interval = true;
    for (const auto &interval : window.intervals) {
      if (!first_interval) out << ",\n";
      first_interval = false;
      out << "        {\"t_ms\": " << interval.first << ", \"channels\": {";
      bool first_value = true;
      for (const auto &value : interval.second) {
        if (!first_value) out << ", ";
        first_value = false;
        out << json_string(value.first) << ": " << value.second;
      }
      out << "}}";
    }
    out << "\n      ]";
  }
  out << "\n    }";
}

}  // namespace

int main(int argc, char **argv) {
  int interval_ms = 50;
  int idle_ms = 300;
  std::string output_path;
  int command_index = -1;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--interval" && i + 1 < argc) {
      interval_ms = std::atoi(argv[++i]);
    } else if (arg == "--idle-ms" && i + 1 < argc) {
      idle_ms = std::atoi(argv[++i]);
    } else if (arg == "--output" && i + 1 < argc) {
      output_path = argv[++i];
    } else if (arg == "--") {
      command_index = i + 1;
      break;
    } else {
      std::fprintf(stderr, "ane_trace: unknown or incomplete option '%s'\n", arg.c_str());
      return 2;
    }
  }
  if (command_index < 0 || command_index >= argc) {
    std::fprintf(stderr,
                 "usage: ane_trace [--interval <ms>] [--idle-ms <ms>] [--output <json>] -- <command...>\n");
    return 2;
  }
  if (interval_ms <= 0 || interval_ms > 10000 || idle_ms < 0 || idle_ms > 10000) {
    std::fprintf(stderr, "ane_trace: interval must be 1..10000 ms and idle-ms 0..10000 ms\n");
    return 2;
  }

  Report report;
  void *handle = dlopen("/usr/lib/libIOReport.dylib", RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) handle = dlopen("libIOReport.dylib", RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    std::fprintf(stderr, "ane_trace: cannot dlopen libIOReport: %s\n", dlerror());
    return 1;
  }
  report.copy_in_group = reinterpret_cast<fn_copy_in_group>(dlsym(handle, "IOReportCopyChannelsInGroup"));
  report.merge = reinterpret_cast<fn_merge>(dlsym(handle, "IOReportMergeChannels"));
  report.create_sub = reinterpret_cast<fn_create_sub>(dlsym(handle, "IOReportCreateSubscription"));
  report.create_samples = reinterpret_cast<fn_create_samples>(dlsym(handle, "IOReportCreateSamples"));
  report.create_delta = reinterpret_cast<fn_create_delta>(dlsym(handle, "IOReportCreateSamplesDelta"));
  report.simple_get = reinterpret_cast<fn_simple_get>(dlsym(handle, "IOReportSimpleGetIntegerValue"));
  report.group = reinterpret_cast<fn_str>(dlsym(handle, "IOReportChannelGetGroup"));
  report.subgroup = reinterpret_cast<fn_str>(dlsym(handle, "IOReportChannelGetSubGroup"));
  report.name = reinterpret_cast<fn_str>(dlsym(handle, "IOReportChannelGetChannelName"));
  report.unit = reinterpret_cast<fn_str>(dlsym(handle, "IOReportChannelGetUnitLabel"));
  report.state_count = reinterpret_cast<fn_state_count>(dlsym(handle, "IOReportStateGetCount"));
  report.state_name = reinterpret_cast<fn_state_name>(dlsym(handle, "IOReportStateGetNameForIndex"));
  report.state_res = reinterpret_cast<fn_state_res>(dlsym(handle, "IOReportStateGetResidency"));
  if (!report.copy_in_group || !report.create_sub || !report.create_samples || !report.create_delta ||
      !report.simple_get || !report.group || !report.name || !report.unit || !report.state_count ||
      !report.state_name || !report.state_res) {
    std::fprintf(stderr, "ane_trace: required IOReport symbols are missing\n");
    return 1;
  }

  CFMutableDictionaryRef merged = nullptr;
  const char *groups[] = {"PMP0", "PMP", "Interrupt Statistics (by index)", "AMC Stats"};
  for (const char *group_name : groups) {
    CFStringRef group = CFStringCreateWithCString(nullptr, group_name, kCFStringEncodingUTF8);
    CFMutableDictionaryRef channels = report.copy_in_group(group, nullptr, 0, 0, 0);
    CFRelease(group);
    if (channels == nullptr) continue;
    if (merged == nullptr) {
      merged = channels;
    } else if (report.merge != nullptr) {
      report.merge(merged, channels, nullptr);
      CFRelease(channels);
    } else {
      CFRelease(channels);
    }
  }
  if (merged == nullptr) {
    std::fprintf(stderr, "ane_trace: no IOReport channels available\n");
    return 1;
  }
  report.subscription = report.create_sub(nullptr, merged, &report.subbed, 0, nullptr);
  if (report.subscription == nullptr) {
    std::fprintf(stderr, "ane_trace: IOReportCreateSubscription failed\n");
    return 1;
  }

  Window idle_window;
  if (idle_ms > 0) {
    CFDictionaryRef start = take_sample(report);
    const double start_ms = now_ms();
    usleep(static_cast<useconds_t>(idle_ms) * 1000);
    CFDictionaryRef end = take_sample(report);
    idle_window.duration_ms = now_ms() - start_ms;
    idle_window.sample_count = 1;
    if (start != nullptr && end != nullptr) {
      accumulate_delta(report, start, end, idle_window, false);
    }
    if (start != nullptr) CFRelease(start);
    if (end != nullptr) CFRelease(end);
  }

  const double spawn_ms = now_ms();
  const pid_t pid = ::fork();
  if (pid < 0) {
    std::perror("ane_trace: fork");
    return 1;
  }
  if (pid == 0) {
    std::vector<char *> child_argv;
    child_argv.reserve(static_cast<size_t>(argc - command_index) + 1);
    for (int i = command_index; i < argc; ++i) child_argv.push_back(argv[i]);
    child_argv.push_back(nullptr);
    ::execvp(child_argv[0], child_argv.data());
    ::_exit(127);
  }

  Window workload;
  CFDictionaryRef previous = take_sample(report);
  int status = 0;
  bool exited = false;
  for (;;) {
    const pid_t waited = ::waitpid(pid, &status, WNOHANG);
    if (waited == pid) {
      exited = true;
      break;
    }
    if (waited < 0 && errno != EINTR) break;
    usleep(static_cast<useconds_t>(interval_ms) * 1000);
    CFDictionaryRef current = take_sample(report);
    if (previous != nullptr && current != nullptr) {
      accumulate_delta(report, previous, current, workload, true, spawn_ms);
      workload.sample_count++;
    }
    if (current != nullptr) {
      if (previous != nullptr) CFRelease(previous);
      previous = current;
    }
  }
  CFDictionaryRef final_sample = take_sample(report);
  if (previous != nullptr && final_sample != nullptr) {
    accumulate_delta(report, previous, final_sample, workload, true, spawn_ms);
    workload.sample_count++;
  }
  if (previous != nullptr) CFRelease(previous);
  if (final_sample != nullptr) CFRelease(final_sample);
  workload.duration_ms = now_ms() - spawn_ms;
  if (!exited) {
    const pid_t waited = ::waitpid(pid, &status, 0);
    if (waited == pid) exited = true;
  }
  int child_exit = -1;
  if (exited) {
    if (WIFEXITED(status)) child_exit = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) child_exit = 128 + WTERMSIG(status);
  }

  std::ofstream out;
  if (!output_path.empty()) {
    out.open(output_path, std::ios::binary | std::ios::trunc);
    if (!out) {
      std::fprintf(stderr, "ane_trace: cannot open output '%s'\n", output_path.c_str());
      return 1;
    }
  }
  std::ostream &stream = output_path.empty() ? static_cast<std::ostream &>(std::cout) : out;

  stream << "{\n";
  stream << "  \"tool\": \"ane_trace\",\n";
  stream << "  \"version\": \"1.0\",\n";
  stream << "  \"instrument\": \"IOReport (dlopen /usr/lib/libIOReport.dylib, unprivileged)\",\n";
  stream << "  \"host\": {\"chip\": " << json_string(sysctl_string("machdep.cpu.brand_string"))
         << ", \"hw_model\": " << json_string(sysctl_string("hw.model"))
         << ", \"os_version\": " << json_string(sysctl_string("kern.osproductversion"))
         << ", \"os_build\": " << json_string(sysctl_string("kern.osversion")) << "},\n";
  stream << "  \"command\": [";
  for (int i = command_index; i < argc; ++i) {
    if (i > command_index) stream << ", ";
    stream << json_string(argv[i]);
  }
  stream << "],\n";
  stream << "  \"interval_ms\": " << interval_ms << ",\n";
  stream << "  \"idle_ms\": " << idle_ms << ",\n";
  stream << "  \"child_exit_code\": " << child_exit << ",\n";
  stream << "  \"idle_window\": ";
  write_window_json(stream, idle_window, false);
  stream << ",\n  \"workload_window\": ";
  write_window_json(stream, workload, true);
  stream << "\n}\n";
  stream.flush();
  if (!output_path.empty()) out.close();

  CFRelease(report.subscription);
  if (report.subbed != nullptr) CFRelease(report.subbed);
  CFRelease(merged);
  dlclose(handle);
  return child_exit == 0 ? 0 : 1;
}