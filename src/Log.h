
#pragma once

#include "NewOrder.h"

#include <concepts>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>
// #include <chrono>
#include <iomanip>

using namespace std::string_literals;

namespace std {
// forces char to be printed (rather than number)
std::string to_string(char c);

std::string to_string(const std::string& str);

std::string to_string(const nb::object& o);

template <typename T> std::string to_string(const std::vector<T>& v) {
  if (v.empty())
    return "[]";
  std::string result = "[" + std::to_string(v[0]);

  for (size_t i = 1; i < v.size(); ++i)
    result += ", " + std::to_string(v[i]);
  result += "]";

  return result;
}

} // namespace std

template <typename T> std::string operator%(const std::string& str_in, T value) {
  std::string str{str_in};
  size_t s = str.find("%%");
  if (s != std::string::npos) {
    str.replace(s, 2, std::to_string(value));
  }
  return str;
}

// need an rvalue ref version as might be a temporary
template <typename T> std::string operator%(std::string&& str, T value) {
  size_t s = str.find("%%");
  if (s != std::string::npos) {
    str.replace(s, 2, std::to_string(value));
  }
  return std::move(str);
}

// formatters
namespace format {

// format floating point to __x.yz
template <typename T> std::string decimal(T x, int pad, int places) {
  static_assert(std::is_floating_point<T>::value, "decimal formatting requires a floating-point type");
  std::ostringstream str;
  str.precision(places);
  str << std::fixed << std::setw(pad + places + 1) << x;
  return str.str();
}

// pad integral types
template <typename T> std::string pad(T x, int width, char padchar = ' ') {
  static_assert(std::is_integral<T>::value, "padding requires an integral type");
  std::ostringstream str;
  str << std::setfill(padchar) << std::setw(width) << x;
  return str.str();
}

// integral types in hex (zero padded, width implied from size of T, prefix is '0x' if specified)
template <typename T> std::string hex(T x, bool prefix = true) {
  static_assert(std::is_integral<T>::value, "hex formatting requires an integral type");
  constexpr int width = (sizeof(T) << 1); // e.g. 32bits=4bytes -> 8 chars

  std::ostringstream str;
  str << (prefix ? "0x" : "") << std::setfill('0') << std::setw(width) << std::hex << x;
  return str.str();
}

// boolean type as string "true" or "false"
inline std::string boolean(bool x) { return x ? "true" : "false"; }

} // namespace format

namespace no {

// The framework logs to the python logger "neworder.core". neworder/logging.py configures its output
void init_log();

// values must match python's logging module
enum class LogLevel { DEBUG = 10, INFO = 20 };

bool log_enabled(LogLevel level);

void log(const std::string& msg, LogLevel level = LogLevel::DEBUG);

// Only constructs the (DEBUG) message if it will be logged, for messages that are costly relative to a trivial step()
template <std::invocable F> void log(F&& make_msg) {
  if (log_enabled(LogLevel::DEBUG))
    log(std::string(make_msg()));
}

void warn(const std::string& msg);

} // namespace no
