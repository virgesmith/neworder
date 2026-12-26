
#include "Log.h"
#include "Module.h"

std::string std::to_string(char c) { return std::string(1, c); }

std::string std::to_string(const std::string& v) { return v; }

std::string std::to_string(const nb::object& o) {
  nb::str s(o);
  Py_ssize_t size = 0;
  if (const char* utf8 = PyUnicode_AsUTF8AndSize(s.ptr(), &size))
    return std::string(utf8, size);
  // not encodable as UTF-8 (e.g. a lone surrogate), but this is only ever used to build messages, so escape it
  PyErr_Clear();
  nb::bytes escaped = nb::borrow<nb::bytes>(s.attr("encode")("utf-8", "backslashreplace"));
  return std::string(escaped.c_str(), escaped.size());
}

namespace {

// Never released, as a static destructor would run after the interpreter has gone
nb::handle logger;

} // namespace

void no::init_log() { logger = nb::module_::import_("logging").attr("getLogger")("neworder.core").release(); }

bool no::log_enabled(LogLevel level) { return nb::cast<bool>(logger.attr("isEnabledFor")(static_cast<int>(level))); }

void no::log(const std::string& msg, LogLevel level) {
  // the message is an argument so that any % in it isn't interpreted
  logger.attr("log")(static_cast<int>(level), "%s", nb::str(msg.c_str(), msg.size()));
}

void no::warn(const std::string& msg) {
  if (PyErr_WarnEx(PyExc_RuntimeWarning, msg.c_str(), 1) == -1)
    throw nb::python_error();
}