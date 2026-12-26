"""
Integration with the standard library `logging` module.

Messages from the framework go to the `"neworder.core"` logger, at `INFO` level for the start and end of a run and `DEBUG`
for everything else. Messages from `neworder.log` go to `"neworder.model"`, by default at `INFO` level. Unless the
application configures its own handlers, both are printed to stdout. If it does, but without choosing a format, both are
formatted by `Formatter`.
"""

import logging
from collections.abc import Iterator
from typing import Any, Literal

from _neworder_core import mpi, thread_id  # ty:ignore[import-not-found]

__all__ = ["DEFAULT_FORMAT", "Formatter", "log", "verbose"]

DEFAULT_FORMAT = "[{ctx} {rank}/{size}({thread_id})] {elapsed:.3f}s {levelname} {message}"
"""The default format of `Formatter`"""


class Formatter(logging.Formatter):
    """
    A `logging.Formatter` that makes the neworder execution context available to the format string:

    - `ctx`: the source of the message: `no` for messages from the framework itself, otherwise the `ctx` argument, which
      defaults to `"py"`
    - `rank`: the MPI process rank (0 in serial mode)
    - `size`: the number of MPI processes (1 in serial mode)
    - `thread_id`: the native id of the thread emitting the record, as reported by `neworder.thread_id()`
    - `elapsed`: seconds elapsed since the `logging` module was loaded (around process start), as a float

    It works for records from any logger. Defaults to `DEFAULT_FORMAT` and `{`-style formatting, giving output like

    ```
    [py 0/2(1616879)] 12.345s INFO model initialised
    ```

    Any format string referring to the above fields can be supplied instead, e.g.

    ```python
    handler.setFormatter(neworder.logging.Formatter("{rank}/{size}: {message}"))
    ```

    A different `ctx` marker can be supplied to distinguish, say, one handler or subsystem from another.

    Use `asctime` in place of `elapsed` for a wall-clock timestamp.

    Note that `thread_id` is resolved when the record is *formatted*, so it identifies the emitting thread only
    if the handler formats in that thread (i.e. anything other than a `QueueHandler`/`QueueListener` setup).
    `elapsed` is resolved when the record is *created*, so is unaffected.
    """

    def __init__(
        self,
        fmt: str | None = None,
        datefmt: str | None = None,
        style: Literal["%", "{", "$"] = "{",
        *,
        ctx: str = "py",
        **kwargs: Any,
    ) -> None:
        super().__init__(fmt if fmt is not None else DEFAULT_FORMAT, datefmt, style, **kwargs)
        self.ctx = ctx
        # rank and size are fixed for the lifetime of the process, so are resolved once here
        self.rank = mpi.RANK
        self.size = mpi.SIZE

    def format(self, record: logging.LogRecord) -> str:
        record.ctx = "no" if record.name == _framework_logger.name else self.ctx
        record.rank = self.rank
        record.size = self.size
        record.thread_id = thread_id()
        # relativeCreated is milliseconds since the logging module was initialised, at record creation time
        record.elapsed = record.relativeCreated / 1000.0
        return super().format(record)


def _receiving_handlers(record: logging.LogRecord) -> Iterator[logging.Handler]:
    logger: logging.Logger | None = logging.getLogger(record.name)
    while logger:
        yield from logger.handlers
        logger = logger.parent if logger.propagate else None


class _FallbackFormatter(logging.Formatter):
    """Formats records from neworder's loggers with `Formatter`, and leaves any others to the original formatter"""

    def __init__(self, original: logging.Formatter | None) -> None:
        super().__init__()
        self.original = original or logging.Formatter()
        self.neworder = Formatter()

    def format(self, record: logging.LogRecord) -> str:
        is_neworder = record.name == _parent_logger.name or record.name.startswith(f"{_parent_logger.name}.")
        return (self.neworder if is_neworder else self.original).format(record)


def _has_stock_formatter(handler: logging.Handler) -> bool:
    formatter = handler.formatter
    # logging.basicConfig explicitly sets a formatter with BASIC_FORMAT if it isn't given a format
    return formatter is None or (
        type(formatter) is logging.Formatter and formatter._fmt == logging.BASIC_FORMAT and formatter.datefmt is None
    )


def _set_fallback_formatters(record: logging.LogRecord) -> bool:
    """
    A logger filter, as these run before any handler sees the record. Checks on every record since handlers can be added
    at any time. Restricted to stream (and file) handlers, as others may process the message further, e.g. QueueHandler
    """
    for handler in _receiving_handlers(record):
        if isinstance(handler, logging.StreamHandler) and _has_stock_formatter(handler):
            handler.setFormatter(_FallbackFormatter(handler.formatter))
    return True


class _ConsoleHandler(logging.Handler):
    """
    Prints to stdout, but only if no other handler will receive the record. Like `logging.lastResort`, this gives
    visible output without configuration, and no duplicates with it
    """

    def emit(self, record: logging.LogRecord) -> None:
        # logger filters aren't inherited, so this covers any others below "neworder". It runs before the root's handlers
        _set_fallback_formatters(record)
        if any(h is not self and not isinstance(h, logging.NullHandler) for h in _receiving_handlers(record)):
            return
        try:
            # a single write, so that lines from different processes are less likely to be interleaved
            print(self.format(record) + "\n", end="", flush=True)
        except Exception:
            self.handleError(record)


# has the handler and default level for all the loggers below it
_parent_logger = logging.getLogger("neworder")
# the C++ code logs to this, see Log.cpp
_framework_logger = logging.getLogger("neworder.core")
_model_logger = logging.getLogger("neworder.model")

_console_handler = _ConsoleHandler()
_console_handler.setFormatter(Formatter(DEFAULT_FORMAT))
_parent_logger.addHandler(_console_handler)
_framework_logger.addFilter(_set_fallback_formatters)
_model_logger.addFilter(_set_fallback_formatters)
# respect a level set before neworder was imported
if _parent_logger.level == logging.NOTSET:
    _parent_logger.setLevel(logging.INFO)


def log(*args: Any, level: int = logging.INFO) -> None:
    """
    Logs *args, separated by spaces, to the `"neworder.model"` logger. Unless logging has been configured otherwise,
    the message is printed to the console, annotated with process/thread information
    """
    if _model_logger.isEnabledFor(level):
        # stacklevel attributes the record to the caller. The message is an argument so that it's never interpolated
        _model_logger.log(level, "%s", " ".join(str(arg) for arg in args), stacklevel=2)


def verbose(verbose: bool = True) -> None:
    """
    Toggles detailed runtime logs from the framework, by setting the level of the `"neworder.core"` logger to `DEBUG`, or
    back to that of its parent, `"neworder"`, which is `INFO` by default
    """
    _framework_logger.setLevel(logging.DEBUG if verbose else logging.NOTSET)
