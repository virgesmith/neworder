import io
import json
import logging
import re
import subprocess
import sys
import time
from collections.abc import Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import pytest

import neworder as no


def _logger(fmt: str | None = None, style: Literal["%", "{", "$"] = "{") -> tuple[logging.Logger, io.StringIO]:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(no.logging.Formatter(fmt, style=style))
    logger = logging.getLogger(f"test_logging.{id(stream)}")
    logger.handlers = [handler]
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    return logger, stream


def test_default_format() -> None:
    logger, stream = _logger()
    logger.info("hello")
    assert re.fullmatch(
        rf"\[py {no.mpi.RANK}/{no.mpi.SIZE}\({no.thread_id()}\)\] \d+\.\d{{3}}s INFO hello\n",
        stream.getvalue(),
    )


def test_custom_ctx() -> None:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(no.logging.Formatter("[{ctx}] {message}", ctx="model"))
    logger = logging.getLogger("test_logging.ctx")
    logger.handlers = [handler]
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.info("hello")
    assert stream.getvalue() == "[model] hello\n"


def test_custom_format() -> None:
    logger, stream = _logger("{rank}|{size}|{thread_id}|{levelname}|{name}|{message}")
    logger.warning("careful")
    fields = stream.getvalue().strip().split("|")
    assert fields[:3] == [str(no.mpi.RANK), str(no.mpi.SIZE), str(no.thread_id())]
    assert fields[3] == "WARNING"
    assert fields[5] == "careful"


def test_percent_style() -> None:
    logger, stream = _logger("%(rank)d/%(size)d(%(thread_id)d) %(message)s", style="%")
    logger.debug("old school")
    assert stream.getvalue() == f"{no.mpi.RANK}/{no.mpi.SIZE}({no.thread_id()}) old school\n"


def test_elapsed() -> None:
    logger, stream = _logger("{elapsed:.6f}")
    logger.info("first")
    time.sleep(0.01)
    logger.info("second")
    first, second = (float(line) for line in stream.getvalue().splitlines())
    assert 0.0 < first < second
    assert second - first >= 0.01


def test_record_attributes() -> None:
    formatter = no.logging.Formatter()
    record = logging.LogRecord("test", logging.INFO, __file__, 0, "msg", None, None)
    formatter.format(record)
    assert record.__dict__["ctx"] == "py"
    assert record.__dict__["rank"] == no.mpi.RANK
    assert record.__dict__["size"] == no.mpi.SIZE
    assert record.__dict__["thread_id"] == no.thread_id()
    assert record.__dict__["elapsed"] == record.relativeCreated / 1000.0


def test_subclass_can_use_context() -> None:
    # the JSON example in docs/tips.md relies on format() setting these on the record
    class JsonFormatter(no.logging.Formatter):
        def format(self, record: logging.LogRecord) -> str:
            super().format(record)
            return json.dumps({f: getattr(record, f) for f in ("ctx", "rank", "size", "thread_id", "message")})

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("neworder.model")
    logger.addHandler(handler)
    try:
        no.log('say "hello"')
    finally:
        logger.removeHandler(handler)
    assert json.loads(stream.getvalue()) == {
        "ctx": "py",
        "rank": no.mpi.RANK,
        "size": no.mpi.SIZE,
        "thread_id": no.thread_id(),
        "message": 'say "hello"',
    }


def test_thread_id_is_emitting_thread() -> None:
    logger, stream = _logger("{thread_id}")

    def log_and_get_id(_: int) -> int:
        logger.info("from thread")
        return no.thread_id()

    with ThreadPoolExecutor(max_workers=2) as executor:
        emitting_ids = list(executor.map(log_and_get_id, range(4)))

    # log lines appear in completion order, which need not match the order of the returned ids
    logged_ids = [int(line) for line in stream.getvalue().splitlines()]
    assert sorted(logged_ids) == sorted(emitting_ids)
    assert no.thread_id() not in logged_ids


@contextmanager
def _unconfigured_logging() -> Generator[None]:
    """
    Hides pytest's log capture, which would otherwise count as the application having configured logging. Not a fixture,
    as pytest adds its handlers after fixtures are set up
    """
    root = logging.getLogger()
    handlers = root.handlers
    root.handlers = []
    try:
        yield
    finally:
        root.handlers = handlers


class _Model(no.Model):
    def __init__(self) -> None:
        super().__init__(no.timeline.linear(0, end=2))

    def step(self) -> None:
        no.log("100% stepping")


@pytest.fixture
def _restore_level() -> Iterator[None]:
    logger = logging.getLogger("neworder.core")
    level = logger.level
    yield
    logger.setLevel(level)


@pytest.mark.usefixtures("_restore_level")
@_unconfigured_logging()
def test_console_output(capsys: pytest.CaptureFixture[str]) -> None:
    context = f"{no.mpi.RANK}/{no.mpi.SIZE}({no.thread_id()})"

    def output() -> list[str]:
        lines = capsys.readouterr().out.split("\n")
        assert lines.pop() == ""
        return [re.sub(r"\] \d+\.\d{3}s ", "] <elapsed> ", line) for line in lines]

    no.log("a", 1, [2], "50%s")
    no.log("a\x00b")
    assert output() == [f"[py {context}] <elapsed> INFO a 1 [2] 50%s", f"[py {context}] <elapsed> INFO a\x00b"]

    def run_output() -> list[str]:
        assert _Model().run()
        return [re.sub(r"exec time=.*", "exec time=<time>", line) for line in output()]

    # only the start and end of the run are logged by the framework by default
    default = [
        f"[no {context}] <elapsed> INFO starting _Model model run",
        f"[py {context}] <elapsed> INFO 100% stepping",
        f"[py {context}] <elapsed> INFO 100% stepping",
        f"[no {context}] <elapsed> INFO _Model COMPLETED exec time=<time>",
    ]
    assert run_output() == default

    no.verbose()
    lines = run_output()
    assert f"[no {context}] <elapsed> DEBUG _Model.modify()" in lines
    assert [line for line in lines if " DEBUG " not in line] == default

    no.verbose(False)
    assert run_output() == default


@_unconfigured_logging()
def test_unencodable_message(capsys: pytest.CaptureFixture[str]) -> None:
    # a message that can't be displayed is reported, but doesn't stop the model
    no.log("x\udc80y")
    captured = capsys.readouterr()
    assert "UnicodeEncodeError" in captured.err
    no.log("ok")
    assert capsys.readouterr().out.endswith("INFO ok\n")


@pytest.mark.parametrize("name", ["", "neworder", "neworder.model"])
@_unconfigured_logging()
def test_configured_handler_replaces_console(name: str, capsys: pytest.CaptureFixture[str]) -> None:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(no.logging.Formatter("{ctx} {levelname} {message}"))
    logger = logging.getLogger(name)
    logger.addHandler(handler)
    try:
        no.log("hello")
    finally:
        logger.removeHandler(handler)
    assert stream.getvalue() == "py INFO hello\n"
    assert capsys.readouterr().out == ""
    no.log("back to the console")
    assert "back to the console" in capsys.readouterr().out


@_unconfigured_logging()
def test_default_format_with_basic_config(tmp_path: Path) -> None:
    file = tmp_path / "model.log"
    stream = io.StringIO()
    handlers: list[logging.Handler] = [logging.StreamHandler(stream), logging.FileHandler(file)]
    logging.basicConfig(handlers=handlers)
    no.log("hello")
    # other loggers' output is unaffected
    logging.getLogger("other").warning("careful")
    logging.getLogger("neworder_other").warning("not ours")
    handlers[1].close()
    context = re.escape(f"[py {no.mpi.RANK}/{no.mpi.SIZE}({no.thread_id()})]")
    expected = rf"{context} \d+\.\d{{3}}s INFO hello\nWARNING:other:careful\nWARNING:neworder_other:not ours\n"
    assert re.fullmatch(expected, stream.getvalue())
    assert file.read_text() == stream.getvalue()


@pytest.mark.parametrize("name", ["", "neworder", "neworder.model"])
@_unconfigured_logging()
def test_default_format_without_formatter(name: str) -> None:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    logger = logging.getLogger(name)
    logger.addHandler(handler)
    try:
        no.log("hello")
    finally:
        logger.removeHandler(handler)
    assert re.fullmatch(r"\[py .*\] \d+\.\d{3}s INFO hello\n", stream.getvalue())


@_unconfigured_logging()
def test_default_format_for_other_child_logger() -> None:
    stream = io.StringIO()
    logging.basicConfig(stream=stream)
    # first message, so the format can't have been set by one from neworder itself
    logging.getLogger("neworder.people").info("hello")
    assert re.fullmatch(r"\[py .*\] \d+\.\d{3}s INFO hello\n", stream.getvalue())


@pytest.mark.usefixtures("_restore_level")
@_unconfigured_logging()
def test_framework_messages_can_be_hidden(capsys: pytest.CaptureFixture[str]) -> None:
    logging.getLogger("neworder.core").setLevel(logging.WARNING)
    assert _Model().run()
    out = capsys.readouterr().out
    assert "[no " not in out
    assert out.count("100% stepping") == 2


@_unconfigured_logging()
def test_chosen_format_is_kept() -> None:
    stream = io.StringIO()
    logging.basicConfig(stream=stream, format="%(levelname)s|%(message)s")
    no.log("hello")
    assert stream.getvalue() == "INFO|hello\n"


@_unconfigured_logging()
def test_null_handler_keeps_console(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(logging.getLogger("neworder.model"), "handlers", [logging.NullHandler()])
    no.log("hello")
    assert "hello" in capsys.readouterr().out


def test_log_level(caplog: pytest.LogCaptureFixture) -> None:
    no.log("default")
    no.log("careful", level=logging.WARNING)
    no.log("hidden", level=logging.DEBUG)
    assert caplog.record_tuples == [
        ("neworder.model", logging.INFO, "default"),
        ("neworder.model", logging.WARNING, "careful"),
    ]
    # attributed to the caller, not neworder.log
    assert {r.funcName for r in caplog.records} == {"test_log_level"}


def test_framework_records(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG, logger="neworder.core"):
        assert _Model().run()
    framework = [r for r in caplog.records if r.name == "neworder.core"]
    assert framework[0].levelno == framework[-1].levelno == logging.INFO
    assert {r.levelno for r in framework[1:-1]} == {logging.DEBUG}
    messages = [r.getMessage() for r in framework]
    assert messages[0] == "starting _Model model run"
    assert "Timestep(index=1, start=0, end=1, dt=1.0) _Model.step()" in messages
    assert messages[-1].startswith("_Model COMPLETED exec time=")
    assert no.logging.Formatter("{ctx}").format(framework[0]) == "no"


# permanent: the subprocess would inherit this process's MPI rank, and initialising MPI with it corrupts the parent's
# communications (seen as a segfault in OpenMPI)
@pytest.mark.skipif(no.mpi.SIZE > 1, reason="can't start an MPI process from within an MPI process")
def test_level_set_before_import() -> None:
    script = """
import logging
logging.getLogger("neworder").setLevel(logging.WARNING)
import neworder
neworder.log("hidden")
neworder.log("shown", level=logging.WARNING)
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert "hidden" not in result.stdout
    assert "shown" in result.stdout
