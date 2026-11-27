"""Layer 5: Structured Logging (Console + Timing + JSON + PII Masking).

Configures Python's built-in ``logging`` with ``python-json-logger`` for
machine-readable JSON file logs, human-readable console logs, automatic
context injection (``agent_id``, ``run_id``, ``stage``), a ``@timer``
decorator for profiling ``execution_time_ms``, PII masking, and structured
unhandled exception capturing.
"""

from __future__ import annotations

import contextvars
import functools
import logging
import os
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, TypeVar

from .security import mask_pii_text, mask_pii_value

try:
    from pythonjsonlogger.json import JsonFormatter as _BaseJsonFormatter
except ImportError:  # pragma: no cover - compatibility for python-json-logger < 3
    from pythonjsonlogger import jsonlogger as _jsonlogger

    _BaseJsonFormatter = _jsonlogger.JsonFormatter

F = TypeVar("F", bound=Callable[..., Any])

_AGENT_ID_VAR: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "layer5_agent_id", default=None
)
_RUN_ID_VAR: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "layer5_run_id", default=None
)
_STAGE_VAR: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "layer5_stage", default=None
)


def set_agent_context(
    agent_id: str | None = None,
    run_id: str | None = None,
    stage: str | None = None,
) -> tuple[
    contextvars.Token[str | None],
    contextvars.Token[str | None],
    contextvars.Token[str | None],
]:
    """Bind agent, run, and stage context for subsequent log records."""
    return (
        _AGENT_ID_VAR.set(agent_id),
        _RUN_ID_VAR.set(run_id),
        _STAGE_VAR.set(stage),
    )


def reset_agent_context(
    tokens: tuple[
        contextvars.Token[str | None],
        contextvars.Token[str | None],
        contextvars.Token[str | None],
    ],
) -> None:
    """Restore previous context tokens."""
    t_agent, t_run, t_stage = tokens
    _AGENT_ID_VAR.reset(t_agent)
    _RUN_ID_VAR.reset(t_run)
    _STAGE_VAR.reset(t_stage)


@contextmanager
def agent_context(
    agent_id: str | None = None,
    run_id: str | None = None,
    stage: str | None = None,
) -> Iterator[None]:
    """Context manager that attaches agent_id / run_id / stage to logs inside its scope."""
    tokens = set_agent_context(
        agent_id=agent_id if agent_id is not None else _AGENT_ID_VAR.get(),
        run_id=run_id if run_id is not None else _RUN_ID_VAR.get(),
        stage=stage if stage is not None else _STAGE_VAR.get(),
    )
    try:
        yield
    finally:
        reset_agent_context(tokens)


class ContextAndMaskingFilter(logging.Filter):
    """Injects standard fields, agent context, and masks PII in log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = mask_pii_text(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = mask_pii_value(record.args)
            elif isinstance(record.args, tuple):
                record.args = tuple(mask_pii_value(a) for a in record.args)

        if not hasattr(record, "execution_time_ms"):
            record.execution_time_ms = None
        if not hasattr(record, "agent_id"):
            record.agent_id = _AGENT_ID_VAR.get()
        if not hasattr(record, "run_id"):
            record.run_id = _RUN_ID_VAR.get()
        if not hasattr(record, "stage"):
            record.stage = _STAGE_VAR.get()
        return True


class Layer5JsonFormatter(_BaseJsonFormatter):
    """JSON log formatter enforcing standard Layer 5 telemetry fields."""

    def add_fields(
        self,
        log_record: dict[str, Any],
        record: logging.LogRecord,
        message_dict: dict[str, Any],
    ) -> None:
        super().add_fields(log_record, record, message_dict)
        log_record["timestamp"] = datetime.fromtimestamp(
            record.created, tz=timezone.utc
        ).isoformat()
        log_record["level"] = record.levelname
        log_record["module_name"] = record.module
        log_record["logger_name"] = record.name
        log_record["message"] = record.getMessage()
        log_record["execution_time_ms"] = getattr(record, "execution_time_ms", None)

        for ctx_key in ("agent_id", "run_id", "stage"):
            val = getattr(record, ctx_key, None)
            if val is not None:
                log_record[ctx_key] = val

        if record.exc_info:
            log_record["exception_type"] = record.exc_info[0].__name__ if record.exc_info[0] else None
            log_record["stack_trace"] = mask_pii_text(
                "".join(traceback.format_exception(*record.exc_info))
            )


def configure_logger(
    name: str = "layer5_versioning",
    log_file: str | os.PathLike[str] | None = "logs/layer5.jsonl",
    level: int = logging.INFO,
    console: bool = True,
    json_console: bool = False,
    propagate: bool = False,
) -> logging.Logger:
    """Configure a structured logger with JSON file output and console output."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = propagate

    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)

    context_filter = ContextAndMaskingFilter()
    json_formatter = Layer5JsonFormatter(
        "%(timestamp)s %(level)s %(module_name)s %(message)s %(execution_time_ms)s"
    )

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(json_formatter)
        file_handler.addFilter(context_filter)
        logger.addHandler(file_handler)

    if console:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setLevel(level)
        if json_console:
            stream_handler.setFormatter(json_formatter)
        else:
            stream_handler.setFormatter(
                logging.Formatter(
                    "[%(asctime)s] %(levelname)s [%(module)s] "
                    "(agent=%(agent_id)s, time_ms=%(execution_time_ms)s) %(message)s"
                )
            )
        stream_handler.addFilter(context_filter)
        logger.addHandler(stream_handler)

    return logger


def get_logger(name: str = "layer5_versioning") -> logging.Logger:
    """Return an existing structured logger or configure a default one."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        return configure_logger(name=name, log_file=None, console=True)
    return logger


@contextmanager
def timed_block(
    operation_name: str,
    logger: logging.Logger | None = None,
    level: int = logging.INFO,
    extra: dict[str, Any] | None = None,
) -> Iterator[dict[str, float]]:
    """Context manager that times a code block and emits a structured log."""
    active_logger = logger or get_logger()
    metrics: dict[str, float] = {}
    start = time.perf_counter()
    try:
        yield metrics
    except Exception:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
        metrics["execution_time_ms"] = elapsed_ms
        payload = {"execution_time_ms": elapsed_ms, "operation": operation_name}
        if extra:
            payload.update(mask_pii_value(extra))
        active_logger.exception(
            "Operation '%s' failed after %.3f ms",
            operation_name,
            elapsed_ms,
            extra=payload,
        )
        raise
    else:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
        metrics["execution_time_ms"] = elapsed_ms
        payload = {"execution_time_ms": elapsed_ms, "operation": operation_name}
        if extra:
            payload.update(mask_pii_value(extra))
        active_logger.log(
            level,
            "Operation '%s' completed in %.3f ms",
            operation_name,
            elapsed_ms,
            extra=payload,
        )


def timer(
    func: F | None = None,
    *,
    logger: logging.Logger | None = None,
    operation_name: str | None = None,
    level: int = logging.INFO,
) -> Any:
    """Decorator that measures execution time in ms and logs it structurally."""

    def _decorator(inner: F) -> F:
        op_name = operation_name or inner.__qualname__

        @functools.wraps(inner)
        def _wrapper(*args: Any, **kwargs: Any) -> Any:
            active_logger = logger or get_logger()
            with timed_block(op_name, logger=active_logger, level=level):
                return inner(*args, **kwargs)

        return _wrapper  # type: ignore[return-value]

    if func is not None:
        return _decorator(func)
    return _decorator


def log_unhandled_exception(
    logger: logging.Logger,
    exc_type: type[BaseException],
    exc_value: BaseException,
    exc_tb: Any,
) -> None:
    """Log an uncaught exception with full stack trace in structured JSON format."""
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_tb)
        return
    logger.critical(
        "Unhandled exception: %s",
        mask_pii_text(str(exc_value)),
        exc_info=(exc_type, exc_value, exc_tb),
        extra={"execution_time_ms": None},
    )


def install_exception_hook(logger: logging.Logger | None = None) -> None:
    """Install a global sys.excepthook that routes uncaught errors to structured JSON logs."""
    active_logger = logger or get_logger()

    def _hook(exc_type: type[BaseException], exc_value: BaseException, exc_tb: Any) -> None:
        log_unhandled_exception(active_logger, exc_type, exc_value, exc_tb)

    sys.excepthook = _hook
