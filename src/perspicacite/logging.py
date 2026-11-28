"""Structured logging setup.

Every log line goes through ``credentials.redact()``: a stdlib
:class:`RedactingFilter` on the root logger, its handlers, the HTTP client
loggers (httpx logs each request URL, query string included) and the
loggers that own their handlers (uvicorn, FastMCP), plus structlog
processors that redact event keys and values and the rendered line.
``uvicorn.run`` replaces uvicorn's handlers, so it takes
:func:`uvicorn_log_config` as its ``log_config``.
"""

import contextlib
import logging
import sys
from typing import Any

from perspicacite.config.credentials import MASK, redact, secret_scope
from perspicacite.config.schema import LoggingConfig


class DummyLogger:
    """Dummy logger for when structlog is not available."""

    def debug(self, msg: str, **kwargs: Any) -> None:
        pass

    def info(self, msg: str, **kwargs: Any) -> None:
        print(f"INFO: {msg}", file=sys.stderr)

    def warning(self, msg: str, **kwargs: Any) -> None:
        print(f"WARNING: {msg}", file=sys.stderr)

    def error(self, msg: str, **kwargs: Any) -> None:
        print(f"ERROR: {msg}", file=sys.stderr)


try:
    import structlog

    STRUCTLOG_AVAILABLE = True
except ImportError:
    STRUCTLOG_AVAILABLE = False

# Loggers that write request URLs (with their query strings) or exception
# text carrying them. Records from their children propagate to the root
# handlers, which carry the filter too.
REDACTED_LOGGERS = ("httpx", "httpcore", "urllib3", "requests")

# Loggers that own their handlers and do not propagate to the root, so the
# root filter never sees their records: uvicorn's (dictConfig'd by
# ``uvicorn.run``; see :func:`uvicorn_log_config`) and FastMCP's (configured
# when ``fastmcp`` is imported). :func:`install_redaction_filter` attaches
# the filter to each, to its existing child loggers and to their handlers.
SELF_HANDLED_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access", "fastmcp")

# Event-dict keys a renderer interprets rather than prints as a value.
_RENDERER_KEYS = frozenset({"exc_info", "stack_info"})

_SAFE_SCALARS = (bool, int, float, type(None))


def _redact_key(key: Any) -> Any:
    """``redact()`` applied to a mapping key; numbers and ``None`` stay as they are."""
    if isinstance(key, str):
        return redact(key)
    if isinstance(key, _SAFE_SCALARS):
        return key
    return redact(str(key))


def _redact_value(value: Any) -> Any:
    """A redacted copy of a log value.

    ``str`` values go through ``redact()``; dicts (keys too), lists and
    tuples are walked. Numbers, booleans and ``None`` stay as they are.
    Anything else (an exception, ``httpx.URL``, ``bytes``, a set, a
    ``Path``, any object whose repr a renderer would print) becomes
    ``redact(str(value))``; an exception keeps its type name in front.
    """
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, _SAFE_SCALARS):
        return value
    if isinstance(value, dict):
        return {_redact_key(k): _redact_value(v) for k, v in value.items()}
    if type(value) in (list, tuple):  # not namedtuples or other subclasses
        return type(value)(_redact_value(v) for v in value)
    if isinstance(value, bytes | bytearray):
        return redact(bytes(value).decode("utf-8", errors="replace"))
    if isinstance(value, BaseException):
        return redact(f"{type(value).__name__}: {value}")
    return redact(str(value))


# structlog's own event-dict entries: the record and logger objects
# ProcessorFormatter adds. Every other key, ``_``-prefixed ones included,
# is user data and is redacted.
_STRUCTLOG_INTERNAL_KEYS = frozenset({"_record", "_from_structlog", "_logger", "_name"})


def _redact_exc_info(value: Any) -> Any:
    """``exc_info`` with its exception replaced by a redacted stand-in.

    ``True``/``False``/``None`` pass through (the renderer resolves them
    later, and its rendered text is redacted by :func:`_redact_rendered`).
    An exception object, or the exception in an ``(type, exc, tb)`` tuple,
    becomes :func:`_redacted_exception`: a plain stdlib formatter prints
    the event dict with ``str()``, and so the exception's repr.
    """
    if isinstance(value, BaseException):
        return _redacted_exception(value, {})
    if isinstance(value, tuple) and len(value) == 3 and isinstance(value[1], BaseException):
        proxy = _redacted_exception(value[1], {})
        return (type(proxy), proxy, value[2])
    return value


def _redact_event_mapping(event: dict[Any, Any]) -> dict[Any, Any]:
    """Redact a structlog event dict: keys and values.

    structlog internals (:data:`_STRUCTLOG_INTERNAL_KEYS`) pass through.
    ``exc_info`` keeps its form but an exception in it is replaced by a
    redacted stand-in; a ``stack_info`` string is redacted. A rendered
    traceback is redacted again by :func:`_redact_rendered`.
    """
    out: dict[Any, Any] = {}
    for key, value in event.items():
        if key in _STRUCTLOG_INTERNAL_KEYS:
            out[key] = value
            continue
        if key in _RENDERER_KEYS:
            try:
                if key == "exc_info":
                    out[key] = _redact_exc_info(value)
                else:
                    out[key] = redact(value) if isinstance(value, str) else value
            except Exception:
                out[key] = MASK
            continue
        # Never break a log call over redaction: a key or value whose str()
        # raises is masked whole.
        try:
            new_key = _redact_key(key)
        except Exception:
            new_key = MASK
        try:
            new_value = _redact_value(value)
        except Exception:
            new_value = MASK
        out[new_key] = new_value
    return out


def _redacted_exception(exc: BaseException, seen: dict[int, BaseException]) -> BaseException:
    """A stand-in for ``exc`` whose text is redacted, chain and traceback kept.

    Renderers that read the exception object itself (Rich tracebacks in
    FastMCP's handlers, structlog's ConsoleRenderer) print ``str(exc)`` of
    every link in the ``__cause__`` / ``__context__`` chain. The stand-in
    carries the original class name, so the rendered traceback still names
    the real error type.
    """
    if id(exc) in seen:
        return seen[id(exc)]
    cls = type(exc)
    proxy_cls = type(cls.__name__, (Exception,), {"__module__": cls.__module__})
    proxy_cls.__qualname__ = cls.__qualname__
    try:
        text = str(exc)
    except Exception:
        text = ""
    proxy = proxy_cls(redact(text))
    seen[id(exc)] = proxy
    proxy.__traceback__ = exc.__traceback__
    if exc.__cause__ is not None:
        proxy.__cause__ = _redacted_exception(exc.__cause__, seen)
    if exc.__context__ is not None:
        proxy.__context__ = _redacted_exception(exc.__context__, seen)
    proxy.__suppress_context__ = exc.__suppress_context__
    return proxy


def _redact_args(record: logging.LogRecord) -> bool:
    """Redact ``record.msg`` and each of a tuple of ``record.args`` in place.

    Keeps the args tuple when that is enough to clean the message, so a
    formatter that unpacks ``record.args`` (uvicorn's ``AccessFormatter``)
    still works. Returns False, leaving the record unchanged, when it is not.
    """
    if not isinstance(record.args, tuple) or not isinstance(record.msg, str):
        return False
    new_args = []
    for arg in record.args:
        if isinstance(arg, str):
            new_args.append(redact(arg))
        elif isinstance(arg, _SAFE_SCALARS):
            new_args.append(arg)
        else:
            text = str(arg)
            new_args.append(arg if redact(text) == text else redact(text))
    new_msg = redact(record.msg)
    try:
        message = new_msg % tuple(new_args) if new_args else new_msg
    except Exception:
        return False
    if redact(message) != message:
        return False
    record.msg = new_msg
    record.args = tuple(new_args)
    return True


class RedactingFilter(logging.Filter):
    """Run ``credentials.redact()`` over each record before any handler sees it.

    Covers the formatted message and its args (stdlib and third-party
    records: httpx, urllib3, uvicorn, FastMCP, SciLEx's root-level
    ``logging.error``), the keys and values of a structlog event dict
    (exceptions, URLs, bytes and other objects included), and exception
    text, both the formatted ``exc_text`` and the exception objects a Rich
    or structlog renderer reads. Never drops a record.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            with secret_scope():
                self._redact_record(record)
        except Exception:
            pass  # a log filter must never raise or drop a record
        return True

    @staticmethod
    def _redact_record(record: logging.LogRecord) -> None:
        if isinstance(record.msg, dict):
            # structlog record (wrap_for_formatter): keep the event dict.
            record.msg = _redact_event_mapping(record.msg)
        else:
            message = record.getMessage()
            redacted = redact(message)
            if redacted != message and not _redact_args(record):
                record.msg = redacted
                record.args = None
        if record.exc_info and record.exc_info[1] is not None:
            if not record.exc_text:
                record.exc_text = logging.Formatter().formatException(record.exc_info)
            redacted_text = redact(record.exc_text)
            if redacted_text != record.exc_text:
                record.exc_text = redacted_text
                exc_type, exc, tb = record.exc_info
                record.exc_info = (exc_type, _redacted_exception(exc, {}), tb)
        elif record.exc_text:
            record.exc_text = redact(record.exc_text)
        if record.stack_info:
            record.stack_info = redact(record.stack_info)


_REDACTION_FILTER = RedactingFilter()


def _attach(target: logging.Logger | logging.Handler | None) -> None:
    # Any RedactingFilter (e.g. one built by uvicorn's dictConfig) counts.
    if target is not None and not any(isinstance(f, RedactingFilter) for f in target.filters):
        target.addFilter(_REDACTION_FILTER)


def install_redaction_filter(*extra_loggers: str) -> None:
    """Attach the redaction filter to the root logger and the loggers that need it.

    Covers the root logger and its handlers, the HTTP client loggers
    (:data:`REDACTED_LOGGERS`), the loggers with their own handlers
    (:data:`SELF_HANDLED_LOGGERS`) and ``extra_loggers``: for each named
    logger, the logger itself, its existing child loggers, and every
    handler on them. Then every other existing logger that owns handlers
    (LiteLLM, huggingface_hub, transformers, ...) and those handlers.

    Idempotent. Call it again after a library adds handlers (FastMCP,
    uvicorn's dictConfig, a LiteLLM import): a handler added later only gets the filter
    through the logger the record was logged on.
    """
    root = logging.getLogger()
    _attach(root)
    for handler in root.handlers:
        _attach(handler)
    names = dict.fromkeys((*REDACTED_LOGGERS, *SELF_HANDLED_LOGGERS, *extra_loggers))
    existing = list(logging.root.manager.loggerDict.items())
    for name in names:
        targets = [logging.getLogger(name)]
        prefix = f"{name}."
        targets.extend(
            lg
            for child, lg in existing
            if child.startswith(prefix) and isinstance(lg, logging.Logger)
        )
        for lg in targets:
            _attach(lg)
            for handler in lg.handlers:
                _attach(handler)
    # Handlerless loggers with propagate=False fall back to logging.lastResort.
    _attach(logging.lastResort)
    _sweep_handler_loggers()


def _sweep_handler_loggers() -> None:
    """Attach the filter to every existing logger that owns handlers, and to those handlers.

    Third-party libraries (LiteLLM's ``LiteLLM``, ``LiteLLM Router`` and
    ``LiteLLM Proxy``, ``huggingface_hub``, ``transformers`` and others)
    configure their own handlers, often with ``propagate=False``, so the
    root filter never sees their records. A logger without handlers is
    left alone: its records reach a filtered handler higher up.
    """
    for lg in list(logging.root.manager.loggerDict.values()):
        if isinstance(lg, logging.Logger) and lg.handlers:
            _attach(lg)
            for handler in list(lg.handlers):
                _attach(handler)


def uvicorn_log_config() -> dict[str, Any]:
    """uvicorn's ``LOGGING_CONFIG`` with the redaction filter on every handler.

    ``uvicorn.run`` applies its logging dictConfig after our setup, which
    replaces the handlers of the ``uvicorn*`` loggers; pass this as
    ``log_config`` so the handlers it builds carry the filter.
    """
    import copy

    from uvicorn.config import LOGGING_CONFIG

    config = copy.deepcopy(LOGGING_CONFIG)
    config.setdefault("filters", {})["redact"] = {"()": f"{__name__}.RedactingFilter"}
    for handler in config.get("handlers", {}).values():
        filters = handler.setdefault("filters", [])
        if "redact" not in filters:
            filters.append("redact")
    return config


def _redact_event_dict(_logger: Any, _method: str, event_dict: dict[str, Any]) -> dict[str, Any]:
    """structlog processor: redact the keys and values of the event dict."""
    with contextlib.suppress(Exception), secret_scope():  # never break a log call over redaction
        return _redact_event_mapping(event_dict)
    return event_dict


def _redact_rendered(_logger: Any, _method: str, rendered: Any) -> Any:
    """Last ProcessorFormatter step: redact the rendered line (tracebacks included)."""
    if not isinstance(rendered, str):
        return rendered
    with secret_scope():
        return redact(rendered)


def setup_logging(config: LoggingConfig, *, stream: Any = None) -> None:
    """
    Configure structured logging.

    Routes structlog through stdlib logging so that any FileHandler
    attached to the root logger (e.g. by web_app_full.py) captures output.

    Args:
        config: Logging configuration
        stream: Optional output stream override. The web/serve path
            uses stdout (default); CLI subcommands pass ``sys.stderr``
            so structured log output doesn't pollute stdout where the
            user expects clean JSON / answer text.
    """
    log_level = _get_log_level(config.level)
    out_stream = stream if stream is not None else sys.stdout

    if not STRUCTLOG_AVAILABLE:
        # Fall back to standard logging
        logging.basicConfig(
            level=log_level,
            format="%(levelname)s: %(message)s",
            stream=out_stream,
        )
        install_redaction_filter()
        return

    # Choose a renderer for the final output
    if config.format == "json":
        renderer = structlog.processors.JSONRenderer()
    else:
        # Rich tracebacks with show_locals would print every local (a
        # Config, an api_key argument) of every frame.
        exception_formatter: Any = (
            structlog.dev.RichTracebackFormatter(show_locals=False)
            if structlog.dev.rich is not None
            else structlog.dev.plain_traceback
        )
        renderer = structlog.dev.ConsoleRenderer(
            colors=False, exception_formatter=exception_formatter
        )

    # Shared processors that run for *all* structlog loggers
    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        _redact_event_dict,
    ]

    structlog.configure(
        processors=[
            *shared_processors,
            # Convert to stdlib logging record
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Configure stdlib root logger so structlog records flow to
    # whatever handlers are attached (StreamHandler, FileHandler, etc.)
    formatter = structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
            _redact_rendered,
        ],
        foreign_pre_chain=shared_processors,
    )

    handler = logging.StreamHandler(out_stream)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(log_level)
    # Only add our handler if the root logger has none yet (web_app sets its own)
    if not root.handlers:
        root.addHandler(handler)
    install_redaction_filter()


def _get_log_level(level: str) -> int:
    """Convert string level to logging constant."""
    levels = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
    }
    return levels.get(level, logging.INFO)


def get_logger(name: str) -> Any:
    """Get a logger instance."""
    if not STRUCTLOG_AVAILABLE:
        return DummyLogger()
    return structlog.get_logger(name)


def mask_secret(value: str) -> str:
    """Mask a secret value for logging."""
    if not value:
        return ""
    if len(value) <= 8:
        return "***"
    return f"{value[:4]}...{value[-4:]}"
