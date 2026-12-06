"""What the model clients' own HTTP libraries log, as a message may show it: an allow-list.

httpx logs each request's URL at INFO; openai logs each request's URL, its options and its response headers at DEBUG,
and a failed request's exception with its traceback: all as the client holds them, a model endpoint's user and password,
or a key in its query, with them. Matching URLs in free text missed some (an apostrophe in a password ends what a
pattern reads as the URL), so these records are read by their shape instead:

- a message mnemiq knows (`_SHAPES`, `_CONSTANT`) is rebuilt from its arguments: a URL argument through `shown_url`
  whole, an `httpx.URL` included; openai's request options key by key (`_options`); headers by exact name, each
  value only in its header's own form (`_headers`);
- an httpcore trace line keeps its event name and nothing it was given;
- an exception on any of their records is named by its type and its status, its text, traceback and stack dropped;
- any other record of theirs, a message mnemiq does not know or arguments that do not fit, becomes a fixed line naming
  the logger and the level.

All of this holds for the loggers the libraries have made when a model client is built: `install` puts the filter on
each of them then (a logger's filter runs only for its own records, not its children's), and a module logger a library
makes later goes without it until the next client is built; none of those is on a path mnemiq calls. The filter never
raises and never drops a record, and the request itself is untouched.
"""

from __future__ import annotations

import logging
import re

from mnemiq.config import names_a_credential, shown_url

_LIBRARIES = ("httpx", "httpcore", "openai")
_WITHHELD = "<withheld>"


def _plain(value):
    """A value the server or the library chose (a method, a status, a reason phrase, a request id), kept if plain."""
    return value if isinstance(value, (str, int, float, bool, type(None))) else f"<{type(value).__name__}>"


def _url(value) -> str:
    return shown_url(str(value))


def _type_name(value) -> str:
    return value.__name__ if isinstance(value, type) else type(value).__name__


# The headers whose values a log may show: each by its exact name (any other, and any named like a credential, is named
# with its value withheld), and each value only in the form that header takes, so a value in any other form is withheld
# too. The diagnostic headers openai and an OpenAI-compatible server send, and the standard ones beside them.
_DIGITS = re.compile(r"[0-9]{1,15}")
_DURATION = re.compile(r"(?:[0-9]+(?:\.[0-9]+)?(?:ms|s|m|h))+")          # a rate limit's reset: 6m0s, 20ms
_HTTP_DATE = re.compile(r"[A-Z][a-z]{2}, [0-9]{2} [A-Z][a-z]{2} [0-9]{4} [0-9]{2}:[0-9]{2}:[0-9]{2} GMT")
_TOKEN_LIST = re.compile(r"[A-Za-z0-9.-]+(?:, ?[A-Za-z0-9.-]+)*")          # chunked, gzip; keep-alive; accept-encoding
_REQUEST_ID = re.compile(r"req_[A-Za-z0-9]{1,64}|[0-9a-fA-F]{8}(?:-?[0-9a-fA-F]{4}){3}-?[0-9a-fA-F]{12}")
_SHOWN_HEADERS = {
    "content-type": re.compile(r"[A-Za-z0-9.+-]+/[A-Za-z0-9.+-]+(?:; ?[A-Za-z-]+=[A-Za-z0-9.-]+)*"),
    "content-length": _DIGITS, "content-encoding": _TOKEN_LIST, "transfer-encoding": _TOKEN_LIST,
    "connection": _TOKEN_LIST, "vary": _TOKEN_LIST, "date": _HTTP_DATE,
    "retry-after": re.compile(_DIGITS.pattern + "|" + _HTTP_DATE.pattern), "retry-after-ms": _DIGITS,
    "x-should-retry": re.compile(r"true|false"),
    "x-request-id": _REQUEST_ID, "request-id": _REQUEST_ID,
    "openai-processing-ms": _DIGITS, "openai-version": re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}"),
    **{f"x-ratelimit-{kind}-{unit}": _DIGITS for kind in ("limit", "remaining") for unit in ("requests", "tokens")},
    **{f"x-ratelimit-reset-{unit}": _DURATION for unit in ("requests", "tokens")},
}


def _header_value(name: str, value):
    """`value` of header `name` if a log may show it: an exact name `_SHOWN_HEADERS` lists, and the value in the form
    that header takes; else withheld. So a header named like a credential (`OpenAI-Api-Key`) is withheld, being in no
    list; the listed names a credential's reading would catch (`x-ratelimit-remaining-tokens`) take a count or a
    duration, which holds none."""
    form = _SHOWN_HEADERS.get(name.lower())
    if form is None or not isinstance(value, str) or not form.fullmatch(value):
        return _WITHHELD
    return value


def _headers(value) -> dict[str, str]:
    items = value.multi_items() if hasattr(value, "multi_items") else dict(value).items()
    return {str(name): _header_value(str(name), text) for name, text in items}


def _params(value):
    if not isinstance(value, dict):
        return _WITHHELD
    return {str(name): (_WITHHELD if names_a_credential(str(name)) else _plain(item)) for name, item in value.items()}


# openai's request options, key by key: the URL, the query and the headers read for what they are, the request's own
# content and settings kept, and any key mnemiq does not know named with its value withheld.
_OPTION_READERS = {"url": _url, "params": _params, "headers": _headers}
_OPTIONS_KEPT = frozenset({"method", "max_retries", "timeout", "idempotency_key", "follow_redirects", "json_data",
                           "extra_json", "files"})


def _options(value):
    if not isinstance(value, dict):
        return _WITHHELD
    return {key: (_OPTION_READERS[key](item) if key in _OPTION_READERS else item if key in _OPTIONS_KEPT
                  else _WITHHELD) for key, item in value.items()}


# Each message httpx and openai write with arguments, and a reader for each argument.
_SHAPES: dict[str, tuple] = {
    'HTTP Request: %s %s "%s %d %s"': (_plain, _url, _plain, _plain, _plain),                  # httpx, INFO
    "Sending HTTP Request: %s %s": (_plain, _url),                                                # openai, DEBUG
    'HTTP Response: %s %s "%i %s" %s': (_plain, _url, _plain, _plain, _headers),
    "Request options: %s": (_options,),
    "request_id: %s": (lambda value: _header_value("x-request-id", value),),
    "Retrying due to status code %i": (_plain,),
    "%i retries left": (_plain,),
    "Retrying request to %s in %f seconds": (_url, _plain),
    "Could not read JSON from response data due to %s - %s": (_type_name, lambda error: _WITHHELD),
}
# Each message they write with none.
_CONSTANT = frozenset({
    "Retrying as header `x-should-retry` is set to `true`", "Not retrying as header `x-should-retry` is set to `false`",
    "Not retrying", "1 retry left", "Encountered httpx.TimeoutException", "Raising timeout error",
    "Encountered Exception", "Raising connection error", "Encountered httpx.HTTPStatusError", "Re-raising status error",
})
# An httpcore trace line: its event (`connect_tcp.started`), then what it was given (a host, headers, a response).
_HTTPCORE_EVENT = re.compile(r"[a-z0-9_]+(?:\.[a-z0-9_]+)+")


def _fixed(record: logging.LogRecord) -> str:
    return f"{record.name} {record.levelname} record withheld: not a message mnemiq reads"


def _read(record: logging.LogRecord) -> tuple[str, tuple]:
    """The record's message and arguments as a log may show them."""
    msg, args = record.msg, record.args
    args = () if not args else args if isinstance(args, tuple) else (args,)   # one mapping argument, as logging keeps it
    if not isinstance(msg, str):
        return _fixed(record), ()
    if record.name.startswith("httpcore"):
        event = msg.split(" ", 1)[0]
        return (event, ()) if not args and _HTTPCORE_EVENT.fullmatch(event) else (_fixed(record), ())
    if msg in _CONSTANT and not args:
        return msg, ()
    readers = _SHAPES.get(msg)
    if readers is None or len(readers) != len(args):
        return _fixed(record), ()
    return msg, tuple(read(arg) for read, arg in zip(readers, args))


def _exception(record: logging.LogRecord) -> str:
    """The record's exception, by its type and its status, or nothing."""
    error = record.exc_info[1] if isinstance(record.exc_info, tuple) and len(record.exc_info) > 1 else None
    if error is None:
        return ""
    status = getattr(getattr(error, "response", None), "status_code", None) or getattr(error, "status_code", None)
    return f" ({type(error).__name__}" + (f", status {status})" if isinstance(status, int) else ")")


class UrlsShown(logging.Filter):
    """Rebuilds each httpx, httpcore and openai record from the shapes mnemiq knows (module docstring); never raises,
    never drops a record."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg, args = _read(record)
            _ = msg % args if args else msg   # one that would not format is no shape mnemiq read
            msg += _exception(record)
        except Exception:
            msg, args = _fixed(record), ()
        record.msg, record.args = msg, args
        record.exc_info, record.exc_text, record.stack_info = None, None, None
        return True


_FILTER = UrlsShown()


def install() -> None:
    """Put the filter on every logger httpx, httpcore and openai have made, and on their top loggers."""
    names = set(_LIBRARIES) | {name for name in logging.root.manager.loggerDict
                               if name.split(".", 1)[0] in _LIBRARIES}
    for name in sorted(names):
        logger = logging.getLogger(name)
        if _FILTER not in logger.filters:
            logger.addFilter(_FILTER)
