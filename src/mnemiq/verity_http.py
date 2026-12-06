"""**M106.** The one way mnemiq calls Verity: a redirect is refused, never followed.

urllib follows a 3xx by rebuilding the request with every header but the content ones
(`HTTPRedirectHandler.redirect_request`), so a records pull or a trace post answered with a
redirect carried its `Authorization: Bearer` token to whatever host the redirect named. A token
request answered with one was re-sent there as a GET -- without the client secret, which rides in
the body urllib drops -- and its token was taken from a host that is not the configured issuer.
The OpenAI-side clients already refuse redirects (`follow_redirects=False`); these calls now do too.
"""

import urllib.error
import urllib.request
from mnemiq.config import shown_url_setting, verity_url_problem


class _RefuseRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # The destination as a message may show it: a server can name one carrying a credential. Kept on the error, so
        # a log names it (`failure`) and never reads the response's body, which can link a signed URL of its own.
        error = urllib.error.HTTPError(
            req.full_url, code,
            f"redirect to {shown_url_setting(newurl)} refused -- Verity calls follow no redirect; configure the "
            "final URL",
            headers, fp)
        error.shown_destination = shown_url_setting(newurl)
        raise error


_OPENER = urllib.request.build_opener(_RefuseRedirect)


class UrlRefused(ValueError):
    """A Verity URL urllib cannot call as written (`verity_url_problem`): one holding a user or password, which urllib
    reads as part of the host and quotes in its error, or one that is not http or https, which it refuses quoting the
    whole URL, a token in its query included. A ValueError, which every caller's fail-soft handler already holds; its
    message names the URL as a message may show it (`shown_url_setting`). The settings are refused at startup by
    `Settings.assert_verity_urls`."""


def _refuse(url: str) -> None:
    if problem := verity_url_problem(url):
        raise UrlRefused(f"{shown_url_setting(url)!r} {problem}")


def build_request(url: str, **kwargs) -> urllib.request.Request:
    """`urllib.request.Request(url, **kwargs)`, refused first (`UrlRefused`) for a URL urllib cannot call as written,
    whose own error would quote it. Each caller builds its request here, inside the handler that holds a failure."""
    _refuse(url)
    return urllib.request.Request(url, **kwargs)


def urlopen(request: urllib.request.Request, *, timeout: float):
    """`urllib.request.urlopen` that refuses redirects, and a URL urllib cannot call as written (`UrlRefused`): the
    seam every Verity call goes through, and the one tests replace."""
    _refuse(request.full_url)
    return _OPENER.open(request, timeout=timeout)


def failure(exc: BaseException) -> str:
    """What a failed Verity call met, as a log line may show it: its kind and status, never the exception's own text,
    which urllib and http.client write with the URL in it (an `InvalidURL` quotes the request line, query and all)."""
    if isinstance(exc, UrlRefused):
        return str(exc)   # written with the URL as `shown_url_setting` shows it
    if isinstance(exc, urllib.error.HTTPError):
        if not 300 <= exc.code < 400:
            return f"HTTP {exc.code}"
        destination = getattr(exc, "shown_destination", None)
        return f"HTTP {exc.code}, a redirect" + (f" to {destination}" if destination else "") + ", refused"
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    kind = type(reason).__name__ if isinstance(reason, BaseException) else type(exc).__name__
    errno = getattr(reason, "errno", None)
    return kind + (f" (errno {errno})" if isinstance(errno, int) else "")
