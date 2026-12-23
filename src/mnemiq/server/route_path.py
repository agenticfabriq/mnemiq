"""The path a request is routed by, as Starlette reads it, for code that must agree with its routing."""
from __future__ import annotations


def route_path(scope) -> str:
    """The path Starlette routes by: a root path is stripped only where a slash follows it (Starlette's own
    `get_route_path`, private to it, so restated here). A proxy that already stripped its prefix sends a path that does
    not start with the root path it names, and one of `/` names no prefix at all: either is routed as sent."""
    path, root = scope.get("path", ""), scope.get("root_path", "")
    if not root or not path.startswith(root):
        return path
    if path == root:
        return ""
    return path[len(root):] if path[len(root)] == "/" else path
