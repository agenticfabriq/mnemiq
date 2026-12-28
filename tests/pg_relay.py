"""A way to a PostgreSQL server that asks each connection for its password in clear and keeps which one it was given: for
the tests of what a connection to a source sends, on a server that trusts every connection as CI's does. The test tells
it the ones it may meet, a name for each, and its record holds the name alone.

It runs in a process of its own (`Relay` starts it): DuckDB can wait on a connection while it holds Python's lock, and a
relay in the test's own process would then never answer it. With a certificate it speaks TLS, and without one it answers
that the server has none.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import ssl
import struct
import subprocess
import sys
import threading
from pathlib import Path

_TLS_ASKED, _GSS_ASKED, _CANCEL = 80877103, 80877104, 80877102  # what a client may send ahead of its startup message
_PASSWORD_IN_CLEAR = b"R" + struct.pack("!II", 8, 3)


class Relay:
    """The relay to the server at `host` and `port`, on a port of its own on this machine, its record kept in
    `directory`. `names`: what a connection may give for its password, and the name each is recorded by. `certificate`:
    the paths of a certificate and its key, for a relay that speaks TLS."""

    def __init__(self, host: str, port: int, directory: Path, names: dict[str, str],
                 certificate: tuple[str, str] | None = None) -> None:
        self._record = directory / "relayed.jsonl"
        self._record.write_text("")
        self._process = subprocess.Popen(
            [sys.executable, __file__, host, str(port), str(self._record), *(certificate or ())],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self._process.stdin.write(json.dumps(names) + "\n")  # not an argument, which any process can list
        self._process.stdin.flush()
        self.port = int(self._process.stdout.readline())

    def seen(self) -> list[dict]:
        """Each connection that began, in order: its `user`, `database` and `application_name`; `gave`, the name of what
        it gave for its password, "another" for one the relay was not told of, None where it had none to give; and
        whether it came by `tls`."""
        return [json.loads(line) for line in self._record.read_text().splitlines()]

    def stop(self) -> None:
        """Ends the relay and every connection through it: a connect after is refused."""
        self._process.kill()
        self._process.wait()
        self._process.stdin.close()
        self._process.stdout.close()


def _exactly(end: socket.socket, count: int) -> bytes:
    read = b""
    while len(read) < count:
        more = end.recv(count - len(read))
        if not more:
            raise EOFError
        read += more
    return read


def _pump(source: socket.socket, sink: socket.socket) -> None:
    with contextlib.suppress(OSError):
        while data := source.recv(65536):
            sink.sendall(data)
    for end in (source, sink):
        with contextlib.suppress(OSError):
            end.shutdown(socket.SHUT_RDWR)


def _relayed(client: socket.socket, server: tuple[str, int], record: Path, names: dict[str, str],
             tls: ssl.SSLContext | None, writing: threading.Lock) -> None:
    with contextlib.suppress(EOFError, OSError):
        by_tls = False
        while True:
            (length,) = struct.unpack("!I", _exactly(client, 4))
            body = _exactly(client, length - 4)
            (code,) = struct.unpack("!I", body[:4])
            if code == _TLS_ASKED and tls is not None:
                client.sendall(b"S")
                client = tls.wrap_socket(client, server_side=True)
                by_tls = True
            elif code in (_TLS_ASKED, _GSS_ASKED):
                client.sendall(b"N")
            elif code == _CANCEL:
                client.close()
                return
            else:
                break
        words = [word.decode() for word in body[4:].split(b"\0")]
        given = dict(zip(words[::2], words[1::2]))
        gave = None
        try:
            client.sendall(_PASSWORD_IN_CLEAR)
            _exactly(client, 1)
            answer = _exactly(client, struct.unpack("!I", _exactly(client, 4))[0] - 4)[:-1].decode()
            gave = names.get(answer, "another")
        finally:
            with writing, record.open("a") as lines:
                print(json.dumps({**{key: given.get(key) for key in ("user", "database", "application_name")},
                                  "gave": gave, "tls": by_tls}), file=lines)
        onward = socket.create_connection(server)
        onward.sendall(struct.pack("!I", length) + body)
        threading.Thread(target=_pump, args=(onward, client), daemon=True).start()
        _pump(client, onward)


def _ends_with_the_test() -> None:
    sys.stdin.read()  # until the process that started this one closes its end, or is gone
    os._exit(0)


def _serve(host: str, port: str, record: str, *certificate: str) -> None:
    names = json.loads(sys.stdin.readline())
    tls = None
    if certificate:
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(*certificate)
    listener = socket.create_server(("127.0.0.1", 0))
    print(listener.getsockname()[1], flush=True)
    threading.Thread(target=_ends_with_the_test, daemon=True).start()
    writing = threading.Lock()
    while True:
        client, _ = listener.accept()
        threading.Thread(target=_relayed, args=(client, (host, int(port)), Path(record), names, tls, writing),
                         daemon=True).start()


if __name__ == "__main__":
    _serve(*sys.argv[1:])
