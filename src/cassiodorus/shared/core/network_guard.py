"""Enforce the `local` profile's promise: no network access while a stage runs."""

from __future__ import annotations

import socket
from collections.abc import Iterator
from contextlib import contextmanager


class NetworkBlockedError(RuntimeError):
    pass


@contextmanager
def block_network() -> Iterator[None]:
    socket_functions = (socket.socket.connect, socket.socket.connect_ex, socket.create_connection, socket.getaddrinfo)
    socket.socket.connect = _refuse_connection
    socket.socket.connect_ex = _refuse_connection
    socket.create_connection = _refuse_connection
    socket.getaddrinfo = _refuse_connection
    try:
        yield
    finally:
        socket.socket.connect, socket.socket.connect_ex, socket.create_connection, socket.getaddrinfo = socket_functions


def _refuse_connection(*_args, **_kwargs):
    raise NetworkBlockedError("network access attempted under a local-only profile")
