"""Worker processes for stage code whose many small steps hold Python's lock, where threads gain nothing."""

from __future__ import annotations

import multiprocessing
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import islice

import cv2

from .network_guard import no_network

_guard = None  # keeps a worker's network guard on for as long as the worker lives


def _start(share: Callable[..., None], args: tuple) -> None:
    global _guard
    _guard = no_network()
    _guard.__enter__()
    cv2.setNumThreads(1)
    share(*args)


def process_pool(workers: int, share: Callable[..., None], *args) -> ProcessPoolExecutor:
    """A pool of `workers` processes; each calls share(*args) once, to keep what all its jobs use.

    The workers are spawned: they talk to this process over pipes, while Python's default (a fork server)
    connects to a local socket, which the `local` profile's network guard refuses. The guard does not
    reach other processes by itself, so each worker turns it on: no stage work there may use the network."""
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=_start, initargs=(share, args))


def in_order(pool: ProcessPoolExecutor, work: Callable, jobs: Iterable, ahead: int) -> Iterator:
    """work(job) for each job, in order. Jobs are made as they are needed, `ahead` at a time: the pool's own
    map makes them all first, which for a whole book is a second copy of what its pages hold."""
    jobs = iter(jobs)
    waiting = deque(pool.submit(work, job) for job in islice(jobs, ahead))
    while waiting:
        done = waiting.popleft().result()
        waiting.extend(pool.submit(work, job) for job in islice(jobs, 1))
        yield done
