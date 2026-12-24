"""Worker processes for stage code whose many small steps hold Python's lock, where threads gain nothing."""

from __future__ import annotations

import multiprocessing
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import islice

import cv2

from .network_guard import block_network

_network_guard = None  # keeps a worker's network guard on for as long as the worker lives


def run_in_order(pool: ProcessPoolExecutor, work: Callable, jobs: Iterable, jobs_ahead: int) -> Iterator:
    """work(job) for each job, in order. Jobs are made as they are needed, `jobs_ahead` at a time: the pool's own
    map makes them all first, which for a whole book is a second copy of what its pages hold."""
    jobs = iter(jobs)
    waiting = deque(pool.submit(work, job) for job in islice(jobs, jobs_ahead))
    while waiting:
        result = waiting.popleft().result()
        waiting.extend(pool.submit(work, job) for job in islice(jobs, 1))
        yield result


def create_process_pool(workers: int, initialize: Callable[..., None], *args) -> ProcessPoolExecutor:
    """A pool of `workers` processes; each calls share(*args) once, to keep what all its jobs use.

    The workers are spawned: they talk to this process over pipes, while Python's default (a fork server)
    connects to a local socket, which the `local` profile's network guard refuses. The guard does not
    reach other processes by itself, so each worker turns it on: no stage work there may use the network."""
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=_start_worker, initargs=(initialize, args))


def _start_worker(initialize: Callable[..., None], args: tuple) -> None:
    global _network_guard
    _network_guard = block_network()
    _network_guard.__enter__()
    cv2.setNumThreads(1)
    initialize(*args)
