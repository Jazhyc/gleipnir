"""Requests and answers without thread handoffs while the engine is idle.

vLLM's engine process receives requests on one thread, runs them on a second and
sends answers on a third. With one request in flight the engine waits for a
sleeping thread to wake up on the way in and again on the way out. Here:

- ``InputHandoff``: an idle engine reads the input sockets itself, polling them
  for a few milliseconds before it sleeps on them. The input thread steps aside
  first, and takes over again as soon as the engine has work, so requests that
  arrive during a step are still decoded and hashed next to it;
- ``OutputQueue``: the engine sends an answer itself when no other is waiting.

One thread at a time holds the sockets, handed over through a lock or event (a
full memory barrier, as ZeroMQ asks for sockets that change threads). Contents
and order of the messages are unchanged.
"""

from __future__ import annotations

import os
import queue
import threading
import time
from array import array
from typing import Any

SPIN_SECONDS = 0.005  # an idle engine polls this long before it sleeps
SLEEP_MS = 50  # then looks for messages from other threads this often


class InputHandoff:
    def __init__(self) -> None:
        self._wake = os.eventfd(0, os.EFD_NONBLOCK)
        self._wanted = False
        self._parked, self._resume = threading.Event(), threading.Event()
        self._poller: Any = None
        self._receive: Any = None

    def _ready(self, events: list) -> list:
        """The sockets with messages; clears the wake-up."""
        ready = [event for event in events if event[0] != self._wake]
        if len(ready) != len(events):
            try:
                os.eventfd_read(self._wake)
            except BlockingIOError:
                pass
        return ready

    def serve(self, poller: Any, receive: Any) -> None:
        """The input thread: ``receive`` what arrives, except while an idle
        engine holds the sockets."""
        poller.register(self._wake, 1)  # zmq.POLLIN
        self._poller, self._receive = poller, receive
        while True:
            ready = self._ready(poller.poll())
            if self._wanted:  # leave any message to the engine
                self._parked.set()
                self._resume.wait()
                self._resume.clear()
            elif ready:
                receive(ready)

    def get(self, inputs: queue.Queue, block: bool = True) -> Any:
        """``inputs.get(block)`` for the engine's thread, reading the sockets."""
        if not block or self._receive is None:
            return inputs.get(block=block)
        try:
            return inputs.get_nowait()
        except queue.Empty:
            pass
        self._wanted = True
        os.eventfd_write(self._wake, 1)
        self._parked.wait()
        self._parked.clear()
        try:
            spin_until = time.perf_counter() + SPIN_SECONDS
            while True:
                try:  # filled by receive, and by other threads
                    return inputs.get_nowait()
                except queue.Empty:
                    pass
                timeout = 0 if time.perf_counter() < spin_until else SLEEP_MS
                ready = self._ready(self._poller.poll(timeout))
                if ready:
                    self._receive(ready)
        finally:
            self._wanted = False
            self._resume.set()


class OutputQueue(queue.Queue):
    """The engine's output queue; ``put_nowait`` sends at once if it can."""

    def __init__(self) -> None:
        super().__init__()
        self._sending = threading.Lock()
        self._counting = threading.Lock()
        self._waiting = 0  # put, and not yet sent
        self._send: Any = None

    def put_nowait(self, item: Any) -> None:
        # Anything but an answer (the shutdown notice) ends the thread: queue it.
        if isinstance(item, tuple) and self._sending.acquire(blocking=False):
            try:
                if self._send is not None and not self._waiting:
                    self._send([item])
                    return
            finally:
                self._sending.release()
        with self._counting:
            self._waiting += 1
        super().put_nowait(item)

    def serve(self, send: Any, last: Any) -> None:
        """The output thread: send what was queued, until ``last``."""
        with self._sending:
            self._send = send
        while True:
            item = self.get()
            with self._sending:
                send([item])
                with self._counting:
                    self._waiting -= 1
                if item == last:
                    self._send = None  # the sockets close after this
                    return


_last_packed: tuple[Any, int, Any] | None = None


def pack_ids(ids: list[int]) -> Any:
    """``ids`` as an int32 array. The last prompt's is kept, because the API
    server first checks a prompt's ids and then sends them."""
    global _last_packed
    import numpy as np

    last = _last_packed
    if last is not None and last[0] is ids and last[1] == len(ids):
        return last[2]
    packed = np.frombuffer(array("i", ids), dtype=np.int32)
    _last_packed = (ids, len(ids), packed)
    return packed


def id_range(ids: Any) -> tuple[int, int]:
    """The largest and smallest id."""
    if isinstance(ids, list):
        try:
            packed = pack_ids(ids)
            return int(packed.max()), int(packed.min())
        except (OverflowError, TypeError):  # outside int32: the caller refuses it
            pass
    return max(ids), min(ids)
