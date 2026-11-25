"""Thread-safe in-memory LRU cache with a byte budget and in-flight deduplication.

Dash serves callbacks from several threads, and the app prefetches neighbouring orbitals
in the background. ``get_or_compute`` makes sure a value is computed only once even when
a user request and a prefetch ask for it at the same time.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable
from concurrent.futures import Future
from typing import Any, Optional

import numpy as np


def nbytes(value: Any) -> int:
    """Approximate memory footprint of arrays, strings and (nested) containers."""
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    if isinstance(value, (bytes, str)):
        return len(value)
    if isinstance(value, dict):
        return sum(nbytes(v) for v in value.values()) + 64
    if isinstance(value, (list, tuple)):
        return sum(nbytes(v) for v in value) + 64
    return 64


class LRUCache:
    """Least-recently-used cache bounded by total size in bytes.

    Args:
        max_bytes: Budget; the least recently used entries are dropped beyond it. An entry
            larger than the budget is returned but not kept.
    """

    def __init__(self, max_bytes: int):
        self.max_bytes = int(max_bytes)
        self._data: OrderedDict[Hashable, tuple[Any, int]] = OrderedDict()
        self._inflight: dict[Hashable, Future] = {}
        self._size = 0
        self._lock = threading.Lock()

    def __contains__(self, key: Hashable) -> bool:
        with self._lock:
            return key in self._data

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    @property
    def size_bytes(self) -> int:
        return self._size

    def get(self, key: Hashable, default: Optional[Any] = None) -> Any:
        with self._lock:
            if key not in self._data:
                return default
            self._data.move_to_end(key)
            return self._data[key][0]

    def put(self, key: Hashable, value: Any) -> None:
        size = nbytes(value)
        with self._lock:
            if key in self._data:
                self._size -= self._data.pop(key)[1]
            if size > self.max_bytes:
                return
            self._data[key] = (value, size)
            self._size += size
            while self._size > self.max_bytes and self._data:
                _key, (_value, old_size) = self._data.popitem(last=False)
                self._size -= old_size

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._size = 0

    def get_or_compute(self, key: Hashable, compute: Callable[[], Any]) -> Any:
        """Return the cached value, or compute it once (other callers wait for that result)."""
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                return self._data[key][0]
            future = self._inflight.get(key)
            owner = future is None
            if owner:
                future = Future()
                self._inflight[key] = future
        if not owner:
            return future.result()
        try:
            value = compute()
        except BaseException as exc:
            with self._lock:
                self._inflight.pop(key, None)
            future.set_exception(exc)
            raise
        self.put(key, value)  # store before clearing in-flight, so no caller recomputes it
        with self._lock:
            self._inflight.pop(key, None)
        future.set_result(value)
        return value
