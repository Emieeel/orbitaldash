import threading
import time

import numpy as np
import pytest

from orbitaldash.caching import LRUCache, nbytes


def test_lru_evicts_least_recently_used_by_size():
    cache = LRUCache(max_bytes=3000)
    for key in "abc":
        cache.put(key, np.zeros(100))  # 800 bytes each
    cache.get("a")  # a is now the most recently used
    cache.put("d", np.zeros(100))
    assert "b" not in cache  # oldest unused entry went first
    assert all(k in cache for k in "acd")
    assert cache.size_bytes <= 3000


def test_lru_does_not_keep_entries_larger_than_budget():
    cache = LRUCache(max_bytes=100)
    cache.put("big", np.zeros(1000))
    assert "big" not in cache and len(cache) == 0
    assert cache.get_or_compute("big2", lambda: np.zeros(1000)).shape == (1000,)


def test_get_or_compute_runs_once_for_concurrent_callers():
    cache = LRUCache(max_bytes=10_000)
    calls = []
    start = threading.Barrier(4)

    def compute():
        calls.append(1)
        time.sleep(0.1)
        return np.arange(10)

    results = []

    def worker():
        start.wait()
        results.append(cache.get_or_compute("key", compute))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1
    assert len(results) == 4 and all(r is results[0] for r in results)


def test_get_or_compute_propagates_errors_and_does_not_cache_them():
    cache = LRUCache(max_bytes=10_000)

    def boom():
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        cache.get_or_compute("k", boom)
    assert "k" not in cache
    assert cache.get_or_compute("k", lambda: 5) == 5


def test_nbytes_of_nested_values():
    assert nbytes(np.zeros(10)) == 80
    assert nbytes({"a": np.zeros(10), "b": "xyz"}) >= 83
    assert nbytes([np.zeros(2), (np.zeros(3),)]) >= 40
