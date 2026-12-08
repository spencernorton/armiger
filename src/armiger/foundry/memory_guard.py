"""Static power-of-2 shape bucketing and glibc malloc_trim(0) memory-drift guard."""
from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
from typing import Sequence


def bucket_len(n: int, buckets: Sequence[int] = (32, 64, 96)) -> int:
    """Round a sequence length up to the smallest configured static bucket (capped at max bucket)."""
    if not buckets:
        raise ValueError("buckets must be non-empty")
    ordered = sorted(int(b) for b in buckets)
    n_int = max(1, int(n))
    for b in ordered:
        if n_int <= b:
            return b
    return ordered[-1]


def read_process_rss_mib() -> dict[str, float]:
    """Read Linux /proc/self/status VmRSS and RssAnon (fallback to resource on non-Linux)."""
    vm_rss = 0.0
    rss_anon = 0.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    vm_rss = float(line.split()[1]) / 1024.0
                elif line.startswith("RssAnon:"):
                    rss_anon = float(line.split()[1]) / 1024.0
        if vm_rss > 0.0:
            return {"vm_rss_mib": round(vm_rss, 3), "rss_anon_mib": round(rss_anon, 3)}
    except OSError:
        pass
    try:
        import resource

        ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # macOS reports bytes, Linux reports KiB
        mib = ru / (1024.0 * 1024.0) if sys.platform == "darwin" else ru / 1024.0
        return {"vm_rss_mib": round(mib, 3), "rss_anon_mib": round(mib, 3)}
    except Exception:
        return {"vm_rss_mib": 0.0, "rss_anon_mib": 0.0}


def estimate_rss_drift_mib_per_hour(timestamps_sec: Sequence[float], rss_mib: Sequence[float]) -> float:
    """Ordinary least squares slope of RSS (MiB) vs elapsed time (hours)."""
    if len(timestamps_sec) != len(rss_mib):
        raise ValueError("timestamps_sec and rss_mib must have identical length")
    n = len(timestamps_sec)
    if n < 2:
        return 0.0
    xs = [float(t) / 3600.0 for t in timestamps_sec]
    ys = [float(y) for y in rss_mib]
    mx = sum(xs) / n
    my = sum(ys) / n
    var_x = sum((x - mx) ** 2 for x in xs)
    if var_x <= 1e-18:
        return 0.0
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return float(cov / var_x)


class MemoryDriftGuard:
    """Periodic glibc malloc_trim(0) guard that eliminates ORT dynamic-arena RSS drift."""

    def __init__(self, trim_every_batches: int = 50, enabled: bool = True) -> None:
        self.trim_every_batches = max(1, int(trim_every_batches))
        self.enabled = bool(enabled)
        self.batches_seen = 0
        self.trim_calls = 0
        self._malloc_trim = self._resolve_malloc_trim()

    @staticmethod
    def _resolve_malloc_trim():
        if not sys.platform.startswith("linux"):
            return None
        for candidate in ("libc.so.6", ctypes.util.find_library("c")):
            if not candidate:
                continue
            try:
                libc = ctypes.CDLL(candidate)
                fn = getattr(libc, "malloc_trim", None)
                if fn is not None:
                    fn.argtypes = [ctypes.c_size_t]
                    fn.restype = ctypes.c_int
                    return fn
            except OSError:
                continue
        return None

    def trim_now(self) -> bool:
        """Invoke glibc malloc_trim(0) immediately if available."""
        if not self.enabled or self._malloc_trim is None:
            return False
        self.trim_calls += 1
        return bool(self._malloc_trim(0))

    def on_batch_complete(self) -> bool:
        """Increment batch counter and trigger periodic malloc_trim(0)."""
        self.batches_seen += 1
        if self.enabled and (self.batches_seen % self.trim_every_batches == 0):
            return self.trim_now()
        return False

    def stats(self) -> dict[str, object]:
        rss = read_process_rss_mib()
        return {
            "enabled": self.enabled,
            "trim_available": self._malloc_trim is not None,
            "trim_every_batches": self.trim_every_batches,
            "batches_seen": self.batches_seen,
            "trim_calls": self.trim_calls,
            **rss,
        }
