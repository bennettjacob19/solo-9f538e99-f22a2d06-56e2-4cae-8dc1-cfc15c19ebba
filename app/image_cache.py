"""Process-wide cache of decoded original images.

Several training groups (sessions with different seeds) draw crops from the
same sample set.  Every batch worker that needs an original image goes through
:meth:`ImageCache.load_rgb`, which:

* decodes the file once on a cache miss and retains the raw RGB pixel payload
  (``width * height * 3`` bytes) for later batches to crop directly;
* coalesces concurrent requests for the *same file*: while one worker is
  decoding, every other worker asking for that same path joins the in-flight
  decode instead of opening the file again (different files decode in
  parallel because no cache lock is held during decoding);
* validates each retained entry against a filesystem identity signature
  ``(st_dev, st_ino, st_size, st_mtime_ns)`` on every lookup, so replacing a
  same-named file (write-in-place or rename) makes the next build decode the
  new content;
* bounds retained memory by ``max_bytes`` counted in RGB pixel bytes only,
  with LRU eviction.  An image whose own RGB payload exceeds the limit is
  decoded and returned normally but never retained — its bytes are released
  as soon as the batch item has been cropped.

All counters are process-global (the service has one ``PrefetchManager`` and
one cache) and are exposed through the debug endpoint.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .batching import decode_original_rgb

# Default cap: 64 MiB of retained RGB pixels.  The shipped sample set is
# ~3.7 MiB of RGB, so in the default configuration every sample stays warm.
DEFAULT_CACHE_MAX_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class _Entry:
    sig: tuple[int, int, int, int]
    width: int
    height: int
    rgb: bytes
    weight: int  # == len(rgb) == width * height * 3 for RGB


@dataclass
class _Inflight:
    event: threading.Event = field(default_factory=threading.Event)
    entry: _Entry | None = None
    exc: BaseException | None = None


class ImageCache:
    """Thread-safe decoded-RGB cache with single-flight per path and LRU."""

    def __init__(
        self,
        max_bytes: int = DEFAULT_CACHE_MAX_BYTES,
        decoder: Callable[[Path], tuple[int, int, bytes]] = decode_original_rgb,
    ) -> None:
        if not isinstance(max_bytes, int) or max_bytes < 0:
            raise ValueError("max_bytes must be a non-negative integer")
        self._max_bytes = max_bytes
        self._decoder = decoder
        self._lock = threading.Lock()
        # path key (resolved absolute string) -> retained entry, LRU order
        self._entries: "OrderedDict[str, _Entry]" = OrderedDict()
        self._inflight: dict[str, _Inflight] = {}
        self._cached_bytes = 0
        # Observability counters (all mutated under ``self._lock``).
        self._decode_attempts = 0   # actual Pillow decodes started (leaders)
        self._cache_hits = 0        # served from a retained matching entry
        self._inflight_joins = 0    # callers that shared a running decode

    # ------------------------------------------------------------- stats

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    def stats(self) -> dict[str, int]:
        """Snapshot of service-wide cache counters for the debug endpoint."""
        with self._lock:
            return {
                "max_bytes": self._max_bytes,
                "cache_bytes": self._cached_bytes,
                "entries": len(self._entries),
                "decode_attempts": self._decode_attempts,
                "cache_hits": self._cache_hits,
                "inflight_joins": self._inflight_joins,
                "in_flight": len(self._inflight),
            }

    # ------------------------------------------------------------- core

    @staticmethod
    def _signature(path: Path) -> tuple[int, int, int, int]:
        st = path.stat()
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)

    def load_rgb(self, path: Path) -> tuple[int, int, bytes]:
        """Return ``(width, height, raw RGB bytes)`` for ``path``.

        The returned bytes are immutable and safe to hand to multiple
        threads: each crop reconstructs its own ``PIL.Image`` from them.

        Raises the underlying decode/OS error for undecodable files so the
        batch engine can collect the filename and report it.
        """
        key = str(path.resolve())
        sig = self._signature(path)  # raises OSError if the file vanished

        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and entry.sig == sig:
                self._cache_hits += 1
                self._entries.move_to_end(key)
                return entry.width, entry.height, entry.rgb
            if entry is not None:
                # Same path, new file version (replaced): drop the stale copy.
                del self._entries[key]
                self._cached_bytes -= entry.weight

            holder = self._inflight.get(key)
            if holder is not None:
                self._inflight_joins += 1
                leader = False
            else:
                holder = _Inflight()
                self._inflight[key] = holder
                self._decode_attempts += 1
                leader = True

        if not leader:
            # Wait for the single decode owned by another worker.  No lock is
            # held while waiting, so unrelated files decode in parallel.
            holder.event.wait()
            if holder.exc is not None:
                raise holder.exc
            assert holder.entry is not None
            return holder.entry.width, holder.entry.height, holder.entry.rgb

        # Leader: decode outside the cache lock so slow decodes of different
        # originals run concurrently on the two batch workers.
        try:
            width, height, rgb = self._decoder(path)
        except BaseException as exc:  # publish failure so waiters stop waiting
            with self._lock:
                holder.exc = exc
                holder.event.set()
                self._inflight.pop(key, None)
            raise

        weight = len(rgb)
        entry = _Entry(sig=sig, width=width, height=height, rgb=rgb, weight=weight)
        with self._lock:
            holder.entry = entry
            holder.event.set()
            self._inflight.pop(key, None)

            # An oversized original is never retained: it is returned to the
            # caller and its payload dies with the crop build.
            if self._max_bytes > 0 and weight <= self._max_bytes:
                self._entries[key] = entry
                self._entries.move_to_end(key)
                self._cached_bytes += weight
                self._evict_locked()
        return width, height, rgb

    def _evict_locked(self) -> None:
        """Evict least-recently-used entries until the cap holds.

        Caller holds ``self._lock``.  The freshly inserted entry fits the cap
        on its own (checked by the caller), so eviction never removes it.
        """
        while self._cached_bytes > self._max_bytes and self._entries:
            _, old = self._entries.popitem(last=False)
            self._cached_bytes -= old.weight
