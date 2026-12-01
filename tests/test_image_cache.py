"""Tests for the service-wide decoded-original image cache.

Covers the new requirements:

* decoded originals are shared across batches and sessions (hit -> crop);
* concurrent reads of the same file coalesce into one decode (single-flight);
* different files still decode in parallel (the lock is never held while
  decoding — asserted via the controlled slow decoder below);
* the byte cap is counted in RGB pixel bytes with LRU eviction;
* an image larger than the cap is built normally and never retained;
* same-name replacement is detected and new builds read the new content;
* bad files count as failed decode attempts and succeed after repair;
* the existing /sessions/{id}/debug payload exposes service-global
  decode_attempts / cache_bytes.
"""

from __future__ import annotations

import importlib
import shutil
import threading
import time
from pathlib import Path

import pytest
from PIL import Image
from starlette.testclient import TestClient

from app.batching import (
    BadImageError,
    build_batch,
    decode_original_rgb,
    shuffled_order,
)
from app.db import Store
from app.image_cache import ImageCache
from app.prefetch import PrefetchManager


@pytest.fixture()
def sample_dir(tmp_path: Path) -> Path:
    dst = tmp_path / "samples"
    shutil.copytree(Path(__file__).resolve().parent.parent / "samples", dst)
    return dst


def _solid_png(path: Path, size: tuple[int, int], color: tuple[int, int, int]) -> Path:
    Image.new("RGB", size, color).save(path, format="PNG", compress_level=6)
    return path


# ----------------------------------------------------------------- unit cache


def test_hit_reuses_decoded_rgb_and_counts_bytes(tmp_path: Path):
    p = _solid_png(tmp_path / "a.png", (100, 120), (10, 20, 30))
    cache = ImageCache(max_bytes=10_000_000)
    w, h, rgb1 = cache.load_rgb(p)
    w2, h2, rgb2 = cache.load_rgb(p)
    assert (w, h) == (100, 120)
    assert len(rgb1) == 100 * 120 * 3
    assert rgb1 == rgb2
    st = cache.stats()
    assert st["decode_attempts"] == 1
    assert st["cache_hits"] == 1
    assert st["entries"] == 1
    assert st["cache_bytes"] == 100 * 120 * 3


def test_lru_eviction_respects_rgb_byte_cap(tmp_path: Path):
    # weights: A=30000 (100x100), B=60000 (100x200), C=30000 (100x100)
    a = _solid_png(tmp_path / "a.png", (100, 100), (1, 1, 1))
    b = _solid_png(tmp_path / "b.png", (100, 200), (2, 2, 2))
    c = _solid_png(tmp_path / "c.png", (100, 100), (3, 3, 3))
    cache = ImageCache(max_bytes=90_000)

    cache.load_rgb(a)
    cache.load_rgb(b)
    assert cache.stats()["cache_bytes"] == 90_000
    cache.load_rgb(a)  # touch A -> LRU order becomes [B, A]
    cache.load_rgb(c)  # 120k total -> evict oldest (B, 60k)
    st = cache.stats()
    assert st["cache_bytes"] == 60_000
    assert st["entries"] == 2
    # B was evicted: requesting it again is a fresh decode (miss/attempt).
    attempts_before = st["decode_attempts"]
    cache.load_rgb(b)
    assert cache.stats()["decode_attempts"] == attempts_before + 1


def test_oversized_image_is_built_but_never_retained(tmp_path: Path):
    p = _solid_png(tmp_path / "big.png", (256, 256), (7, 7, 7))
    weight = 256 * 256 * 3  # 196608 > cap 1024
    cache = ImageCache(max_bytes=1024)

    w, h, rgb = cache.load_rgb(p)
    assert (w, h) == (256, 256) and len(rgb) == weight
    st = cache.stats()
    assert st["cache_bytes"] == 0 and st["entries"] == 0
    assert st["decode_attempts"] == 1

    # "用完即释放": a second call decodes again rather than reading a cache.
    cache.load_rgb(p)
    assert cache.stats()["decode_attempts"] == 2
    assert cache.stats()["cache_bytes"] == 0


def test_concurrent_same_file_shares_one_decode(tmp_path: Path):
    p = _solid_png(tmp_path / "same.png", (64, 64), (5, 6, 7))
    calls = threading.Lock()
    decode_count = 0

    def slow_decoder(path: Path) -> tuple[int, int, bytes]:
        nonlocal decode_count
        with calls:
            decode_count += 1
        time.sleep(0.5)  # hold the single decode open so followers join it
        return decode_original_rgb(path)

    cache = ImageCache(max_bytes=10_000_000, decoder=slow_decoder)
    results: list[tuple[int, int, bytes]] = []
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            results.append(cache.load_rgb(p))
        except BaseException as exc:  # noqa: BLE001 - propagated for assertion
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert not errors
    assert decode_count == 1, "same-file concurrent reads must share one decode"
    assert len(results) == 4
    assert all(r[2] == results[0][2] for r in results)
    st = cache.stats()
    assert st["decode_attempts"] == 1
    assert st["inflight_joins"] == 3
    assert st["in_flight"] == 0
    assert st["entries"] == 1


def test_concurrent_same_bad_file_shares_one_failure(tmp_path: Path):
    """Followers of a failed leader decode receive the same error; the bad
    file is still counted as exactly one decode attempt."""
    p = tmp_path / "broken.jpg"
    p.write_bytes(b"\xff\xd8\xff\xe0garbage" * 20)
    calls = threading.Lock()
    decode_count = 0

    def failing_decoder(path: Path) -> tuple[int, int, bytes]:
        nonlocal decode_count
        with calls:
            decode_count += 1
        time.sleep(0.3)
        raise OSError("image file is truncated")

    cache = ImageCache(max_bytes=10_000_000, decoder=failing_decoder)
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            cache.load_rgb(p)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert decode_count == 1
    assert len(errors) == 3
    assert all(isinstance(e, OSError) for e in errors)
    st = cache.stats()
    assert st["decode_attempts"] == 1 and st["inflight_joins"] == 2
    assert st["entries"] == 0 and st["in_flight"] == 0


def test_different_files_decode_in_parallel(tmp_path: Path):
    """The cache must not serialize distinct decodes via its global lock."""
    paths = [
        _solid_png(tmp_path / f"img{i}.png", (64, 64), (i, i, i)) for i in range(4)
    ]
    active = 0
    peak = 0
    lock = threading.Lock()
    started = threading.Event()
    release = threading.Event()

    def slow_decoder(path: Path) -> tuple[int, int, bytes]:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            if active == 2:
                started.set()
        release.wait(timeout=5)
        with lock:
            active -= 1
        from app.batching import decode_original_rgb

        return decode_original_rgb(path)

    cache = ImageCache(max_bytes=10_000_000, decoder=slow_decoder)
    errors: list[BaseException] = []

    def worker(p: Path) -> None:
        try:
            cache.load_rgb(p)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(p,)) for p in paths[:2]]
    for t in threads:
        t.start()
    assert started.wait(timeout=5), "two different decodes ran concurrently"
    release.set()
    for t in threads:
        t.join(timeout=10)
    assert not errors
    assert peak == 2


def test_same_name_replacement_is_read_as_new_content(tmp_path: Path):
    p = _solid_png(tmp_path / "replace.png", (128, 128), (255, 0, 0))
    cache = ImageCache(max_bytes=10_000_000)
    _, _, red = cache.load_rgb(p)
    assert red[:3] == b"\xff\x00\x00"  # first RGB pixel

    # Replace under the same basename with entirely different content.
    _solid_png(p, (128, 128), (0, 0, 255))
    _, _, blue = cache.load_rgb(p)
    assert blue[:3] == b"\x00\x00\xff"
    assert cache.stats()["decode_attempts"] == 2
    assert cache.stats()["entries"] == 1  # stale entry replaced, not duplicated


def test_bad_file_attempts_then_repair_succeeds(tmp_path: Path):
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(b"\xff\xd8\xff\xe0not-a-real-jpeg" + b"\x00" * 64)
    cache = ImageCache(max_bytes=10_000_000)
    with pytest.raises((OSError, ValueError)):
        cache.load_rgb(bad)
    assert cache.stats()["decode_attempts"] == 1
    assert cache.stats()["entries"] == 0

    _solid_png(bad, (256, 256), (11, 22, 33))  # valid bytes under same name
    w, h, rgb = cache.load_rgb(bad)
    assert (w, h) == (256, 256) and len(rgb) == 256 * 256 * 3
    assert cache.stats()["decode_attempts"] == 2
    assert cache.stats()["cache_bytes"] == 256 * 256 * 3


# ------------------------------------------------- engine + manager wiring


def test_build_batch_with_cache_matches_direct_and_reuses(sample_dir: Path):
    cache = ImageCache(max_bytes=64 * 1024 * 1024)
    direct = build_batch(sample_dir, seed=42, batch_size=3, batch_idx=0)
    cached = build_batch(
        sample_dir, seed=42, batch_size=3, batch_idx=0, cache=cache
    )
    assert [i.filename for i in cached.items] == [i.filename for i in direct.items]
    assert cached.sha256 == direct.sha256
    for x, y in zip(cached.items, direct.items):
        assert x.png_bytes == y.png_bytes
        assert (x.left, x.top) == (y.left, y.top)
    # The three originals of this batch were decoded exactly once.
    st = cache.stats()
    assert st["decode_attempts"] == 3
    assert st["cache_bytes"] == sum(
        Image.open(sample_dir / i.filename).size[0]
        * Image.open(sample_dir / i.filename).size[1]
        * 3
        for i in cached.items
    )


def test_two_sessions_different_seeds_share_service_cache(
    sample_dir: Path, tmp_path: Path
):
    store = Store(tmp_path / "progress.db")
    mgr = PrefetchManager(store, sample_dir)
    try:
        s1, _ = mgr.get_or_create_session(seed=42, batch_size=3)
        s2, _ = mgr.get_or_create_session(seed=7, batch_size=3)
        assert s1.session_id != s2.session_id

        # Drain both sessions completely (every sample is used once per
        # session, so all 10 originals are requested by both seeds).
        for meta in (s1, s2):
            total = meta.total
            for idx in range(total):
                batch = mgr.get_next_batch(meta.session_id)
                assert batch.batch_idx == idx
                mgr.confirm(meta.session_id, idx)

        st = mgr.image_cache.stats()
        assert st["decode_attempts"] == 10  # each distinct original once
        assert st["entries"] == 10
        assert st["cache_bytes"] == 3_675_696  # sum of w*h*3 over samples/
        # Every repeat request was served by a hit or an in-flight join.
        assert st["cache_hits"] + st["inflight_joins"] == 10  # 20 items - 10 decodes

        info = mgr.debug_slots(s1.session_id)
        assert info is not None
        assert info["image_cache"] == st
        for key in ("decode_attempts", "cache_bytes", "max_bytes", "entries"):
            assert key in info["image_cache"]
    finally:
        mgr.shutdown()
        store.close()


def test_bad_batch_retry_through_manager_uses_repaired_content(
    sample_dir: Path, tmp_path: Path
):
    bad = sample_dir / "broken.jpg"
    bad.write_bytes(b"truncated" * 20)
    store = Store(tmp_path / "progress.db")
    mgr = PrefetchManager(store, sample_dir)
    try:
        meta, _ = mgr.get_or_create_session(seed=11, batch_size=2)
        sid = meta.session_id
        files = sorted(p.name for p in sample_dir.iterdir())
        order = shuffled_order(len(files), 11)
        bad_idx = order.index(files.index("broken.jpg")) // 2
        for idx in range(bad_idx):
            mgr.get_next_batch(sid)
            mgr.confirm(sid, idx)

        with pytest.raises(BadImageError) as exc:
            mgr.get_next_batch(sid)
        assert exc.value.filenames == ["broken.jpg"]
        attempts_after_failure = mgr.image_cache.stats()["decode_attempts"]
        assert attempts_after_failure >= 1

        # Repair under the same name; the cache must validate the new file
        # signature and decode fresh, then the same batch succeeds.
        Image.new("RGB", (256, 256), (10, 20, 30)).save(bad, format="PNG")
        ok = mgr.get_next_batch(sid)
        assert ok.batch_idx == bad_idx
        assert mgr.get_meta(sid).next_batch == bad_idx
        assert mgr.image_cache.stats()["decode_attempts"] > attempts_after_failure
    finally:
        mgr.shutdown()
        store.close()


def test_http_debug_exposes_global_cache_counters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The existing /sessions/{id}/debug route carries the service-wide cache
    counters both nested under image_cache and as top-level aliases."""
    samples = tmp_path / "samples"
    shutil.copytree(Path(__file__).resolve().parent.parent / "samples", samples)
    monkeypatch.setenv("IMAGE_DIR", str(samples))
    monkeypatch.setenv("DB_PATH", str(tmp_path / "progress.db"))
    monkeypatch.setenv("IMAGE_CACHE_MAX_BYTES", "1048576")

    import app.main as main

    importlib.reload(main)
    with TestClient(main.app) as client:
        r = client.post("/sessions", json={"seed": 42, "batch_size": 3})
        assert r.status_code == 201, r.text
        sid = r.json()["session_id"]
        assert client.get(f"/sessions/{sid}/batches/next").status_code == 200

        dbg = client.get(f"/sessions/{sid}/debug")
        assert dbg.status_code == 200
        body = dbg.json()
        ic = body["image_cache"]
        # Required metrics are present in the nested block...
        assert isinstance(ic["decode_attempts"], int) and ic["decode_attempts"] >= 3
        assert isinstance(ic["cache_bytes"], int) and ic["cache_bytes"] > 0
        assert ic["max_bytes"] == 1_048_576
        assert ic["cache_bytes"] <= ic["max_bytes"] or ic["entries"] == 0
        # ...and mirrored at top level for direct inspection.
        assert body["decode_attempts"] == ic["decode_attempts"]
        assert body["cache_bytes"] == ic["cache_bytes"]
        assert body["max_workers"] == 2
        # Unknown session still 404s on the debug route.
        assert client.get("/sessions/nope/debug").status_code == 404
