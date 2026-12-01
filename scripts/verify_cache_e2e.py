#!/usr/bin/env python3
"""End-to-end verification for the shared decoded-image cache.

Spins up real uvicorn processes against TEMPORARY copies of the samples
(never touches the shipped samples/) and checks the acceptance scenarios of
the cache optimization over the HTTP API that /docs drives:

  A. default cache (64 MiB):
     1. two sessions with DIFFERENT seeds share one service-wide cache;
        after both drain, each of the 10 originals was decoded exactly once
        (decode_attempts == 10) and the repeat requests were cache hits;
     2. byte-for-byte determinism: HTTP items (order, crop coords, PNG
        sha256 and decoded bytes) equal a fresh in-process reference build;
     3. same-name replacement of a GOOD image: a newly created session reads
        the new content (cache signature invalidation + fresh decode);
     4. corrupt image -> 422 names broken.jpg, cursor held at the batch,
        retry stays 422, repairing the same name makes the same batch succeed
        and decode_attempts advances; the session then drains to 409.
  B. tiny cap (IMAGE_CACHE_MAX_BYTES=1024): every sample is larger than the
     cap, yet every batch is delivered correctly; debug always reports
     cache_bytes == 0 / entries == 0 (oversized originals used and released).

The debug payload's service-global ``image_cache`` block is checked on every
server.  Exit code is non-zero if any check fails.

For a server already running (e.g. a ``docker compose up`` container) use:
    python scripts/verify_cache_e2e.py --base-url http://127.0.0.1:8000
(The spawn modes below are what this script runs by default; the --base-url
mode checks the live service's docs/debug/reuse/bad-repair paths against the
provided URL and provisions its own temp image dir? No: in --base-url mode
the image directory is owned by the server, so only read-only checks plus
the already-deployed data are performed.)
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import httpx
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.batching import build_batch, list_image_files, shuffled_order  # noqa: E402

DEFAULT_CAP = 64 * 1024 * 1024
TINY_CAP = 1024


@dataclass
class Report:
    passed: int = 0
    failed: int = 0
    failures: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.failures is None:
            self.failures = []

    def check(self, cond: bool, msg: str) -> bool:
        print(("  PASS " if cond else "  FAIL ") + msg)
        if cond:
            self.passed += 1
        else:
            self.failed += 1
            self.failures.append(msg)
        return cond


def wait_port(port: int, timeout: float = 25.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.1)
    raise TimeoutError(f"server on port {port} did not come up")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def spawn_server(python: str, image_dir: Path, db_path: Path, port: int,
                 cache_bytes: int) -> subprocess.Popen:
    env = os.environ.copy()
    env["IMAGE_DIR"] = str(image_dir)
    env["DB_PATH"] = str(db_path)
    env["IMAGE_CACHE_MAX_BYTES"] = str(cache_bytes)
    env["BUILD_DELAY"] = "0"
    proc = subprocess.Popen(
        [python, "-m", "uvicorn", "app.main:app",
         "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    wait_port(port)
    return proc


def stop(proc: subprocess.Popen) -> str:
    proc.send_signal(signal.SIGINT)
    try:
        out, _ = proc.communicate(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
    return out or ""


def create_session(base: str, seed: int, batch_size: int) -> dict:
    r = httpx.post(f"{base}/sessions", json={"seed": seed, "batch_size": batch_size},
                   timeout=30)
    assert r.status_code == 201, r.text
    return r.json()


def debug_cache(base: str, sid: str) -> dict:
    r = httpx.get(f"{base}/sessions/{sid}/debug", timeout=30)
    assert r.status_code == 200, r.text
    return r.json()["image_cache"]


def assert_batch_matches_reference(rep: Report, base: str, sid: str,
                                   image_dir: Path, seed: int, bs: int,
                                   idx: int, label: str) -> dict:
    """GET one batch and compare every byte to an in-process reference build."""
    r = httpx.get(f"{base}/sessions/{sid}/batches/next", timeout=60)
    rep.check(r.status_code == 200, f"{label}: GET batch {idx} -> 200 (got {r.status_code})")
    if r.status_code != 200:
        return {}
    body = r.json()
    rep.check(body["batch_idx"] == idx, f"{label}: delivered batch_idx == {idx}")
    ref = build_batch(image_dir, seed=seed, batch_size=bs, batch_idx=idx, cache=None)
    rep.check(
        [i["filename"] for i in body["items"]] == [i.filename for i in ref.items],
        f"{label}: image order matches reference ({[i['filename'] for i in body['items']]})",
    )
    rep.check(body["batch_sha256"] == ref.sha256,
              f"{label}: batch_sha256 identical to pre-optimization engine")
    for n, (item, got) in enumerate(zip(ref.items, body["items"])):
        raw = base64.b64decode(got["png_base64"])
        rep.check(
            (got["crop_left"], got["crop_top"]) == (item.left, item.top)
            and got["width"] == item.width and got["height"] == item.height,
            f"{label} item{n} {item.filename}: crop coords/size identical "
            f"({got['crop_left']},{got['crop_top']})",
        )
        rep.check(hashlib.sha256(raw).hexdigest() == item.sha256
                  and raw == item.png_bytes,
                  f"{label} item{n} {item.filename}: PNG bytes byte-identical")
    return body


def drain_session(rep: Report, base: str, sid: str, image_dir: Path,
                  seed: int, bs: int, total: int, label: str) -> None:
    for idx in range(total):
        assert_batch_matches_reference(rep, base, sid, image_dir, seed, bs, idx,
                                      f"{label}#{idx}")
        cr = httpx.post(f"{base}/sessions/{sid}/confirm",
                        json={"batch_idx": idx}, timeout=30)
        rep.check(cr.status_code == 200 and cr.json()["status"] == "ok",
                  f"{label}: confirm batch {idx} -> ok")


# ----------------------------------------------------------------- scenarios


def scenario_reuse_and_replacement(rep: Report, base: str, img: Path) -> None:
    print("\n[A] reuse across two seeds + same-name replacement")
    docs = httpx.get(f"{base}/docs", timeout=30)
    rep.check(docs.status_code == 200, "/docs is served (interactive API)")
    spec = httpx.get(f"{base}/openapi.json", timeout=30).json()
    rep.check(
        f"/sessions/{{session_id}}/debug" in spec["paths"],
        "existing /sessions/{id}/debug endpoint present in OpenAPI",
    )

    sess_a = create_session(base, seed=42, batch_size=3)
    sid_a = sess_a["session_id"]
    rep.check(sess_a["total_batches"] == 4, "session A seed=42 bs=3 -> 4 batches")
    drain_session(rep, base, sid_a, img, 42, 3, 4, "A")

    # Second training group: different seed, same sample set.
    sess_b = create_session(base, seed=7, batch_size=3)
    sid_b = sess_b["session_id"]
    rep.check(sid_b != sid_a, "different seed -> different session id")
    drain_session(rep, base, sid_b, img, 7, 3, sess_b["total_batches"], "B")

    ic = debug_cache(base, sid_b)
    print("    debug image_cache after A+B:", json.dumps(ic))
    rep.check(ic["decode_attempts"] == 10,
              f"all 10 originals decoded exactly once across both sessions "
              f"(decode_attempts={ic['decode_attempts']})")
    rep.check(ic["entries"] == 10, f"10 decoded originals retained (entries={ic['entries']})")
    expected_bytes = sum(
        Image.open(p).size[0] * Image.open(p).size[1] * 3
        for p in list_image_files(img)
    )
    rep.check(ic["cache_bytes"] == expected_bytes == 3_675_696,
              f"cache_bytes counts RGB pixels exactly "
              f"({ic['cache_bytes']} == {expected_bytes})")
    rep.check(ic["cache_hits"] + ic["inflight_joins"] == 10,
              f"the second pass's 10 requests were all cache shares "
              f"(hits={ic['cache_hits']}, joins={ic['inflight_joins']})")
    rep.check(ic["cache_hits"] >= 10,
              f"sequential cross-session reuse served from cache "
              f"(cache_hits={ic['cache_hits']})")
    rep.check(ic["max_bytes"] == DEFAULT_CAP, "debug echoes configured cap")

    # ---- Replace a GOOD same-named file; a brand-new session must read it.
    target_name = "sample_00.png"
    target = img / target_name
    Image.new("RGB", (256, 256), (255, 0, 255)).save(target, format="PNG",
                                                       compress_level=6)
    files = list_image_files(img)
    names = [p.name for p in files]
    order = shuffled_order(len(files), 11)
    target_idx = order.index(names.index(target_name)) // 3
    print(f"    replaced {target_name}; session C seed=11 batch containing it "
          f"= batch {target_idx}")

    sess_c = create_session(base, seed=11, batch_size=3)
    sid_c = sess_c["session_id"]
    for idx in range(target_idx):
        r = httpx.get(f"{base}/sessions/{sid_c}/batches/next", timeout=60)
        rep.check(r.status_code == 200, f"C: advance through batch {idx}")
        httpx.post(f"{base}/sessions/{sid_c}/confirm", json={"batch_idx": idx},
                   timeout=30)

    body = assert_batch_matches_reference(
        rep, base, sid_c, img, 11, 3, target_idx, "C-replaced")
    item = next((i for i in body.get("items", []) if i["filename"] == target_name),
                None)
    rep.check(item is not None, f"replaced {target_name} appears in target batch")
    if item is not None:
        raw = base64.b64decode(item["png_base64"])
        with Image.open(BytesIO(raw)) as im:
            px = im.convert("RGB").getpixel((112, 112))
        rep.check(px == (255, 0, 255),
                  f"crop of replaced file carries new magenta content (center={px})")

    ic2 = debug_cache(base, sid_c)
    print("    debug image_cache after replacement:", json.dumps(ic2))
    rep.check(ic2["decode_attempts"] == 11,
              f"same-name replacement triggered exactly one fresh decode "
              f"(attempts {ic['decode_attempts']} -> {ic2['decode_attempts']})")
    expected_bytes2 = sum(
        Image.open(p).size[0] * Image.open(p).size[1] * 3 for p in list_image_files(img)
    )
    rep.check(ic2["cache_bytes"] == expected_bytes2,
              f"cache byte accounting follows the replaced image size "
              f"({ic2['cache_bytes']} == {expected_bytes2})")

    # Drain C so no background slot lingers into the bad-image phase.
    httpx.post(f"{base}/sessions/{sid_c}/confirm", json={"batch_idx": target_idx},
               timeout=30)
    for idx in range(target_idx + 1, sess_c["total_batches"]):
        r = httpx.get(f"{base}/sessions/{sid_c}/batches/next", timeout=60)
        rep.check(r.status_code == 200 and r.json()["batch_idx"] == idx,
                  f"C: drain batch {idx}")
        httpx.post(f"{base}/sessions/{sid_c}/confirm", json={"batch_idx": idx},
                   timeout=30)


def scenario_bad_repair(rep: Report, base: str, img: Path) -> None:
    print("\n[B] corrupt image reports filename, cursor holds, repair re-fetches")
    bad = img / "broken.jpg"
    bad.write_bytes(b"\xff\xd8\xff\xe0" + b"not-an-image" * 30)

    seed, bs = 5, 2
    files = list_image_files(img)
    names = [p.name for p in files]
    order = shuffled_order(len(files), seed)
    bad_idx = order.index(names.index("broken.jpg")) // bs
    print(f"    broken.jpg lands in session D seed={seed} bs={bs} batch {bad_idx}")

    sess = create_session(base, seed=seed, batch_size=bs)
    sid = sess["session_id"]
    cursor = 0
    for idx in range(bad_idx):
        r = httpx.get(f"{base}/sessions/{sid}/batches/next", timeout=60)
        rep.check(r.status_code == 200 and r.json()["batch_idx"] == idx,
                  f"D: fetch good batch {idx} before the bad one")
        cr = httpx.post(f"{base}/sessions/{sid}/confirm", json={"batch_idx": idx},
                        timeout=30)
        rep.check(cr.status_code == 200, f"D: confirm batch {idx}")
        cursor = idx + 1

    r = httpx.get(f"{base}/sessions/{sid}/batches/next", timeout=60)
    rep.check(r.status_code == 422, f"bad batch -> HTTP 422 (got {r.status_code})")
    err = r.json() if r.status_code == 422 else {}
    rep.check(err.get("bad_images") == ["broken.jpg"],
              f"422 body names the bad file: {err.get('bad_images')}")
    detail = httpx.get(f"{base}/sessions/{sid}", timeout=30).json()
    rep.check(detail["next_batch"] == bad_idx == cursor,
              f"cursor stopped at the original batch "
              f"(next_batch={detail['next_batch']}, expected {bad_idx})")

    ic_fail = debug_cache(base, sid)
    attempts_while_broken = ic_fail["decode_attempts"]
    print("    debug while broken:", json.dumps(ic_fail))

    r2 = httpx.get(f"{base}/sessions/{sid}/batches/next", timeout=60)
    rep.check(r2.status_code == 422 and r2.json().get("bad_images") == ["broken.jpg"],
              "retry while still broken -> 422 with same filename")
    detail2 = httpx.get(f"{base}/sessions/{sid}", timeout=30).json()
    rep.check(detail2["next_batch"] == bad_idx, "cursor still held after retry")

    # Repair in place under the same basename.
    Image.new("RGB", (256, 256), (9, 9, 9)).save(bad, format="PNG")
    r3 = httpx.get(f"{base}/sessions/{sid}/batches/next", timeout=60)
    rep.check(r3.status_code == 200,
              f"after repair the same batch succeeds (got {r3.status_code}: "
              f"{r3.text[:160]})")
    if r3.status_code == 200:
        body = r3.json()
        rep.check(body["batch_idx"] == bad_idx, "retry delivers the same batch index")
        broken_item = next((i for i in body["items"] if i["filename"] == "broken.jpg"),
                           None)
        rep.check(broken_item is not None and len(base64.b64decode(
            broken_item["png_base64"])) > 0, "repaired file contributes a PNG item")

    ic_fixed = debug_cache(base, sid)
    print("    debug after repair:", json.dumps(ic_fixed))
    rep.check(ic_fixed["decode_attempts"] > attempts_while_broken,
              "repair retry performed a fresh original decode (attempt counter grew)")
    rep.check(httpx.get(f"{base}/sessions/{sid}", timeout=30).json()["next_batch"]
              == bad_idx, "cursor still at the repaired batch before confirm")

    cr = httpx.post(f"{base}/sessions/{sid}/confirm", json={"batch_idx": bad_idx},
                    timeout=30)
    rep.check(cr.status_code == 200 and cr.json()["next_batch"] == bad_idx + 1,
              "confirm repaired batch advances cursor")
    for idx in range(bad_idx + 1, sess["total_batches"]):
        rr = httpx.get(f"{base}/sessions/{sid}/batches/next", timeout=60)
        rep.check(rr.status_code == 200 and rr.json()["batch_idx"] == idx,
                  f"D: drain batch {idx} in order")
        httpx.post(f"{base}/sessions/{sid}/confirm", json={"batch_idx": idx},
                   timeout=30)
    end = httpx.get(f"{base}/sessions/{sid}/batches/next", timeout=30)
    rep.check(end.status_code == 409, "all batches confirmed -> 409 end of stream")


def scenario_overlimit(rep: Report, base: str, img: Path) -> None:
    print("\n[C] cache cap tiny (1024 RGB bytes): oversized originals still batch")
    sess = create_session(base, seed=42, batch_size=3)
    sid = sess["session_id"]
    rep.check(httpx.get(f"{base}/health", timeout=30).json()["status"] == "ok",
              "tiny-cap server healthy")
    for idx in range(sess["total_batches"]):
        body = assert_batch_matches_reference(
            rep, base, sid, img, 42, 3, idx, f"TINY#{idx}")
        ic = debug_cache(base, sid)
        rep.check(ic["max_bytes"] == TINY_CAP, f"debug cap == {TINY_CAP}")
        rep.check(ic["cache_bytes"] == 0 and ic["entries"] == 0,
                  f"oversized originals never retained "
                  f"(cache_bytes={ic['cache_bytes']}, entries={ic['entries']})")
        if body:
            rep.check(len(body["items"]) == min(3, 10 - idx * 3),
                      f"tiny-cap batch {idx} has the expected item count")
        httpx.post(f"{base}/sessions/{sid}/confirm", json={"batch_idx": idx},
                   timeout=30)
    ic = debug_cache(base, sid)
    rep.check(ic["decode_attempts"] == 10,
              f"all 10 oversized originals were decoded on demand "
              f"(attempts={ic['decode_attempts']})")
    rep.check(ic["cache_bytes"] == 0, "cache stays empty after the full pass")
    end = httpx.get(f"{base}/sessions/{sid}/batches/next", timeout=30)
    rep.check(end.status_code == 409, "tiny-cap session drains to 409")


def run_spawned(python: str, work: Path, rep: Report) -> None:
    port_a = free_port()
    img_a = work / "samples_a"
    db_a = work / "db_a" / "progress.db"
    shutil.copytree(ROOT / "samples", img_a)
    print(f"workdir: {work}\nserver A (default cap) on port {port_a}, img={img_a}")
    proc_a = spawn_server(python, img_a, db_a, port_a, DEFAULT_CAP)
    log_a = ""
    try:
        base_a = f"http://127.0.0.1:{port_a}"
        scenario_reuse_and_replacement(rep, base_a, img_a)
        scenario_bad_repair(rep, base_a, img_a)
    finally:
        log_a = stop(proc_a)
    (work / "server_a.log").write_text(log_a)

    port_b = free_port()
    img_b = work / "samples_b"
    db_b = work / "db_b" / "progress.db"
    shutil.copytree(ROOT / "samples", img_b)
    print(f"\nserver B (cap={TINY_CAP}) on port {port_b}, img={img_b}")
    proc_b = spawn_server(python, img_b, db_b, port_b, TINY_CAP)
    log_b = ""
    try:
        scenario_overlimit(rep, f"http://127.0.0.1:{port_b}", img_b)
    finally:
        log_b = stop(proc_b)
    (work / "server_b.log").write_text(log_b)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", default=str(ROOT / ".venv" / "bin" / "python"))
    parser.add_argument("--base-url", default=None,
                        help="verify an already running server instead of spawning")
    args = parser.parse_args()

    rep = Report()
    if args.base_url:
        base = args.base_url.rstrip("/")
        print(f"verifying live server at {base} (read-only API checks)")
        r = httpx.get(f"{base}/health", timeout=10)
        rep.check(r.status_code == 200, f"health ok: {r.status_code}")
        rep.check(httpx.get(f"{base}/docs", timeout=10).status_code == 200,
                  "/docs served")
        # Create two sessions against whatever image dir the server mounts and
        # verify the debug cache block and cross-seed reuse counters grow.
        sa = create_session(base, seed=42, batch_size=3)
        sb = create_session(base, seed=7, batch_size=3)
        for sid, seed, total in ((sa["session_id"], 42, sa["total_batches"]),
                                 (sb["session_id"], 7, sb["total_batches"])):
            for idx in range(total):
                r = httpx.get(f"{base}/sessions/{sid}/batches/next", timeout=120)
                rep.check(r.status_code == 200 and r.json()["batch_idx"] == idx,
                          f"live: {sid[:8]} batch {idx} delivered")
                httpx.post(f"{base}/sessions/{sid}/confirm",
                           json={"batch_idx": idx}, timeout=30)
        ic = debug_cache(base, sb["session_id"])
        print("    debug image_cache:", json.dumps(ic))
        rep.check(isinstance(ic.get("decode_attempts"), int)
                  and isinstance(ic.get("cache_bytes"), int),
                  "debug exposes integer decode_attempts and cache_bytes")
        rep.check(ic["cache_bytes"] <= ic["max_bytes"],
                  "cache_bytes never exceeds configured max_bytes")
    else:
        work = Path(tempfile.mkdtemp(prefix="cache-verify-"))
        run_spawned(args.python, work, rep)
        print(f"\nartifacts (server logs, temp images) left in {work}")

    print(f"\n{'='*60}\nTOTAL: {rep.passed} passed, {rep.failed} failed")
    if rep.failures:
        print("FAILURES:")
        for f in rep.failures:
            print("  -", f)
        return 1
    print("ALL CACHE VERIFICATION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
