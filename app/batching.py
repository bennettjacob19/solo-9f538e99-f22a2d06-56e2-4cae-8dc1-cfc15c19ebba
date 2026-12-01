"""Deterministic batch engine.

Given a fixed image directory, seed and batch size, every batch is fully
deterministic:

* the shuffle order is derived only from (seed, sorted file list);
* the crop box of every image is derived from (seed, batch_idx, index);
* Pillow is used with fixed decode/save parameters, so the produced PNG
  bytes are byte-identical across processes and restarts.

Nothing in this module touches the database or the network.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image, UnidentifiedImageError

if TYPE_CHECKING:
    from .image_cache import ImageCache

# Fixed output geometry so the training side gets uniform tensors.
CROP_SIZE = 224
# Pillow save parameters are pinned so output bytes do not depend on the
# Pillow version's default settings.
PNG_SAVE_KWARGS: dict[str, object] = {"compress_level": 6, "optimize": False}

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff"}

# Exceptions that mean "this file is not a usable image": the batch engine
# collects the offending filenames and reports them via BadImageError.
DECODE_ERRORS = (UnidentifiedImageError, OSError, ValueError)


class BadImageError(Exception):
    """One or more images in the batch could not be decoded.

    ``filenames`` lists every offending file (basename only) so the caller
    can report them to the training side without advancing the cursor.
    """

    def __init__(self, filenames: list[str]):
        self.filenames = filenames
        super().__init__(f"bad images: {', '.join(filenames)}")


@dataclass(frozen=True)
class BatchItem:
    filename: str
    width: int
    height: int
    left: int
    top: int
    sha256: str
    png_bytes: bytes


@dataclass(frozen=True)
class BatchResult:
    batch_idx: int
    items: list[BatchItem]
    sha256: str


def list_image_files(image_dir: Path) -> list[Path]:
    """Return image files sorted by name; sorting removes FS readdir jitter."""
    return sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def manifest_hex(image_dir: Path) -> str:
    """Stable fingerprint of the sample set (names + sizes, sorted)."""
    entries = [f"{p.name}:{p.stat().st_size}" for p in list_image_files(image_dir)]
    return hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()


def shuffled_order(num_images: int, seed: int) -> list[int]:
    """Deterministic permutation of ``range(num_images)`` for the seed."""
    rng = random.Random(seed)
    order = list(range(num_images))
    rng.shuffle(order)
    return order


def plan_batches(num_images: int, batch_size: int) -> list[tuple[int, int]]:
    """Split image indices into (start, end) ranges; the last batch may be short."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return [
        (start, min(start + batch_size, num_images))
        for start in range(0, num_images, batch_size)
    ]


def _crop_rng(seed: int, batch_idx: int, index: int) -> random.Random:
    # Independent stream per image slot so adding/removing other batches
    # never perturbs an existing crop.
    return random.Random(f"crop:{seed}:{batch_idx}:{index}")


def decode_original_rgb(path: Path) -> tuple[int, int, bytes]:
    """Decode an original image to ``(width, height, raw RGB bytes)``.

    This is the same fixed decode sequence the engine always used
    (``Image.open`` -> ``load()`` -> ``convert("RGB")``).  The raw RGB
    payload is what the shared cache retains and accounts for; every crop
    reconstructs an independent ``PIL.Image`` from those bytes, so worker
    threads never mutate a shared image object.
    """
    with Image.open(path) as im:
        im.load()  # force decode now so corrupt files raise here
        rgb = im.convert("RGB")
        return rgb.width, rgb.height, rgb.tobytes()


def crop_rgb_to_png(
    rgb: bytes, width: int, height: int, left: int, top: int
) -> bytes:
    """Crop the pinned 224x224 box from raw RGB and encode deterministic PNG."""
    original = Image.frombytes("RGB", (width, height), rgb)
    cropped = original.crop((left, top, left + CROP_SIZE, top + CROP_SIZE))
    buf = BytesIO()
    cropped.save(buf, format="PNG", **PNG_SAVE_KWARGS)
    return buf.getvalue()


def build_batch(
    image_dir: Path,
    *,
    seed: int,
    batch_size: int,
    batch_idx: int,
    build_delay: float = 0.0,
    cache: ImageCache | None = None,
) -> BatchResult:
    """Build one batch deterministically.

    When ``cache`` is given, original images are decoded through the shared
    :class:`~app.image_cache.ImageCache` (cross-batch reuse and single-flight
    coalescing); otherwise every image is decoded directly, which is the
    pre-optimization behaviour and remains byte-identical.

    Raises :class:`BadImageError` (with all bad filenames in the batch)
    instead of returning partial data. The caller is expected to retry the
    same batch after the files are repaired.
    """
    files = list_image_files(image_dir)
    if not files:
        raise BadImageError([])
    order = shuffled_order(len(files), seed)
    spans = plan_batches(len(files), batch_size)
    if not 0 <= batch_idx < len(spans):
        raise IndexError(f"batch_idx {batch_idx} out of range (0..{len(spans) - 1})")

    start, end = spans[batch_idx]
    slots = order[start:end]

    bad: list[str] = []
    items: list[BatchItem] = []
    for index, file_idx in enumerate(slots):
        path = files[file_idx]
        rng = _crop_rng(seed, batch_idx, index)
        try:
            if cache is not None:
                width, height, rgb = cache.load_rgb(path)
            else:
                width, height, rgb = decode_original_rgb(path)
        except DECODE_ERRORS:
            # Corrupt/truncated/unsupported file (or a file that vanished):
            # report the basename; the batch is retried after repair.
            bad.append(path.name)
            continue
        if width < CROP_SIZE or height < CROP_SIZE:
            bad.append(path.name)
            continue
        left = rng.randrange(0, width - CROP_SIZE + 1)
        top = rng.randrange(0, height - CROP_SIZE + 1)
        try:
            png = crop_rgb_to_png(rgb, width, height, left, top)
        except DECODE_ERRORS:
            bad.append(path.name)
            continue
        items.append(
            BatchItem(
                filename=path.name,
                width=width,
                height=height,
                left=left,
                top=top,
                sha256=hashlib.sha256(png).hexdigest(),
                png_bytes=png,
            )
        )

    if bad:
        raise BadImageError(sorted(set(bad)))

    if build_delay:
        # Test hook: simulate slow augmentation so prefetch ordering can be
        # exercised deterministically. Never enabled in normal operation.
        import time

        time.sleep(build_delay)

    digest = hashlib.sha256(
        b"|".join(item.sha256.encode("ascii") for item in items)
    ).hexdigest()
    return BatchResult(batch_idx=batch_idx, items=items, sha256=digest)


def total_batches(image_dir: Path, batch_size: int) -> int:
    return len(plan_batches(len(list_image_files(image_dir)), batch_size))
