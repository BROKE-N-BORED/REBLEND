"""Texture memory maths and the on-disk texture cache (TX2).

The viewport uploads two kinds of texture — the user's image maps
and the built-in procedural styles — and both used to be rebuilt
from scratch every launch: a big PNG decoded, downscaled and
flipped again, a wood style baked pixel by pixel in Python again.
This module is the shared half of not doing that twice:

- The measured graphics-memory maths. A texture with mipmaps is
  not just its base level: every halved level down to 1x1 is really
  on the card, about a third again on top, so gpu_texture_bytes
  sums the whole chain. That is the number the viewport tracks and
  the Image maps dialog shows — never the file size, never the
  base level dressed up as the whole cost.
- The anisotropy the quality ladder asks for. Full quality asks
  for the card's own measured maximum (no invented ceiling); the
  cheaper rungs ask for less, and the cheapest asks for none.
- A disk cache of upload-ready images under the user's cache
  folder. One file per image: a small header (size, the original
  size, whether the hardware limit shrank the upload, and a
  SHA-256 of the payload) in front of the raw RGBA pixels under
  light zlib. Raw pixels, not a PNG re-encode: the cache is there
  to skip decoding, and measured in the sandbox a 2048x2048 image
  wrote in about a third of the PNG time at a similar size. Zlib
  at all because raw RGBA is 64 MiB for one 4K map, and a cache
  must not quietly eat the disk. The user's originals are never
  written, resized, or re-encoded — a cache file is a copy the
  program made for itself, and clearing the cache touches nothing
  else.

Cache identity is content, not a path or a timestamp. An image map
is keyed by the SHA-256 of its file's bytes (plus the quality
bucket, the hardware limit, and this format's version), so the
same picture in two folders, or serving two roles, is one cache
file, and an edited picture is a different key by construction —
there is no stale entry to invalidate. A procedural style is keyed
by everything the bake read (style, merged knobs, bond, size, and
the colour for the colour image only). A corrupt or truncated
cache file fails its header or its hash and reads as a miss, so it
is rebuilt and replaced; an unwritable cache folder simply means
no cache, never a crash and never a refusal to draw. Nothing here
caps anything: a huge map caches huge, and the measured size is
shown in the dialog with a button to clear it.

No Qt at import time — the maths and the file format stay testable
headless. The two functions that touch a QImage or ask Qt where the
user's cache folder is import it locally.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
import zlib

# Where the cache lives can be pointed elsewhere — tests use this
# so they never touch the real cache, and a user with a small home
# partition can too. Set to an empty string, the disk cache is off
# entirely (the graphics-card cache still works).
CACHE_DIR_ENV_VAR = "REBLEND_TEXTURE_CACHE_DIR"

# The cache file format. The version rides in every cache key as
# well as every header, so a format change orphans the old files
# (they stop being asked for, and Clear still removes them) rather
# than misreading them.
CACHE_VERSION = 1
_MAGIC = b"RBTX2\x00\x00\x00"
_SUFFIX = ".rbtx"
# magic, version, width, height, original width, original height,
# flags, payload length, SHA-256 of the compressed payload.
_HEADER = struct.Struct("<8sIIIIIIQ32s")
_FLAG_HARDWARE_LIMITED = 1

# Anisotropic filtering per quality level (viewport.QUALITY_LEVELS
# has six rungs), as what to ask for before the card's own maximum
# clamps it. None at level 0 means the card's measured maximum
# itself. The pairs match the upload buckets (levels 1-2 share an
# upload, 3-4 share one), so a cached texture never carries one
# rung's filtering onto the other. The last rung is the emergency
# one — shadows off, half render scale — so it asks for none.
_ANISOTROPY = (None, 8.0, 8.0, 4.0, 4.0, 1.0)


def mip_level_count(width, height):
    """How many mip levels a texture of this size has, base level
    included: halving (floor, never below 1) until both sides are
    1, which is what OpenGL generates and what Qt reports back as
    mipLevels(). A size at or below zero has no texture, so 0."""
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        return 0
    return max(width, height).bit_length()


def gpu_texture_bytes(width, height, mipmaps=True):
    """Measured graphics memory for one RGBA texture: four bytes a
    pixel for the base level, plus every mip level when mipmaps is
    on (each side halved with floor, never below 1, down to 1x1 —
    the chain OpenGL really allocates, non-power-of-two sizes
    included). The shared missing-image checker is the one caller
    that passes mipmaps=False: it is uploaded without them on
    purpose, so its squares stay squares."""
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        return 0
    total = 0
    while True:
        total += width * height * 4
        if not mipmaps or (width == 1 and height == 1):
            return total
        width = max(1, width // 2)
        height = max(1, height // 2)


def anisotropy_for_quality(level, hardware_max):
    """The anisotropic filtering to ask for at a viewport quality
    level, given the card's measured maximum: the maximum itself
    at level 0 (full quality and every export — no invented
    ceiling), less on the cheaper rungs, 1.0 (none) on the last.
    A card without the extension reports a maximum of 1.0, so every
    level honestly gets 1.0. A level outside the ladder clamps to
    its nearest rung."""
    try:
        level = int(level)
    except (TypeError, ValueError):
        level = 0
    level = max(0, min(len(_ANISOTROPY) - 1, level))
    hardware_max = max(1.0, float(hardware_max or 1.0))
    wanted = _ANISOTROPY[level]
    return hardware_max if wanted is None else min(wanted, hardware_max)


def file_stamp(stat):
    """The fast identity of a file on disk, from one os.stat: device,
    inode, size, and the modification and change times in
    nanoseconds. This is what the viewport checks on every paint,
    so it has to be one stat and no reading — but it is a wider
    stamp than mtime and size on purpose. Rewriting a file moves
    its change time even when the writer puts the modification time
    back and the size happens to match, and replacing it moves the
    inode, so an ordinary edit can never slip past as the same file.
    Only a stamp the cache has not seen pays for the content hash."""
    return (stat.st_dev, stat.st_ino, stat.st_size,
            stat.st_mtime_ns, stat.st_ctime_ns)


def sha256_file(path):
    """The SHA-256 of a file's bytes, read in chunks so an 8K map
    never sits in memory whole just to be named. Raises OSError
    when the file cannot be read — the caller decides how to say
    so."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_key(parts):
    """One cache file's name for everything a cached image was made
    from: the SHA-256 of a stable JSON spelling of the parts, this
    format's version first. Callers pass plain JSON values (strings,
    numbers, lists, dicts, None); dicts sort by key, so the same
    inputs name the same file whatever order a dict was built in."""
    spelled = json.dumps([CACHE_VERSION] + list(parts),
                         sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True)
    return hashlib.sha256(spelled.encode("utf-8")).hexdigest()


def texture_cache_dir(override=None):
    """The folder the disk cache lives in, or None when it is off.

    An explicit override wins (the viewport's own attribute, which
    tests set); then $REBLEND_TEXTURE_CACHE_DIR; then the user's
    cache folder as Qt names it, under Reblend/textures — the same
    home the style arrows use. An empty override or an empty
    environment value means off. The folder is not created here:
    asking where the cache is (the dialog does, for its size line)
    must not make folders on a machine that never cached anything.
    """
    if override is not None:
        return override or None
    if CACHE_DIR_ENV_VAR in os.environ:
        return os.environ[CACHE_DIR_ENV_VAR] or None
    try:
        from PySide6.QtCore import QStandardPaths
        cache = QStandardPaths.writableLocation(
            QStandardPaths.CacheLocation)
    except Exception:
        cache = ""
    if not cache:
        cache = os.path.join(os.path.expanduser("~"), ".cache")
    # With the application named, Qt's cache location already ends
    # in Reblend; without it, it is the bare ~/.cache.
    if os.path.basename(cache) != "Reblend":
        cache = os.path.join(cache, "Reblend")
    return os.path.join(cache, "textures")


def _cache_path(folder, key):
    return os.path.join(folder, key + _SUFFIX)


def read_cached_image(folder, key):
    """One upload-ready image back from the disk cache, as
    (QImage, meta) — meta carrying "original_size" and
    "hardware_limited" — or None for any kind of miss: no cache, no
    file, a truncated or corrupt file, a header that disagrees with
    its payload, a payload whose hash or decompressed size is not
    what the header promised. A miss is never an error; the caller
    rebuilds the image and the write replaces whatever was there."""
    if not folder:
        return None
    try:
        with open(_cache_path(folder, key), "rb") as fh:
            data = fh.read()
    except OSError:
        return None
    if len(data) < _HEADER.size:
        return None
    (magic, version, width, height, original_w, original_h, flags,
     payload_len, payload_hash) = _HEADER.unpack_from(data)
    if magic != _MAGIC or version != CACHE_VERSION \
            or width <= 0 or height <= 0 \
            or len(data) != _HEADER.size + payload_len:
        return None
    payload = data[_HEADER.size:]
    if hashlib.sha256(payload).digest() != payload_hash:
        return None
    expected = width * height * 4
    try:
        # Bounded decompression: a cache file that somehow expands
        # past its own header is corrupt, not a reason to allocate
        # whatever it asks for.
        raw = zlib.decompressobj().decompress(payload, expected + 1)
    except zlib.error:
        return None
    if len(raw) != expected:
        return None
    from PySide6.QtGui import QImage
    img = QImage(raw, width, height, width * 4,
                 QImage.Format_RGBA8888).copy()
    if img.isNull():
        return None
    return img, {
        "original_size": (original_w or width, original_h or height),
        "hardware_limited": bool(flags & _FLAG_HARDWARE_LIMITED),
    }


def write_cached_image(folder, key, img, original_size=None,
                       hardware_limited=False):
    """Store one upload-ready image in the disk cache. True when it
    landed, False when there is no cache or the folder will not
    take it (unwritable, full, gone) — a cache that cannot write
    is just a slower launch, never a failed draw.

    The pixels are stored as RGBA exactly as uploaded, so what
    comes back is byte for byte what went in. The write is atomic:
    a neighbour temp file, then os.replace, so an interrupted write
    (or two Reblends baking the same style at once) never leaves
    half an image under the real name."""
    if not folder or img is None or img.isNull():
        return False
    from PySide6.QtGui import QImage
    if img.format() != QImage.Format_RGBA8888:
        img = img.convertToFormat(QImage.Format_RGBA8888)
    width, height = img.width(), img.height()
    if img.bytesPerLine() == width * 4:
        raw = bytes(img.constBits())
    else:
        raw = b"".join(bytes(img.constScanLine(y))[:width * 4]
                       for y in range(height))
    payload = zlib.compress(raw, 1)
    original_w, original_h = original_size or (width, height)
    flags = _FLAG_HARDWARE_LIMITED if hardware_limited else 0
    header = _HEADER.pack(
        _MAGIC, CACHE_VERSION, width, height,
        int(original_w), int(original_h), flags, len(payload),
        hashlib.sha256(payload).digest())
    tmp = None
    try:
        os.makedirs(folder, exist_ok=True)
        with tempfile.NamedTemporaryFile(
                dir=folder, prefix=".rbtx-", delete=False) as fh:
            tmp = fh.name
            fh.write(header)
            fh.write(payload)
        os.replace(tmp, _cache_path(folder, key))
        return True
    except OSError:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        return False


def cache_stats(folder):
    """What the disk cache really holds: {"cache_dir", "disk_files",
    "disk_bytes"} — this program's own cache files only, measured
    on the disk right now. A missing folder is an empty cache, not
    an error."""
    files = 0
    total = 0
    if folder:
        try:
            names = os.listdir(folder)
        except OSError:
            names = []
        for name in names:
            if not name.endswith(_SUFFIX):
                continue
            try:
                total += os.path.getsize(os.path.join(folder, name))
            except OSError:
                continue
            files += 1
    return {"cache_dir": folder, "disk_files": files,
            "disk_bytes": total}


def clear_cache(folder):
    """Delete the disk cache's own files and return
    {"removed_files", "removed_bytes"}. Only files with this
    cache's suffix go — never anything else that happens to share
    the folder, and never a user's original image, which was never
    in here. A file that will not delete is skipped, not an error:
    the next clear can have it."""
    removed = 0
    total = 0
    if folder:
        try:
            names = os.listdir(folder)
        except OSError:
            names = []
        for name in names:
            if not name.endswith(_SUFFIX):
                continue
            path = os.path.join(folder, name)
            try:
                size = os.path.getsize(path)
                os.unlink(path)
            except OSError:
                continue
            removed += 1
            total += size
    return {"removed_files": removed, "removed_bytes": total}
