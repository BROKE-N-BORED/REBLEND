"""Materials by picture (P1): real pictures for the wheel.

The wheel used to browse the built-in styles as flat colour dots —
a brown dot for oak, a red-brown dot for brick — so the picture
said nothing the name did not, and two styles with near colours
were twins. This module bakes a small real picture of every style
instead: the style's own procedural pattern, in the colour its
name promises (the F-COLOR look), laid out the way a pick would
lay it out. A style picture is exactly what clicking that style
delivers — the style's defaults, its default layout, its look
colour — because that is what a pick applies (PO1/PO2/PO4). A
layout picture is the selected material's own colour and knobs
under that layout, because that is what a layout pick changes and
nothing else.

The layout pictures run the shader's own layout maths
(shaders.py layoutSample) in Python: the piece arrangement, the
stagger, the joints and the gap darkening are the same maths, and
textures._staircase_piece is the same staircase the shader runs.
One honest difference: the shader's per-piece grain offset comes
from a float sine hash, which is not bit-stable between graphics
drivers, so a picture's per-piece grain offset can differ from the
on-object render in detail. The arrangement — which piece sits
where, which way its grain runs, where the joints fall — is the
same, and that is what a layout choice is.

Pictures are baked lazily, one at a time, never all at a wheel
open: the bank holds them in memory, then in the same on-disk
cache the textures use (texture_cache.py), keyed by content —
style, layout, colour, merged knobs, piece sizes, picture size,
and this module's format version — so a knob change is a new
picture by construction and there is no stale entry to clear by
hand. The cache is measured and clearable from the Image maps
dialog's Clear texture cache button, like every other saved copy:
it deletes only copies the program made. Nothing here caps
anything; a picture that cannot be baked or cached is simply
drawn again next time.

No Qt at import time — Qt comes in locally where a QImage is
actually made, the house pattern, so the key maths stays testable
headless.
"""
from __future__ import annotations

import math
import os

from . import texture_cache as texture_cache_mod
from . import textures

# The bake size for every wheel picture. 96 is big enough that a
# pattern reads — brick courses, marble veins, wood rings all
# survive — and small enough that one bake is a fraction of a
# second of Python (measured in the sandbox: the 20 styles bake
# in about 5 s cold at this size, the slowest single style about
# 0.5 s; the disk cache means that price is paid once per content,
# not once per launch). The ring draws the picture at about 40 px
# and the wheel's large preview at about 104 px, both from this
# one bake.
THUMB_SIZE = 96

# A picture shows one metre of material — the pattern tile's own
# span (PO2) — so a 12 cm board shows about eight rows and a
# 90 cm board about one length, the way the layout will read on a
# real object.
THUMB_SPAN_CM = 100.0

# This module's own format version, riding in every cache key: a
# change to how a picture is baked orphans the old pictures (they
# stop being asked for, and Clear still removes them) rather than
# serving a picture the new code would not have made.
FORMAT_VERSION = 1

_KEY_TAG = "p1-thumb"


def _hex_rgb(value):
    """A "#rrggbb" colour (or an (r, g, b) triple of 0-1 floats)
    as (r, g, b) floats. Anything unreadable is the plain default
    grey — a picture must never crash on a stored colour."""
    if isinstance(value, (tuple, list)) and len(value) == 3:
        try:
            return tuple(max(0.0, min(1.0, float(c))) for c in value)
        except (TypeError, ValueError):
            pass
    text = str(value or "").strip().lstrip("#")
    if len(text) == 6:
        try:
            return tuple(int(text[i:i + 2], 16) / 255.0
                         for i in (0, 2, 4))
        except ValueError:
            pass
    return (0.69, 0.69, 0.69)


def _fract(value):
    return value - math.floor(value)


def _layout_hash(a, b):
    """The shader's per-piece hash (layoutHash): fract of a sine
    product. Python floats are wider than the shader's, so the
    value can differ in its last digits from any one driver's —
    see the module docstring for why that is honest."""
    return _fract(math.sin(a * 127.1 + b * 311.7) * 43758.5453123)


def _layout_edge(f, w):
    """The shader's layoutEdge: 0 at a piece's edge, 1 a distance
    w inside it — the joint line between pieces."""
    def smoothstep(edge0, edge1, x):
        t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
        return t * t * (3.0 - 2.0 * t)
    return smoothstep(0.0, w, f) * smoothstep(1.0, 1.0 - w, f)


def _staircase(x, y, length, width):
    """The shader's layoutStaircase, on textures._staircase_piece:
    (sample u, sample v, gap factor) for a point in the
    herringbone/chevron lattice of pieces `length` long and
    `width` wide (all cm)."""
    piece = textures._staircase_piece(x, y, length, width)
    if piece is None:
        # The coverage proof says this cannot happen; the shader
        # falls back to the plain position, and so does this.
        return (x / 100.0, y / 100.0, 1.0)
    kind, lx, ly, i, j = piece
    if kind == "H":
        edge = _layout_edge(lx / length, 0.5 / length) \
            * _layout_edge(ly / width, 0.5 / width)
        ident = _layout_hash(i, j)
        return (ly / 100.0 + ident, lx / 100.0 + ident * 0.37,
                0.45 + 0.55 * edge)
    edge = _layout_edge(lx / width, 0.5 / width) \
        * _layout_edge(ly / length, 0.5 / length)
    ident = _layout_hash(i + 0.5, j)
    return (lx / 100.0 + ident, ly / 100.0 + ident * 0.37,
            0.45 + 0.55 * edge)


def layout_sample(x, y, mode, width, length):
    """The shader's layoutSample (shaders.py) in Python: a surface
    point in centimetres to (sample u, sample v, gap factor),
    where u and v are in pattern tiles (the baked tile repeats
    every 1.0) and the gap factor darkens a piece's joints to 45%
    at the seam, exactly the shader's mix. Mode is the
    LAYOUT_SHADER_MODES value; sizes are the merged (board width,
    board length) in cm, guarded the way the shader guards them.
    Mode 0 (solid) and mode 6 (the brick tile) pass the point
    through as plain tile coordinates with no gap."""
    w = max(float(width), 1.0)
    length = max(float(length), 1.0)
    if mode in (0, 6):
        return (x / 100.0, y / 100.0, 1.0)
    if mode == 3:
        # Chevron: the staircase in 45-degree-rotated coordinates.
        c = 0.7071067811865476
        return _staircase((x - y) * c, (x + y) * c, length, w)
    if mode == 4:
        return _staircase(x, y, length, w)
    if mode == 5:
        # Slabs: a plain grid, w by L, each slab offset by its hash.
        cell_x = x % w
        cell_y = y % length
        id_x = math.floor(x / w)
        id_y = math.floor(y / length)
        h = _layout_hash(id_x, id_y)
        h2 = _layout_hash(id_x + 13.7, id_y + 7.1)
        edge = _layout_edge(cell_x / w, 0.5 / w) \
            * _layout_edge(cell_y / length, 0.5 / length)
        return (cell_x / 100.0 + h, cell_y / 100.0 + h2,
                0.45 + 0.55 * edge)
    if mode == 2:
        # Blocks: squares of side L holding parallel pieces w
        # wide, running along x in even blocks and along y in odd
        # ones (parquet and basket weave share this mode).
        bx = math.floor(x / length)
        by = math.floor(y / length)
        local_x = x % length
        local_y = y % length
        if (bx + by) % 2 == 0:
            strip = math.floor(local_y / w)
            ly = local_y - strip * w
            h = _layout_hash(bx * 7.0 + strip, by * 7.0)
            h2 = _layout_hash(bx * 7.0 + strip, by * 7.0 + 3.0)
            edge = _layout_edge(local_x / length, 0.5 / length) \
                * _layout_edge(ly / w, 0.5 / w)
            return (ly / 100.0 + h, local_x / 100.0 + h2,
                    0.45 + 0.55 * edge)
        strip = math.floor(local_x / w)
        lx = local_x - strip * w
        h = _layout_hash(bx * 7.0 + strip, by * 7.0 + 1.0)
        h2 = _layout_hash(bx * 7.0 + strip, by * 7.0 + 4.0)
        edge = _layout_edge(lx / w, 0.5 / w) \
            * _layout_edge(local_y / length, 0.5 / length)
        return (lx / 100.0 + h, local_y / 100.0 + h2,
                0.45 + 0.55 * edge)
    # Mode 1 (boards, and strip as narrow boards): rows w tall,
    # alternate rows offset by half a board length.
    row = math.floor(y / w)
    shift = 0.0 if row % 2 == 0 else 0.5 * length
    shifted_x = x + shift
    col = math.floor(shifted_x / length)
    lx = shifted_x - col * length
    ly = y - row * w
    h = _layout_hash(col, row)
    h2 = _layout_hash(col + 13.7, row + 7.1)
    edge = _layout_edge(lx / length, 0.5 / length) \
        * _layout_edge(ly / w, 0.5 / w)
    return (ly / 100.0 + h, lx / 100.0 + h2, 0.45 + 0.55 * edge)


def bake_style_image(style, layout=None, base_color=None,
                     params=None, sizes=None, size=THUMB_SIZE):
    """One style's picture, baked from the pattern itself: a
    QImage `size` px square showing THUMB_SPAN_CM of material.

    With no layout/colour/params given this is the style as a
    pick delivers it — its own defaults and the colour its name
    promises. With them, it is that material under that layout:
    the layout transform runs (layout_sample), and brick's bonds,
    which live in the bake itself, go through pattern_grid's own
    bond path. "none" has no pattern: its picture is the flat
    colour itself, which is the truth about a plain colour."""
    from PySide6.QtGui import QImage
    style = textures.resolve_style(style)
    look = textures.style_look(style)
    if base_color is None and look is not None:
        base_color = look["base_color"]
    base = _hex_rgb(base_color)
    if style == "none":
        img = QImage(size, size, QImage.Format_RGBA8888)
        img.fill(_qcolor(base))
        return img
    layout = textures.resolve_layout(style, layout)
    merged = textures.merged_params(style, params)
    mode = textures.layout_shader_mode(style, layout)
    width, length = textures.merged_layout_size(layout, sizes)
    data = bytearray(size * size * 4)
    if textures.layout_affects_bake(style):
        # Brick: the bond is in the bake (pattern_grid's path).
        grid = textures.pattern_grid(style, size, params=merged,
                                     layout=layout)
        _fill_from_grid(data, grid, base, size)
    elif mode == 0:
        grid = textures.pattern_grid(style, size, params=merged)
        _fill_from_grid(data, grid, base, size)
    else:
        pattern = textures._PATTERNS[style]
        span = THUMB_SPAN_CM
        pos = 0
        for py in range(size):
            y = (py + 0.5) / size * span
            for px in range(size):
                x = (px + 0.5) / size * span
                u, v, gap = layout_sample(x, y, mode, width, length)
                factor = pattern(_fract(u), _fract(v), merged) * gap
                _put_pixel(data, pos, base, factor)
                pos += 4
    img = QImage(bytes(data), size, size, size * 4,
                 QImage.Format_RGBA8888)
    return img.copy()


def _qcolor(rgb):
    from PySide6.QtGui import QColor
    return QColor(int(rgb[0] * 255), int(rgb[1] * 255),
                  int(rgb[2] * 255), 255)


def _put_pixel(data, pos, base, factor):
    for channel in range(3):
        value = base[channel] * factor
        data[pos + channel] = int(max(0.0, min(1.0, value)) * 255)
    data[pos + 3] = 255


def _fill_from_grid(data, grid, base, size):
    pos = 0
    for py in range(size):
        row = grid[py]
        for px in range(size):
            _put_pixel(data, pos, base, row[px])
            pos += 4


def bake_map_image(path, size=THUMB_SIZE):
    """A thumbnail of one of the user's own image files: the
    picture itself, scaled to fit `size` px keeping its shape.
    A file Qt cannot read bakes as the missing-image checker —
    those bytes are a broken picture, and the checker is the
    honest picture of that (the same stand-in the viewport draws
    on the object). A file that is not there at all returns None:
    there is no content to key a picture to, and the caller shows
    the checker for it directly."""
    from PySide6.QtGui import QImage
    from PySide6.QtCore import Qt
    try:
        img = QImage(str(path))
    except Exception:
        img = None
    if img is None or img.isNull():
        try:
            if not os.path.isfile(str(path)):
                return None
        except Exception:
            return None
        return checker_image(size)
    if img.width() > size or img.height() > size:
        img = img.scaled(size, size, Qt.KeepAspectRatio,
                         Qt.SmoothTransformation)
    return img.convertToFormat(QImage.Format_RGBA8888)


def checker_image(size=64):
    """The missing-image checker as a picture: magenta and black,
    8 px squares in 64 — the viewport's own stand-in
    (_map_checker) at picture size, so a missing map reads the
    same in the dialog as it does on the object."""
    from PySide6.QtGui import QColor, QImage
    img = QImage(64, 64, QImage.Format_RGBA8888)
    magenta = QColor(255, 0, 255, 255)
    black = QColor(0, 0, 0, 255)
    for y in range(64):
        for x in range(64):
            img.setPixelColor(
                x, y, magenta if (x // 8 + y // 8) % 2 == 0
                else black)
    if size != 64:
        from PySide6.QtCore import Qt
        img = img.scaled(size, size, Qt.IgnoreAspectRatio,
                         Qt.FastTransformation)
    return img


def flat_image(base_color, size=THUMB_SIZE):
    """A plain colour's picture: the colour itself, flat. That is
    not a fake picture — a plain colour has no pattern, and its
    colour is the whole of what there is to show."""
    from PySide6.QtGui import QImage
    img = QImage(size, size, QImage.Format_RGBA8888)
    img.fill(_qcolor(_hex_rgb(base_color)))
    return img


def style_cache_key(style, layout=None, base_color=None,
                    params=None, sizes=None, size=THUMB_SIZE):
    """The content key for one style picture: everything the bake
    reads, spelled the way texture_cache.cache_key spells it, so
    the same picture is the same file whatever order a dict was
    built in, and any change to what the bake reads is a
    different picture by construction."""
    style = textures.resolve_style(style)
    layout = textures.resolve_layout(style, layout) \
        if style != "none" else "solid"
    look = textures.style_look(style)
    if base_color is None and look is not None:
        base_color = look["base_color"]
    merged = textures.merged_params(style, params)
    width, length = textures.merged_layout_size(layout, sizes)
    return texture_cache_mod.cache_key([
        _KEY_TAG, FORMAT_VERSION, "style", style, layout,
        str(base_color or "").lower(), merged,
        [width, length], size])


def map_cache_key(path, size=THUMB_SIZE):
    """The content key for one of the user's files: the SHA-256
    of its bytes (texture_cache's own reader), so an edited
    picture is a new key and the same picture in two folders is
    one. Raises OSError when the file cannot be read — the
    caller decides how to say so."""
    digest = texture_cache_mod.sha256_file(str(path))
    return texture_cache_mod.cache_key(
        [_KEY_TAG, FORMAT_VERSION, "map", digest, size])


class ThumbnailBank:
    """The lazy picture supply: memory first, the disk cache
    second, a bake last — and a bake is queued, never done on the
    spot, so asking for a page of pictures costs a dict lookup
    and the pictures arrive one pump at a time.

    `cache_dir` is a zero-argument callable returning the disk
    cache folder (or None for no disk cache), asked each time so
    the viewport's own override — which tests set — is honoured
    without the bank being rebuilt. `on_baked`, when set, is
    called after any pump that baked something, so the owner can
    repaint. Stats count memory hits, disk hits, and bakes, so
    the cold/warm cost is a measured number, not a guess.
    """

    def __init__(self, cache_dir):
        self._cache_dir = cache_dir
        self._memory = {}
        self._pending = []       # [(memory key, bake callable)]
        self._pending_keys = set()
        self._unreadable = set()  # map paths whose bytes cannot be read
        self.on_baked = None
        self.stats = {"memory_hits": 0, "disk_hits": 0, "bakes": 0}

    # -- asking ---------------------------------------------------

    def style_image(self, style, layout=None, base_color=None,
                    params=None, sizes=None, size=THUMB_SIZE,
                    priority=False):
        """The picture for a style (and optionally a layout of the
        current material), or None while it is still queued. A
        priority ask moves the bake to the front of the queue —
        the picture under the pointer should not wait behind the
        whole page."""
        key = style_cache_key(style, layout, base_color, params,
                              sizes, size)
        return self._ask(
            key, priority,
            lambda: bake_style_image(style, layout, base_color,
                                     params, sizes, size))

    def map_image(self, path, size=THUMB_SIZE, priority=False):
        """The picture for one of the user's files, or None while
        it is queued — and None for good when the file cannot be
        read at all (missing, unreadable): there is no content to
        key, so the caller shows the checker instead."""
        try:
            key = map_cache_key(path, size)
        except OSError:
            self._unreadable.add(str(path))
            return None
        return self._ask(key, priority,
                         lambda: bake_map_image(path, size))

    def map_unreadable(self, path):
        """True when this file's bytes could not be read at all
        (map_image already tried): the caller shows the checker
        for it instead of waiting on a bake that will never be
        queued. A file that exists but does not decode is NOT
        unreadable — its bake is the checker picture itself."""
        return str(path) in self._unreadable

    def flat_image(self, base_color, size=THUMB_SIZE):
        """A plain colour's flat picture. Instant and unbaked —
        there is nothing to queue for a flat fill — and held in
        memory only, keyed by the colour itself."""
        key = ("flat", str(base_color or "").lower(), size)
        img = self._memory.get(key)
        if img is None:
            img = flat_image(base_color, size)
            self._memory[key] = img
        return img

    def _ask(self, key, priority, bake):
        img = self._memory.get(key)
        if img is not None:
            self.stats["memory_hits"] += 1
            return img
        folder = self._cache_dir() if self._cache_dir else None
        hit = texture_cache_mod.read_cached_image(folder, key)
        if hit is not None:
            img = hit[0]
            self._memory[key] = img
            self.stats["disk_hits"] += 1
            return img
        if key not in self._pending_keys:
            self._pending_keys.add(key)
            job = (key, bake)
            if priority:
                self._pending.insert(0, job)
            else:
                self._pending.append(job)
        elif priority:
            # Already queued: move it to the front.
            for index, (pending_key, _bake) in enumerate(
                    self._pending):
                if pending_key == key:
                    self._pending.insert(
                        0, self._pending.pop(index))
                    break
        return None

    # -- baking -----------------------------------------------------

    def pending_count(self):
        return len(self._pending)

    def pump(self, limit=1):
        """Bake up to `limit` queued pictures, storing each in
        memory and the disk cache. Returns how many were baked.
        A bake that fails is dropped, never retried in a loop and
        never an error the user sees — the slice simply keeps its
        colour dot until a later ask tries again."""
        baked = 0
        while self._pending and baked < limit:
            key, bake = self._pending.pop(0)
            self._pending_keys.discard(key)
            try:
                img = bake()
            except Exception:
                img = None
            if img is None or img.isNull():
                continue
            self._memory[key] = img
            self.stats["bakes"] += 1
            baked += 1
            folder = self._cache_dir() if self._cache_dir else None
            texture_cache_mod.write_cached_image(folder, key, img)
        if baked and self.on_baked is not None:
            self.on_baked()
        return baked

    def pump_all(self):
        """Bake everything queued (tests and measurements; the
        app pumps one at a time so the wheel stays responsive)."""
        total = 0
        while self._pending:
            total += self.pump(len(self._pending))
        return total

    # -- the cache as the user sees it -------------------------------

    def cache_stats(self):
        """The disk cache's measured size (texture_cache's own
        count of the shared folder, thumbnails included)."""
        folder = self._cache_dir() if self._cache_dir else None
        return texture_cache_mod.cache_stats(folder)
