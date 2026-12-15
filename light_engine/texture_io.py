"""Image bytes for mesh texture import and export (TX2).

The format modules own their own material languages (glTF slots,
MTL statements); this module owns everything that is the same job in
both: checking that an image is really an image, the few pixel
conversions a format change forces (splitting a packed
metallic-roughness image, baking a tint the Reblend shader would
otherwise ignore, packing the reverse on export), and writing an
import's images into the scene's ``assets/textures`` folder.

Qt is used only lazily, and only to decode pictures (QImage). The
module imports cleanly without Qt: PNG and JPEG files are then
recognised by their signatures and copied or embedded as they are,
and a conversion that needs pixels says so in a plain warning
instead of guessing. Derived images are PNGs written with the
standard library, with no time or tool chunks, so the same pixels
always produce the same bytes.

An import texture reference (a "descriptor") is a small dict:

    {"source": {"kind": "path", "path": ...} or
               {"kind": "bytes", "data": ...} or
               {"kind": "constant", "rgba": [r, g, b, a]} or
               {"kind": "problem", "problem": "plain words"},
     "name": suggested file name,
     "label": what warnings call the source,
     "operation": None, or one conversion dict}

External images stay paths until materialize_import_textures copies
them; embedded images keep their bytes. Original bytes are preserved
exactly whenever no conversion is needed.
"""
from __future__ import annotations

import copy
import hashlib
import math
import os
import struct
import zlib

from . import image_maps as image_maps_mod

_QT_GUI = None
_QT_TRIED = False
_VALIDATION_CACHE = {}

_FORMAT_EXTENSIONS = {"png": ".png", "jpeg": ".jpg", "gif": ".gif",
                      "bmp": ".bmp", "webp": ".webp", "tiff": ".tif"}


class TextureProblem(ValueError):
    """A plain-language image problem (missing, corrupt, or a
    conversion that cannot run here)."""


# ------------------------------------------------------------ colour

def srgb_to_linear(c):
    c = max(0.0, min(1.0, float(c)))
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def linear_to_srgb(c):
    c = max(0.0, min(1.0, float(c)))
    if c <= 0.0031308:
        return c * 12.92
    return 1.055 * c ** (1.0 / 2.4) - 0.055


def _byte(value):
    return max(0, min(255, round(float(value) * 255.0)))


# ------------------------------------------------------------ decoding

def _qt_gui():
    """PySide6 QtGui, or None. Imported once, lazily: the mesh
    modules must import and do their unconverted work on a machine
    with no Qt at all (the headless test suite is one)."""
    global _QT_GUI, _QT_TRIED
    if not _QT_TRIED:
        _QT_TRIED = True
        try:
            from PySide6 import QtGui
            _QT_GUI = QtGui
        except Exception:
            _QT_GUI = None
    return _QT_GUI


def qt_available():
    return _qt_gui() is not None


def detect_format(data):
    """The image format named by the file's own signature, or None.
    The signature decides, never the file name: a JPEG called
    ``wood.png`` is a JPEG, and glTF mime types must say so."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if data[:2] == b"BM":
        return "bmp"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    return None


def decode_rgba(data):
    """(width, height, bytearray of RGBA rows, top row first) for an
    image, through QImage. Raises TextureProblem when Qt is absent
    or the bytes do not decode."""
    QtGui = _qt_gui()
    if QtGui is None:
        raise TextureProblem(
            "needs image conversion, but Qt image support is not "
            "available here")
    img = QtGui.QImage()
    if not img.loadFromData(bytes(data)) or img.isNull() \
            or img.width() < 1 or img.height() < 1:
        raise TextureProblem("could not be read as an image")
    img = img.convertToFormat(QtGui.QImage.Format_RGBA8888)
    width, height = img.width(), img.height()
    rows = bytearray()
    for y in range(height):
        rows.extend(bytes(img.constScanLine(y))[:width * 4])
    return width, height, rows


def validate_image(data):
    """The detected format for usable image bytes, or None when the
    bytes are corrupt or not an image this machine can read. With
    Qt present the picture must really decode (a truncated PNG has
    a fine signature and no pixels); without Qt, a PNG or JPEG
    signature is what can be checked, and only those two formats
    travel unconverted."""
    if not data:
        return None
    digest = hashlib.sha256(data).digest()
    if digest in _VALIDATION_CACHE:
        return _VALIDATION_CACHE[digest]
    fmt = detect_format(data)
    if _qt_gui() is not None:
        try:
            decode_rgba(data)
        except TextureProblem:
            fmt = None
        else:
            # Qt read it but the signature table did not know it
            # (a TGA, say): it is an image, just not one with a
            # portable name here, so conversions turn it into PNG.
            fmt = fmt or "image"
    elif fmt not in ("png", "jpeg"):
        fmt = None
    if len(_VALIDATION_CACHE) > 64:
        _VALIDATION_CACHE.clear()
    _VALIDATION_CACHE[digest] = fmt
    return fmt


def encode_png(width, height, rgba):
    """Deterministic RGBA PNG bytes: filter 0 rows, one IDAT, no
    time or text chunks, so the same pixels always give the same
    file (which is what lets identical derived images dedupe)."""
    width, height = int(width), int(height)
    raw = bytearray()
    stride = width * 4
    for y in range(height):
        raw.append(0)
        raw.extend(rgba[y * stride:(y + 1) * stride])

    def chunk(kind, payload):
        return (struct.pack(">I", len(payload)) + kind + payload
                + struct.pack(">I", zlib.crc32(kind + payload)
                              & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height,
                                         8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
            + chunk(b"IEND", b""))


def resize_rgba(width, height, rgba, new_width, new_height):
    """RGBA rows scaled to a new size through QImage's smooth
    scaling. Only used when two images must share one size (a packed
    metallic-roughness image, a base colour with its cutout), and
    the caller always says in a warning that it happened."""
    if (width, height) == (new_width, new_height):
        return bytearray(rgba)
    QtGui = _qt_gui()
    if QtGui is None:
        raise TextureProblem(
            "needs image conversion, but Qt image support is not "
            "available here")
    from PySide6 import QtCore
    img = QtGui.QImage(bytes(rgba), width, height, width * 4,
                       QtGui.QImage.Format_RGBA8888).copy()
    img = img.scaled(new_width, new_height,
                     QtCore.Qt.IgnoreAspectRatio,
                     QtCore.Qt.SmoothTransformation)
    img = img.convertToFormat(QtGui.QImage.Format_RGBA8888)
    rows = bytearray()
    for y in range(new_height):
        rows.extend(bytes(img.constScanLine(y))[:new_width * 4])
    return rows


# ------------------------------------------------------------ descriptors

def path_descriptor(path, name=None, operation=None, label=None):
    return {"source": {"kind": "path", "path": str(path)},
            "name": name or os.path.basename(str(path)) or "texture",
            "label": label or str(path), "operation": operation}


def bytes_descriptor(data, name, operation=None, label=None):
    return {"source": {"kind": "bytes", "data": bytes(data)},
            "name": name or "texture", "label": label or name,
            "operation": operation}


def constant_descriptor(rgba, name):
    """A one-pixel image: a flat emissive colour or a flat cutout,
    for formats that carry the number but Reblend carries the role
    as a map."""
    return {"source": {"kind": "constant",
                       "rgba": [max(0, min(255, int(v))) for v in rgba]},
            "name": name, "label": name, "operation": None}


def problem_descriptor(problem, name="texture", label=None):
    return {"source": {"kind": "problem", "problem": problem},
            "name": name, "label": label or name, "operation": None}


def with_operation(descriptor, operation, name=None):
    out = copy.deepcopy(descriptor)
    out["operation"] = operation
    if name:
        out["name"] = name
    return out


def derived_name(name, suffix):
    """``wood.jpg`` + ``roughness`` -> ``wood-roughness.png``: a
    derived image is always a PNG, and its name says which role it
    was derived for."""
    stem = os.path.splitext(os.path.basename(str(name)))[0] or "texture"
    return f"{stem}-{suffix}.png"


def _source_bytes(descriptor):
    """(bytes, format) for a descriptor's source, or TextureProblem
    with the plain reason (missing, unreadable, not an image, or
    the structural problem the parser already found)."""
    source = (descriptor or {}).get("source") or {}
    kind = source.get("kind")
    if kind == "problem":
        raise TextureProblem(source.get("problem")
                             or "could not be used")
    if kind == "constant":
        return encode_png(1, 1, bytearray(source["rgba"])), "png"
    if kind == "path":
        path = source.get("path") or ""
        if not os.path.isfile(path):
            raise TextureProblem(f"is missing ({path})")
        try:
            with open(path, "rb") as fh:
                data = fh.read()
        except OSError as exc:
            raise TextureProblem(
                f"could not be read ({path}: {exc.strerror or exc})")
    elif kind == "bytes":
        data = bytes(source.get("data") or b"")
    else:
        raise TextureProblem("could not be used")
    fmt = validate_image(data)
    if fmt is None:
        label = descriptor.get("label") or descriptor.get("name")
        raise TextureProblem(
            f"is not a readable PNG or JPEG image ({label})"
            if _qt_gui() is None else
            f"could not be read as an image ({label})")
    return data, fmt


def descriptor_problem(descriptor):
    """The plain problem with one descriptor, or None when it will
    materialize. Parsers call this so the import report names a
    missing or corrupt texture before the user commits, and
    materialize checks again in case the file changed under it."""
    try:
        _source_bytes(descriptor)
    except TextureProblem as exc:
        return str(exc)
    if (descriptor or {}).get("operation") and _qt_gui() is None:
        return ("needs image conversion, but Qt image support is "
                "not available here")
    return None


def _apply_operation(data, operation):
    """PNG bytes for one conversion. Channel splits and tints run
    through 256-entry tables over whole channel slices, so a 4K
    image converts in moments, not pixel by pixel in Python."""
    kind = operation.get("kind")
    width, height, rgba = decode_rgba(data)
    count = width * height
    if kind == "channel":
        channel = int(operation.get("channel", 0))
        values = bytes(rgba[channel::4])
        scale = operation.get("scale")
        ao_strength = operation.get("ao_strength")
        if ao_strength is not None:
            # glTF occlusion: 1 + strength * (value - 1).
            table = bytes(_byte(1.0 + float(ao_strength)
                                * (v / 255.0 - 1.0)) for v in range(256))
            values = values.translate(table)
        elif scale is not None and float(scale) != 1.0:
            table = bytes(_byte(v / 255.0 * float(scale))
                          for v in range(256))
            values = values.translate(table)
        if operation.get("invert"):
            values = values.translate(bytes(255 - v for v in range(256)))
        out = bytearray(count * 4)
        out[0::4] = values
        out[1::4] = values
        out[2::4] = values
        out[3::4] = b"\xff" * count
        return encode_png(width, height, out)
    if kind == "tint":
        # The picture is sRGB, the tint is linear light, and the
        # shader decodes sRGB to linear before lighting: bake the
        # multiplication in linear, then encode back, or the tint
        # lands twice as strong in the midtones.
        linear = operation.get("linear") or [1.0, 1.0, 1.0]
        out = bytearray(rgba)
        for channel in range(3):
            factor = float(linear[channel])
            if factor != 1.0:
                table = bytes(
                    _byte(linear_to_srgb(srgb_to_linear(v / 255.0)
                                         * factor))
                    for v in range(256))
                out[channel::4] = bytes(rgba[channel::4]).translate(table)
        if operation.get("opaque"):
            out[3::4] = b"\xff" * count
        elif operation.get("alpha_scale") is not None:
            factor = float(operation["alpha_scale"])
            if factor != 1.0:
                table = bytes(_byte(v / 255.0 * factor)
                              for v in range(256))
                out[3::4] = bytes(rgba[3::4]).translate(table)
        return encode_png(width, height, out)
    if kind == "normal_scale":
        # glTF: normalize((texel * 2 - 1) * (scale, scale, 1)).
        # Storing the normalized direction keeps a scale past 1
        # inside the byte range instead of clipping it flat.
        scale = float(operation.get("scale", 1.0))
        out = bytearray(rgba)
        cache = {}
        for i in range(count):
            key = bytes(rgba[i * 4:i * 4 + 3])
            done = cache.get(key)
            if done is None:
                x = (key[0] / 255.0 * 2.0 - 1.0) * scale
                y = (key[1] / 255.0 * 2.0 - 1.0) * scale
                z = key[2] / 255.0 * 2.0 - 1.0
                length = math.sqrt(x * x + y * y + z * z)
                if length < 1e-9:
                    x, y, z = 0.0, 0.0, 1.0
                else:
                    x, y, z = x / length, y / length, z / length
                done = bytes((_byte(x * 0.5 + 0.5), _byte(y * 0.5 + 0.5),
                              _byte(z * 0.5 + 0.5)))
                cache[key] = done
            out[i * 4:i * 4 + 3] = done
        return encode_png(width, height, out)
    if kind == "height_to_normal":
        # A bump image is height, not direction. Central differences
        # with repeat wrapping (the way the viewport samples), green
        # up: image rows run down while UV v runs up, which is why
        # the y difference keeps its sign and the x one flips.
        strength = float(operation.get("strength", 1.0))
        heights = rgba[0::4]
        out = bytearray(count * 4)
        for y in range(height):
            up = ((y - 1) % height) * width
            down = ((y + 1) % height) * width
            row = y * width
            for x in range(width):
                dx = (heights[row + (x + 1) % width]
                      - heights[row + (x - 1) % width]) / 255.0
                dy = (heights[down + x] - heights[up + x]) / 255.0
                nx, ny, nz = -dx * strength, dy * strength, 1.0
                length = math.sqrt(nx * nx + ny * ny + nz * nz)
                i = (row + x) * 4
                out[i] = _byte(nx / length * 0.5 + 0.5)
                out[i + 1] = _byte(ny / length * 0.5 + 0.5)
                out[i + 2] = _byte(nz / length * 0.5 + 0.5)
                out[i + 3] = 255
        return encode_png(width, height, out)
    raise TextureProblem("needs a conversion Reblend does not know")


def resolve_descriptor(descriptor):
    """(bytes, format) ready to write: the original bytes exactly
    when no conversion is needed, derived PNG bytes when one is.
    Raises TextureProblem with the plain reason."""
    data, fmt = _source_bytes(descriptor)
    operation = (descriptor or {}).get("operation")
    if operation:
        return _apply_operation(data, operation), "png"
    return data, fmt


# ------------------------------------------------------------ file names

def safe_file_name(name, fmt=None):
    """A file name safe to write inside one folder: no path
    separators, no leading dots, and an extension that matches the
    bytes when the format is known (a JPEG never lands as .png)."""
    name = str(name or "texture").replace("\\", "/")
    name = name.rsplit("/", 1)[-1]
    name = "".join("-" if ch in '<>:"|?*' or ord(ch) < 32 else ch
                   for ch in name).strip(" .")
    stem, ext = os.path.splitext(name)
    stem = stem.strip(" .") or "texture"
    wanted = _FORMAT_EXTENSIONS.get(fmt)
    if wanted and ext.lower() not in (wanted, ".jpeg" if fmt == "jpeg"
                                      else wanted):
        ext = wanted
    return stem + (ext or wanted or ".png")


def write_deduped(folder, name, data, cache):
    """Write data into folder and return the file name. Identical
    bytes always land on the one file (``cache`` maps digest to
    name across a whole import or export, and a name already held
    by the same bytes is reused); a name held by different bytes
    gets the next free suffix instead of an overwrite."""
    digest = hashlib.sha256(data).digest()
    if digest in cache:
        return cache[digest]
    os.makedirs(folder, exist_ok=True)
    stem, ext = os.path.splitext(name)
    candidate = name
    suffix = 1
    while True:
        dest = os.path.join(folder, candidate)
        if not os.path.exists(dest):
            tmp = f"{dest}.{os.getpid()}.part"
            with open(tmp, "wb") as fh:
                fh.write(data)
            os.replace(tmp, dest)
            cache[digest] = candidate
            return candidate
        if os.path.isfile(dest):
            with open(dest, "rb") as fh:
                if hashlib.sha256(fh.read()).digest() == digest:
                    cache[digest] = candidate
                    return candidate
        suffix += 1
        candidate = f"{stem}-{suffix}{ext}"


def _existing_cache(folder):
    """Digest to name for images already in the folder, so importing
    the same picture twice (or into a scene that has it) copies
    nothing new."""
    cache = {}
    if os.path.isdir(folder):
        for name in sorted(os.listdir(folder)):
            path = os.path.join(folder, name)
            if os.path.isfile(path):
                try:
                    with open(path, "rb") as fh:
                        cache.setdefault(
                            hashlib.sha256(fh.read()).digest(), name)
                except OSError:
                    pass
    return cache


# ------------------------------------------------------------ materialize

def materialize_import_textures(items, scene_dir):
    """Write an import's texture references into the scene and
    return plain warnings.

    Each built item may carry ``texture_refs`` ({role: descriptor});
    this copies or derives every image into
    ``<scene_dir>/assets/textures``, dedupes identical bytes to one
    file however many objects and roles share them, sets the item
    material's ``maps`` to the portable relative paths, and removes
    the internal references. Factors (cutoff, glow strength, the
    shared placement) already ride on the material from the parser.
    A missing, corrupt, or unsupported image warns by object and
    role and leaves that role unset. Nothing here crashes an import.
    """
    warnings = []
    if not scene_dir:
        if any(item.get("texture_refs") for item in items or []):
            warnings.append(
                "The imported textures could not be copied because "
                "the scene has no folder yet, so the objects use "
                "their flat colours.")
        for item in items or []:
            item.pop("texture_refs", None)
        return warnings
    folder = os.path.join(scene_dir,
                          *image_maps_mod.MAP_ASSET_DIR.split("/"))
    cache = None
    for item in items or []:
        # A material of its own per item, always: two objects that
        # shared one file material must never mutate each other.
        item["material"] = copy.deepcopy(item.get("material") or {})
        refs = item.pop("texture_refs", None) or {}
        if not refs:
            continue
        if cache is None:
            cache = _existing_cache(folder)
        maps = image_maps_mod.normalize_maps(item["material"].get("maps"))
        object_name = item.get("name") or "An object"
        for role in image_maps_mod.MAP_ROLES:
            descriptor = refs.get(role)
            if descriptor is None:
                continue
            label = image_maps_mod.MAP_LABELS[role]
            try:
                data, fmt = resolve_descriptor(descriptor)
                name = write_deduped(
                    folder, safe_file_name(descriptor.get("name"), fmt),
                    data, cache)
            except (TextureProblem, OSError) as exc:
                reason = str(exc) if isinstance(exc, TextureProblem) \
                    else f"could not be copied ({exc.strerror or exc})"
                warnings.append(
                    f"{object_name}: the {label} texture {reason}, "
                    "so that map was skipped.")
                continue
            maps[role] = f"{image_maps_mod.MAP_ASSET_DIR}/{name}"
        item["material"]["maps"] = {
            role: maps[role] for role in image_maps_mod.MAP_ROLES
            if role in maps}
    seen = set()
    return [w for w in warnings if not (w in seen or seen.add(w))]


# ------------------------------------------------------------ export side

def collect_scene_maps(material, base_path, object_name):
    """({role: payload}, warnings) for a scene material's maps.
    A payload is {data, format, name, stored} with the original
    bytes. A missing or corrupt image warns by object and role and
    is left out, so no export ever writes a broken reference."""
    payloads = {}
    warnings = []
    for role, stored in image_maps_mod.normalize_maps(
            (material or {}).get("maps")).items():
        label = image_maps_mod.MAP_LABELS[role]
        path = image_maps_mod.resolve_map_path(stored, base_path)
        if not os.path.isfile(path):
            warnings.append(
                f"{object_name}: the {label} image is missing "
                f"({stored}), so it was not exported.")
            continue
        try:
            with open(path, "rb") as fh:
                data = fh.read()
        except OSError as exc:
            warnings.append(
                f"{object_name}: the {label} image could not be "
                f"read ({stored}: {exc.strerror or exc}), so it was "
                "not exported.")
            continue
        fmt = validate_image(data)
        if fmt is None:
            warnings.append(
                f"{object_name}: the {label} image could not be "
                f"read as an image ({stored}), so it was not "
                "exported.")
            continue
        payloads[role] = {"data": data, "format": fmt,
                          "name": os.path.basename(path),
                          "stored": stored}
    return payloads, warnings


def as_png(payload):
    """PNG payload for an image in another format (the pixels, not
    the container). Raises TextureProblem without Qt."""
    width, height, rgba = decode_rgba(payload["data"])
    return {"data": encode_png(width, height, rgba), "format": "png",
            "name": (os.path.splitext(
                os.path.basename(payload["name"]))[0] or "texture")
            + ".png",
            "stored": payload.get("stored")}


def _common_size(images):
    return (max(w for w, _h, _r in images),
            max(h for _w, h, _r in images))


def pack_metallic_roughness(roughness, metalness):
    """(PNG bytes, resized) for glTF's packed image: roughness in
    green, metalness in blue, red left white. A role with no map
    gets white, so its factor still means exactly itself. Different
    sizes meet at the larger size, never the smaller, and the
    caller warns that one image was scaled."""
    decoded = {}
    for role, payload in (("roughness", roughness),
                          ("metalness", metalness)):
        if payload is not None:
            decoded[role] = decode_rgba(payload["data"])
    width, height = _common_size(list(decoded.values()))
    resized = any((w, h) != (width, height)
                  for w, h, _r in decoded.values())
    count = width * height
    out = bytearray(b"\xff" * (count * 4))
    for role, channel in (("roughness", 1), ("metalness", 2)):
        if role in decoded:
            w, h, rgba = decoded[role]
            rgba = resize_rgba(w, h, rgba, width, height)
            out[channel::4] = rgba[0::4]
    return encode_png(width, height, out), resized


def combine_base_alpha(base, alpha, base_rgba=(255, 255, 255, 255)):
    """(PNG bytes, resized) for a glTF base colour carrying its
    cutout: the alpha map's red times the base image's own alpha,
    which is exactly the test the Reblend shader runs. With no base
    image the material's flat colour becomes the picture, so a
    cutout-only material keeps its colour and its holes."""
    a_w, a_h, a_rgba = decode_rgba(alpha["data"])
    if base is not None:
        b_w, b_h, b_rgba = decode_rgba(base["data"])
        width, height = _common_size([(b_w, b_h, b_rgba),
                                      (a_w, a_h, a_rgba)])
        resized = (b_w, b_h) != (width, height) \
            or (a_w, a_h) != (width, height)
        out = resize_rgba(b_w, b_h, b_rgba, width, height)
        a_rgba = resize_rgba(a_w, a_h, a_rgba, width, height)
    else:
        width, height, resized = a_w, a_h, False
        out = bytearray(bytes(base_rgba) * (width * height))
    out[3::4] = bytes(round(a * b / 255.0)
                      for a, b in zip(a_rgba[0::4], out[3::4]))
    return encode_png(width, height, out), resized


def payload_key(payload):
    """A dedupe key for one exported image: its bytes, not its path,
    so two objects pointing at copies of one picture share one
    exported image and, when everything else matches, one material."""
    if payload is None:
        return None
    return hashlib.sha256(payload["data"]).digest()
