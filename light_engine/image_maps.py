"""Image (PBR) maps on a material: roles, validation, portable files.

TX, core half. No Qt here — the viewport loads the pixels, the window
picks the files, and this module owns everything both sides must agree
on, so the two can never drift:

- The seven map roles a material may carry, stored as
  ``"maps": {role: path}``. A path is a string, either absolute or
  relative to the scene file's folder (the portable form is
  ``assets/textures/<name>``). Old scenes have no "maps" key at all
  and normalize to {}, which renders exactly as before.
- One shared UV transform for every map on the material:
  ``"map_transform": {"offset": [x, y], "scale": [x, y],
  "rotation": degrees}``. Shared on purpose — a PBR set is painted
  in register, so the maps must move together or they stop lining up.
- ``"alpha_cutoff"`` (0..1, default 0.5) and ``"emissive_strength"``
  (0 and up, default 1.0) beside them on the material.

Colour versus data is the distinction that matters at sample time:
base colour and emissive are pictures a person painted, stored in
sRGB, and the shader decodes them to linear light. Normal,
roughness, metalness, AO, and alpha are measurements, not colours —
their stored numbers are the values, so they are read raw. Decoding a
normal map as if it were a photograph would bend every surface.

Portability: a scene should travel with its images. copy_map_asset
puts one image under ``assets/textures/`` beside the scene file,
byte for byte (the original file is never re-encoded, resized, or
touched), and make_maps_portable does that for every map in a scene
that points somewhere else. A missing image is left exactly as stored
and named in a plain warning — never silently dropped, never faked.
"""
from __future__ import annotations

import hashlib
import math
import os
import shutil

# The roles, in the order the window lists them. The tuple is the
# authority: the scene normalizer, the viewport's texture units, and
# the window's rows all derive from it.
MAP_ROLES = ("base_color", "normal", "roughness", "metalness", "ao",
             "alpha", "emissive")

# Plain labels for the window and for warnings. The technical name
# stays where a person who downloaded a PBR set needs to match the
# file they have ("normal", "AO"); the words after it say what it does.
MAP_LABELS = {
    "base_color": "Base colour",
    "normal": "Normal (surface detail)",
    "roughness": "Roughness",
    "metalness": "Metalness",
    "ao": "Ambient occlusion (crease shading)",
    "alpha": "Alpha cutout",
    "emissive": "Emissive (glow)",
}

# The two roles that are sRGB pictures. Everything else is raw data.
COLOR_ROLES = frozenset({"base_color", "emissive"})

# Where portable copies live, relative to the scene file's folder,
# always with forward slashes so a scene written on one machine reads
# the same on another.
MAP_ASSET_DIR = "assets/textures"

DEFAULT_MAP_TRANSFORM = {"offset": [0.0, 0.0], "scale": [1.0, 1.0],
                         "rotation": 0.0}
DEFAULT_ALPHA_CUTOFF = 0.5
DEFAULT_EMISSIVE_STRENGTH = 1.0

# A single uploaded map past this many bytes earns a plain warning in
# the viewport — a warning only, never a refusal or a silent cap.
# 64 MiB is one 4096x4096 RGBA image, so an ordinary 4K set stays
# quiet and an 8K map (256 MiB on the graphics card) speaks up.
LARGE_MAP_MEMORY_BYTES = 64 * 1024 * 1024

# How much of an image the viewport uploads at each quality level
# (viewport.QUALITY_LEVELS has six rungs). Level 0 — full quality,
# and every export — uploads the original pixels untouched. Lower
# rungs upload a downscaled copy to save graphics memory; the file on
# disk is never changed, so stepping back up restores the detail.
_UPLOAD_SCALES = (1.0, 0.5, 0.5, 0.25, 0.25, 0.125)


def map_number(value, default, low=None, high=None):
    """One stored map number, tolerant: a missing, mistyped, or
    non-finite value (a string, None, a bool, NaN, infinity) falls
    back to the default, never crashes and never reaches the shader.
    A real finite number clamps into the given range."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return float(default)
    number = float(value)
    if not math.isfinite(number):
        return float(default)
    if low is not None:
        number = max(low, number)
    if high is not None:
        number = min(high, number)
    return number


def normalize_maps(raw):
    """The "maps" dict a material stores: known roles only, each a
    non-empty path string. Anything else — a missing key (every old
    scene), a mistyped value, an unknown role, an empty path — is
    dropped, so {} always means "no image maps" and renders as
    before. A fresh dict on every call, roles in MAP_ROLES order."""
    if not isinstance(raw, dict):
        return {}
    maps = {}
    for role in MAP_ROLES:
        path = raw.get(role)
        if isinstance(path, str) and path.strip():
            maps[role] = path
    return maps


def _pair(raw, default):
    """Two finite numbers from a stored pair, each falling back on
    its own: a bad y never throws away a good x."""
    values = list(raw) if isinstance(raw, (list, tuple)) else []
    return [map_number(values[i] if i < len(values) else None,
                       default[i]) for i in (0, 1)]


def normalize_map_transform(raw):
    """The shared UV transform, whole and finite: offset and scale as
    [x, y] pairs, rotation in degrees. A zero scale component falls
    back to 1.0 — zero would collapse the whole surface onto one line
    of texels, which is a typo, not a look. A negative scale stays:
    mirroring a map is a real thing to want. A fresh dict with fresh
    lists on every call."""
    if not isinstance(raw, dict):
        raw = {}
    scale = _pair(raw.get("scale"), DEFAULT_MAP_TRANSFORM["scale"])
    scale = [value if value != 0.0 else 1.0 for value in scale]
    return {
        "offset": _pair(raw.get("offset"),
                        DEFAULT_MAP_TRANSFORM["offset"]),
        "scale": scale,
        "rotation": map_number(raw.get("rotation"), 0.0),
    }


def resolve_map_path(path, base_path=None):
    """Where a stored map path points on disk: an absolute path as it
    is, a relative one against the scene file's folder (base_path).
    With no base_path — a fresh, unsaved scene — a relative path is
    returned as stored; there is no folder it could mean yet."""
    path = os.path.expanduser(str(path))
    if os.path.isabs(path) or not base_path:
        return path
    return os.path.join(base_path, path)


def map_memory_bytes(width, height):
    """Graphics memory for one uploaded map: RGBA, one byte a channel,
    base level only; texture_cache adds the mipmap chain. The measured number
    the viewport tracks and warns from — not an estimate of the file
    size, which says nothing about the decoded image."""
    return max(0, int(width)) * max(0, int(height)) * 4


def upload_scale_for_quality(level):
    """The fraction of an image's size to upload at a viewport quality
    level: 1.0 at level 0 (full quality and every export), smaller
    copies on the lower rungs. A level outside the ladder clamps to
    its nearest rung. The file on disk is never resized — this only
    sizes the copy on the graphics card."""
    try:
        level = int(level)
    except (TypeError, ValueError):
        level = 0
    level = max(0, min(len(_UPLOAD_SCALES) - 1, level))
    return _UPLOAD_SCALES[level]


def _file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.digest()


def copy_map_asset(source, scene_dir):
    """Copy one image into ``<scene_dir>/assets/textures/`` and return
    its scene-relative path with forward slashes
    (``assets/textures/<name>``).

    The copy is the original bytes, exactly — no re-encode, no resize,
    no format change, so a PNG stays the PNG the user picked.
    Collision-safe: a name already there with the same bytes is reused
    (picking the same image twice, or saving twice, copies nothing),
    and a name held by different bytes gets the next free suffix
    (``wood-2.png``, ``wood-3.png``) instead of overwriting somebody
    else's texture. Raises OSError when the source cannot be read —
    the caller decides how to say so."""
    source = os.path.expanduser(str(source))
    dest_dir = os.path.join(scene_dir, *MAP_ASSET_DIR.split("/"))
    os.makedirs(dest_dir, exist_ok=True)
    name = os.path.basename(source) or "texture"
    stem, ext = os.path.splitext(name)
    digest = _file_digest(source)
    candidate = name
    suffix = 1
    while True:
        dest = os.path.join(dest_dir, candidate)
        if not os.path.exists(dest):
            # Copy to a neighbour and replace, so an interrupted copy
            # never leaves half an image under the real name.
            tmp = dest + ".part"
            shutil.copyfile(source, tmp)
            os.replace(tmp, dest)
            return f"{MAP_ASSET_DIR}/{candidate}"
        if os.path.isfile(dest) and _file_digest(dest) == digest:
            return f"{MAP_ASSET_DIR}/{candidate}"
        suffix += 1
        candidate = f"{stem}-{suffix}{ext}"


def _is_under(path, folder):
    try:
        return os.path.commonpath([os.path.realpath(path),
                                   os.path.realpath(folder)]) \
            == os.path.realpath(folder)
    except ValueError:
        return False


def make_maps_portable(scene, scene_dir):
    """Make every image map in the scene travel with the scene file,
    in place, and return a list of plain warning strings (empty when
    everything copied clean).

    A map stored relative and already inside the scene's folder stays
    exactly as it is — it already travels. Anything else that exists
    on disk (an absolute path, or one reaching outside the folder) is
    copied into ``assets/textures/`` byte for byte and the material is
    rewritten to the relative copy. A missing image, or one that
    cannot be copied, is left as stored and named in a warning: the
    scene still saves, the path still says what was there, and the
    user hears about it in plain words instead of finding a checker
    pattern later with no explanation."""
    warnings = []
    for obj in (scene or {}).get("objects", []) or []:
        if not isinstance(obj, dict):
            continue
        mat = obj.get("material")
        if not isinstance(mat, dict):
            continue
        maps = normalize_maps(mat.get("maps"))
        if not maps:
            continue
        name = obj.get("name") or "An object"
        for role, path in list(maps.items()):
            resolved = resolve_map_path(path, scene_dir)
            if not os.path.isfile(resolved):
                warnings.append(
                    f"{name}: the {MAP_LABELS[role]} image is missing "
                    f"({path}), so its path was left as it is.")
                continue
            if not os.path.isabs(os.path.expanduser(path)) \
                    and _is_under(resolved, scene_dir):
                continue
            try:
                maps[role] = copy_map_asset(resolved, scene_dir)
            except OSError as exc:
                warnings.append(
                    f"{name}: the {MAP_LABELS[role]} image could not "
                    f"be copied beside the scene ({path}: "
                    f"{exc.strerror or exc}), so its path was left "
                    f"as it is.")
        mat["maps"] = maps
    return warnings
