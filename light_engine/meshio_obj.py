"""Wavefront .obj import (T8) and export (T10), textures included
(TX2). No Qt at import time: image decoding is lazy, in texture_io.

Import parses v/vt/vn/f (triangles and quads, fan-triangulated on
read), o/g groups (each group becomes one object), and mtllib +
usemtl for materials and their image maps (Kd, the classic map
statements, and the PBR extension set). Unknown
lines are skipped, never fatal. Negative (relative) face indices are
resolved against the vertices defined so far. A malformed file
raises ValueError with a plain message naming the problem — never a
traceback to the user, never a crash.

Two steps, so the import dialog can show a report before the user
picks a scale: parse_obj(path) reads the file into a parsed dict
(positions unscaled, faces as resolved triangle tuples, materials,
warnings, and a report of objects/triangles/warnings);
build_meshes(parsed, scale) turns the groups into mesh dicts in the
T7 .mesh.json shape (indexed positions/normals/uvs + triangle
indices), with positions scaled by `scale` (default 100: meters to
cm). The meshio.py dispatcher calls these; nothing else should.

Normals: when every corner of an object has a vn, the authored
normals are kept exactly (vertices are keyed by the full v/vt/vn
tuple, so hard edges survive). When any corner lacks a vn, the
object's normals are computed instead — the soup is welded with the
T2 angle rule (geometry.weld_soup), so smooth surfaces come out
smooth and crisp edges stay crisp. Missing vt means uvs of 0.

Export writes v/vt/vn/f plus an .mtl with Kd base colors, one `o`
group + `usemtl` per object. The soup is de-indexed on write
(Design 2): each triangle corner gets its own v/vt/vn entries —
simple, correct, slightly larger files; nothing is re-welded.
Normals come from the soup the viewport would draw (smooth objects
through the indexed path with T3 averaged normals, flat objects as
the raw soup, mesh objects from their asset), written as-is. .obj
has no per-object transform, so each object's world transform
(position, rotation, scale) is applied to its vertices before
writing, and its normals go through the inverse-transpose (a pure
rotation comes back as itself; a non-uniform scale gets the correct
matrix, so normals stay perpendicular to the transformed surface).
Export scale defaults to 0.01 (cm -> m), the mirror of the import
default, so export-then-import round-trips the geometry.
"""
from __future__ import annotations

import copy
import math
import os
import re

from . import geometry as geometry_mod
from . import image_maps as image_maps_mod
from . import meshfile as meshfile_mod
from . import texture_io

DEFAULT_COLOR = "#b0b0b0"


class ObjError(ValueError):
    """A plain-language .obj problem (bad numbers, no faces, ...)."""


def _rgb_to_hex(r, g, b):
    def channel(v):
        return max(0, min(255, round(float(v) * 255.0)))
    return "#%02x%02x%02x" % (channel(r), channel(g), channel(b))


# The map statements Reblend imports: the classic Wavefront ones
# plus the PBR extension set Blender and tinyobjloader write (Pr/Pm
# roughness and metalness, norm for a normal map, map_Ke emissive),
# and map_AO for occlusion, which the extension set never named but
# exporters in the wild write. Keys are lowered, so map_AO and
# map_ao are the one statement.
_MTL_MAP_ROLES = {
    "map_kd": "base_color",
    "norm": "normal", "map_norm": "normal", "map_normal": "normal",
    "map_pr": "roughness",
    "map_pm": "metalness",
    "map_ao": "ao", "map_occlusion": "ao",
    "map_d": "alpha",
    "map_ke": "emissive",
}
# Map statements with no Reblend role. Named in a warning rather
# than guessed at: a shininess or reflection image is not a
# roughness or metalness image, whatever one exporter meant by it.
_MTL_UNSUPPORTED_MAPS = ("map_ka", "map_ks", "map_ns", "map_ni",
                         "map_refl", "refl", "map_tr", "disp",
                         "map_disp", "map_ps", "map_pc", "map_pcr",
                         "map_aniso", "map_anisor")
_MTL_NUMBER = re.compile(
    r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?(?=\s|$)")


def _mtl_floats(text, count=None):
    values = []
    for token in str(text).split():
        try:
            value = float(token)
        except ValueError:
            break
        if not math.isfinite(value):
            break
        values.append(value)
        if count and len(values) == count:
            break
    return values


def _parse_texture_statement(rest):
    """(options, filename) for the tail of an MTL map statement.

    Options come first (-o and -s placement, -bm strength, -mm,
    -clamp, -imfchan, and the rest of the Wavefront set), then the
    file name, which keeps its spaces and may be quoted. -o/-s/-t
    take one to three numbers; a number is only a number when the
    whole token is one, so ``-o 1 2.png`` keeps ``2.png`` as the
    file. Options Reblend cannot carry are recorded, not dropped in
    silence; the caller warns."""
    options = {"offset": [0.0, 0.0], "scale": [1.0, 1.0], "bm": None,
               "clamp": False, "imfchan": None, "unsupported": []}
    rest = rest.strip()
    while rest.startswith("-"):
        match = re.match(r"-([A-Za-z]+)(?:\s+|$)", rest)
        if not match:
            break
        option = match.group(1).lower()
        rest = rest[match.end():].lstrip()

        def numbers(limit):
            nonlocal rest
            found = []
            while len(found) < limit:
                number = _MTL_NUMBER.match(rest)
                if not number:
                    break
                found.append(float(number.group(0)))
                rest = rest[number.end():].lstrip()
            return found

        def token():
            nonlocal rest
            parts = rest.split(None, 1)
            rest = parts[1] if len(parts) > 1 else ""
            return parts[0] if parts else ""

        if option in ("o", "s", "t"):
            values = numbers(3)
            if option == "t":
                if any(v != 0.0 for v in values):
                    options["unsupported"].append("-t turbulence")
            elif values:
                key = "offset" if option == "o" else "scale"
                default = 0.0 if option == "o" else 1.0
                options[key] = [values[0],
                                values[1] if len(values) > 1 else default]
        elif option == "mm":
            values = numbers(2)
            if values and values != [0.0, 1.0]:
                options["unsupported"].append("-mm brightness")
        elif option == "bm":
            values = numbers(1)
            options["bm"] = values[0] if values else None
        elif option in ("boost", "texres"):
            numbers(1)
            options["unsupported"].append(f"-{option}")
        elif option in ("blendu", "blendv", "cc", "clamp"):
            value = token().lower() if re.match(
                r"(?:on|off)(?:\s|$)", rest, re.I) else "on"
            if option == "clamp":
                options["clamp"] = value == "on"
            elif (option == "cc") == (value == "on"):
                options["unsupported"].append(f"-{option} {value}")
        elif option == "imfchan":
            options["imfchan"] = token().lower()
        elif option == "type":
            token()
            options["unsupported"].append("-type")
        else:
            options["unsupported"].append(f"-{option}")
            numbers(3)
    filename = rest.strip()
    if len(filename) >= 2 and filename[0] == filename[-1] \
            and filename[0] in "\"'":
        filename = filename[1:-1]
    return options, filename


def _mtl_descriptor(raw_path, folder):
    """A texture descriptor for an MTL path: relative to the .mtl
    file, backslashes and quotes already handled, with the common
    rescue of the same file name beside the .mtl when the stored
    path (an author's absolute Windows path, say) is not there.
    A network path is a plain problem, never a fetch."""
    if re.match(r"[A-Za-z][A-Za-z0-9+.-]*://", raw_path):
        return texture_io.problem_descriptor(
            f"is not a local file ({raw_path}), so it was not fetched",
            os.path.basename(raw_path) or "texture", label=raw_path)
    path = raw_path.replace("\\", "/")
    if re.match(r"[A-Za-z]:/", path):
        resolved = os.path.join(folder, path.rsplit("/", 1)[-1])
    elif path.startswith("/"):
        resolved = path
    else:
        resolved = os.path.normpath(os.path.join(folder, *path.split("/")))
    if not os.path.isfile(resolved):
        beside = os.path.join(folder, path.rsplit("/", 1)[-1])
        if os.path.isfile(beside):
            resolved = beside
    return texture_io.path_descriptor(resolved, label=raw_path)


def _mtl_to_reblend_transform(options):
    """MTL -o/-s as Reblend's shared placement. MTL samples
    ``scale * uv + offset`` about the origin; Reblend scales about
    the centre and then offsets, so the stored offset absorbs the
    change of pivot."""
    scale = [v if v != 0.0 else 1.0 for v in options["scale"]]
    return {"offset": [options["offset"][i] + scale[i] * 0.5 - 0.5
                       for i in range(2)],
            "scale": scale, "rotation": 0.0}


def _reblend_to_mtl_options(transform):
    """The -o/-s pair for a placement, the inverse of
    _mtl_to_reblend_transform. Rotation has no MTL option; the
    exporter stores it in a Reblend comment and warns."""
    transform = image_maps_mod.normalize_map_transform(transform)
    scale = transform["scale"]
    offset = [transform["offset"][i] - scale[i] * 0.5 + 0.5
              for i in range(2)]
    return offset, scale


def _finalize_mtl_material(name, raw, folder, warnings):
    """{"material", "texture_refs"} for one parsed MTL material.

    Factors: Kd colour, Pr/Pm (or roughness from the classic Ns
    shininess, 1 - sqrt(Ns / 1000), the relation Blender writes),
    Ke glow, d/Tr opacity. A non-white Kd is baked into the base
    image, because the shader does not tint a map; a coloured Ke
    is baked the same way, its brightest channel becoming the glow
    strength. A bump image is height, so it is converted to a
    normal map when no norm is there, never relabelled as one.
    map_d opacity imports as the cutout Reblend has, and says so
    unless a Reblend comment carries the exact cutoff.
    """
    comments = raw["comments"]
    kd = raw["kd"]
    material = {"base_color": comments.get("base_color")
                or (_rgb_to_hex(*kd) if kd else DEFAULT_COLOR)}
    if raw["pr"] is not None:
        material["roughness"] = max(0.0, min(1.0, raw["pr"]))
    elif raw["ns"] is not None:
        material["roughness"] = max(0.0, min(
            1.0, 1.0 - math.sqrt(max(0.0, raw["ns"]) / 1000.0)))
    if raw["pm"] is not None:
        material["metalness"] = max(0.0, min(1.0, raw["pm"]))
    opacity = raw["d"] if raw["d"] is not None else (
        1.0 - raw["tr"] if raw["tr"] is not None else 1.0)
    opacity = max(0.0, min(1.0, opacity))
    entries = dict(raw["maps"])
    if "normal" not in entries and raw["bump"] is not None:
        entries["normal"] = dict(raw["bump"], bump=True)
    elif raw["bump"] is not None:
        warnings.append(
            f"material '{name}' has both a normal and a bump image, "
            "and Reblend carries one surface detail map, so the "
            "bump image was skipped.")
    for keyword in raw["unsupported"]:
        warnings.append(
            f"material '{name}' has a {keyword} texture, which "
            "Reblend does not import, so it was skipped.")

    refs = {}
    transforms = {}
    for role in image_maps_mod.MAP_ROLES:
        entry = entries.get(role)
        if entry is None:
            continue
        options = entry["options"]
        transforms[role] = _mtl_to_reblend_transform(options)
        label = image_maps_mod.MAP_LABELS[role]
        if options["clamp"]:
            warnings.append(
                f"material '{name}': the {label} texture clamps at "
                "its edges, and Reblend repeats every map, so the "
                "edges may differ.")
        if options["unsupported"]:
            warnings.append(
                f"material '{name}': the {label} texture options "
                f"({', '.join(options['unsupported'])}) are not "
                "imported, so that adjustment was skipped.")
        descriptor = _mtl_descriptor(entry["path"], folder)
        channel = {"r": 0, "g": 1, "b": 2, "a": 3}.get(
            options["imfchan"])
        if options["imfchan"] and channel is None:
            warnings.append(
                f"material '{name}': the {label} texture channel "
                f"({options['imfchan']}) is not one Reblend can "
                "read, so the red channel is used.")
            channel = 0
        if entry.get("bump"):
            descriptor = texture_io.with_operation(
                descriptor,
                {"kind": "height_to_normal",
                 "strength": options["bm"]
                 if options["bm"] is not None else 1.0},
                texture_io.derived_name(descriptor["name"], "normal"))
        elif role == "base_color":
            if kd and "base_color" not in comments \
                    and any(abs(v - 1.0) > 1e-6 for v in kd):
                descriptor = texture_io.with_operation(
                    descriptor,
                    {"kind": "tint",
                     "linear": [texture_io.srgb_to_linear(v)
                                for v in kd]},
                    texture_io.derived_name(descriptor["name"],
                                            "base-color"))
        elif role == "normal":
            if options["bm"] is not None and options["bm"] != 1.0:
                descriptor = texture_io.with_operation(
                    descriptor,
                    {"kind": "normal_scale", "scale": options["bm"]},
                    texture_io.derived_name(descriptor["name"],
                                            "normal"))
        elif role == "alpha":
            if (channel or 0) != 0 or opacity != 1.0:
                descriptor = texture_io.with_operation(
                    descriptor,
                    {"kind": "channel", "channel": channel or 0,
                     "scale": opacity},
                    texture_io.derived_name(descriptor["name"],
                                            "alpha"))
        elif role in ("roughness", "metalness", "ao") \
                and (channel or 0) != 0:
            descriptor = texture_io.with_operation(
                descriptor, {"kind": "channel", "channel": channel},
                texture_io.derived_name(descriptor["name"], role))
        refs[role] = descriptor

    if "alpha" in refs:
        if "alpha_cutoff" in comments:
            material["alpha_cutoff"] = max(
                0.0, min(1.0, comments["alpha_cutoff"]))
        else:
            material["alpha_cutoff"] = \
                image_maps_mod.DEFAULT_ALPHA_CUTOFF
            warnings.append(
                f"material '{name}' has an opacity image. Reblend "
                "has cutout transparency only, so it imports as a "
                "cutout at the usual halfway threshold.")
    elif opacity < 1.0:
        warnings.append(
            f"material '{name}' is partly transparent. Reblend has "
            "cutout transparency only, so this material will draw "
            "opaque.")

    ke = raw["ke"]
    if "emissive" in refs:
        glow = [max(0.0, v) for v in (ke or [1.0, 1.0, 1.0])]
        brightest = max(glow)
        if brightest > 0.0 and len({round(v, 9) for v in glow}) > 1:
            descriptor = refs["emissive"]
            refs["emissive"] = texture_io.with_operation(
                descriptor,
                {"kind": "tint",
                 "linear": [texture_io.srgb_to_linear(v / brightest)
                            for v in glow]},
                texture_io.derived_name(descriptor["name"],
                                        "emissive"))
        material["emissive_strength"] = comments.get(
            "emissive_strength", brightest)
    elif ke and max(ke) > 0.0:
        brightest = max(ke)
        rgba = [round(max(0.0, v) / brightest * 255.0) for v in ke] \
            + [255]
        refs["emissive"] = texture_io.constant_descriptor(
            rgba, f"{name}-emissive.png")
        material["emissive_strength"] = comments.get(
            "emissive_strength", brightest)

    if "map_transform" in comments and refs:
        material["map_transform"] = \
            image_maps_mod.normalize_map_transform(
                comments["map_transform"])
    elif transforms:
        usable = {role: t for role, t in transforms.items()
                   if texture_io.descriptor_problem(refs[role]) is None}
        compared = usable or transforms
        chosen_role = next(role for role in image_maps_mod.MAP_ROLES
                           if role in compared)
        chosen = compared[chosen_role]
        def values(t):
            return list(t["offset"]) + list(t["scale"]) + [t["rotation"]]
        if any(any(abs(a - b) > 1e-6
                   for a, b in zip(values(t), values(chosen)))
               for t in compared.values()):
            warnings.append(
                f"material '{name}' places its textures differently "
                "from each other, and Reblend moves every map "
                "together, so one placement was kept and the other "
                "maps may not line up.")
        if values(chosen) != [0.0, 0.0, 1.0, 1.0, 0.0]:
            material["map_transform"] = \
                image_maps_mod.normalize_map_transform(chosen)
    for role in image_maps_mod.MAP_ROLES:
        if role in refs:
            problem = texture_io.descriptor_problem(refs[role])
            if problem:
                warnings.append(
                    f"material '{name}': the "
                    f"{image_maps_mod.MAP_LABELS[role]} texture "
                    f"{problem}, so that map will be skipped.")
    return {"material": material,
            "texture_refs": {role: refs[role]
                             for role in image_maps_mod.MAP_ROLES
                             if role in refs}}


def _parse_mtllib(path, warnings):
    """{material name: {"material", "texture_refs"}} from an .mtl
    file. A missing or unreadable file warns and returns nothing.
    Unknown statements are skipped, never fatal; the Reblend
    comments our own exporter writes (exact cutoff, placement with
    rotation, flat colour, glow strength) are read back, and every
    other tool simply ignores them."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
    except OSError:
        warnings.append(
            f"Material file not found: {os.path.basename(path)}. "
            "Objects use the default color.")
        return {}
    folder = os.path.dirname(os.path.abspath(path))
    raw_materials = {}
    current = None

    def blank():
        return {"kd": None, "ke": None, "pr": None, "pm": None,
                "ns": None, "d": None, "tr": None, "maps": {},
                "bump": None, "unsupported": [], "comments": {}}

    for line in lines:
        text = line.strip()
        if not text:
            continue
        if text.startswith("#"):
            if current is None:
                continue
            comments = raw_materials[current]["comments"]
            match = re.match(r"#\s*Reblend\s+(\w+)\s+(.*)$", text)
            if not match:
                continue
            key, rest = match.group(1), match.group(2).strip()
            if key == "base_color" and re.fullmatch(
                    r"#[0-9a-fA-F]{6}", rest):
                comments["base_color"] = rest.lower()
            elif key in ("alpha_cutoff", "emissive_strength"):
                values = _mtl_floats(rest, 1)
                if values:
                    comments[key] = values[0]
            elif key == "map_transform":
                pairs = re.findall(
                    r"(offset|scale)\s+(\S+)\s+(\S+)", rest)
                rotation = re.search(r"rotation\s+(\S+)", rest)
                transform = {}
                for pair_key, first, second in pairs:
                    values = _mtl_floats(f"{first} {second}", 2)
                    if len(values) == 2:
                        transform[pair_key] = values
                if rotation:
                    values = _mtl_floats(rotation.group(1), 1)
                    if values:
                        transform["rotation"] = values[0]
                if transform:
                    comments["map_transform"] = transform
            continue
        parts = text.split(None, 1)
        keyword = parts[0]
        rest = parts[1] if len(parts) > 1 else ""
        lowered = keyword.lower()
        if lowered == "newmtl":
            names = rest.split()
            current = names[0] if names else None
            if current is not None:
                raw_materials.setdefault(current, blank())
            continue
        if current is None:
            continue
        raw = raw_materials[current]
        if lowered in ("kd", "ke"):
            values = _mtl_floats(rest, 3)
            if len(values) == 3:
                raw[lowered] = values
            elif lowered == "kd":
                warnings.append(
                    f"Material '{current}' has a bad diffuse color, "
                    "so the default color is used.")
                raw["kd"] = None
        elif lowered in ("pr", "pm", "ns", "d", "tr"):
            values = _mtl_floats(rest, 1)
            if values:
                raw[lowered] = values[0]
        elif lowered in _MTL_MAP_ROLES or lowered in ("map_bump",
                                                       "bump"):
            options, filename = _parse_texture_statement(rest)
            if not filename:
                warnings.append(
                    f"material '{current}' has a {keyword} statement "
                    "with no file, so it was skipped.")
                continue
            entry = {"path": filename, "options": options,
                     "keyword": keyword}
            if lowered in ("map_bump", "bump"):
                raw["bump"] = entry
            else:
                raw["maps"][_MTL_MAP_ROLES[lowered]] = entry
        elif lowered in _MTL_UNSUPPORTED_MAPS:
            if keyword not in raw["unsupported"]:
                raw["unsupported"].append(keyword)
        # Everything else (Ka, Ks, Ni, illum, sheen, clearcoat, ...)
        # has no Reblend field and is skipped.
    return {name: _finalize_mtl_material(name, raw, folder, warnings)
            for name, raw in raw_materials.items()}


def _resolve(index, count, what, line_no):
    """An .obj index (1-based, negative = relative to the end) to a
    0-based index, or a plain ObjError naming the line."""
    if index > 0:
        resolved = index - 1
    else:
        resolved = count + index
    if resolved < 0 or resolved >= count:
        raise ObjError(
            f"line {line_no}: a face refers to {what} {index}, but the "
            f"file has only {count}")
    return resolved


def _parse_face_ref(token, n_verts, n_uvs, n_normals, line_no):
    """One face corner (v, v/vt, v//vn or v/vt/vn) to a
    (vertex, uv, normal) tuple of 0-based indices, None where the
    file gives nothing."""
    fields = token.split("/")
    if len(fields) > 3 or not fields[0]:
        raise ObjError(f"line {line_no}: bad face corner '{token}'")
    try:
        vi = int(fields[0])
        vti = int(fields[1]) if len(fields) > 1 and fields[1] else None
        vni = int(fields[2]) if len(fields) > 2 and fields[2] else None
    except ValueError:
        raise ObjError(f"line {line_no}: bad face corner '{token}'")
    vi = _resolve(vi, n_verts, "vertex", line_no)
    vti = (_resolve(vti, n_uvs, "texture coordinate", line_no)
           if vti is not None else None)
    vni = (_resolve(vni, n_normals, "normal", line_no)
           if vni is not None else None)
    return (vi, vti, vni)


def parse_obj(path):
    """Read an .obj file into a parsed dict (see the module docstring).
    Raises ObjError with a plain message for a malformed file, and
    FileNotFoundError for a missing one."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()
    if not lines:
        raise ObjError("the file is empty")
    source = os.path.basename(path)
    folder = os.path.dirname(os.path.abspath(path))
    stem = os.path.splitext(source)[0]
    vertices, texcoords, normals = [], [], []
    material_defs = {}
    warnings = []
    # Groups: each o/g line starts a new object, except that a group
    # with no faces yet is just renamed — Blender writes `o Name`
    # followed by `g Name`, and that must not make an empty object.
    groups = [{"name": stem, "faces": [], "material": None,
               "materials_seen": []}]
    current = groups[0]

    def start_group(name):
        nonlocal current
        if current["faces"] and name != current["name"]:
            current = {"name": name, "faces": [], "material": None,
                       "materials_seen": []}
            groups.append(current)
        else:
            current["name"] = name

    for line_no, raw in enumerate(lines, 1):
        parts = raw.split()
        if not parts or parts[0].startswith("#"):
            continue
        kind = parts[0]
        if kind == "v":
            try:
                vertices.append((float(parts[1]), float(parts[2]),
                                 float(parts[3])))
            except (IndexError, ValueError):
                raise ObjError(
                    f"line {line_no}: a vertex has a bad number")
        elif kind == "vt":
            try:
                texcoords.append((float(parts[1]), float(parts[2])))
            except (IndexError, ValueError):
                raise ObjError(
                    f"line {line_no}: a texture coordinate has a bad "
                    "number")
        elif kind == "vn":
            try:
                normals.append((float(parts[1]), float(parts[2]),
                                float(parts[3])))
            except (IndexError, ValueError):
                raise ObjError(
                    f"line {line_no}: a normal has a bad number")
        elif kind in ("o", "g"):
            if len(parts) >= 2:
                start_group(parts[1])
        elif kind == "usemtl":
            if len(parts) >= 2:
                name = parts[1]
                if name not in current["materials_seen"]:
                    current["materials_seen"].append(name)
                if current["material"] is None:
                    current["material"] = name
                elif current["material"] != name:
                    warnings.append(
                        f"Object '{current['name']}' uses more than "
                        "one material; only the first was kept.")
        elif kind == "mtllib":
            for name in parts[1:]:
                material_defs.update(_parse_mtllib(
                    os.path.join(folder, name), warnings))
        elif kind == "f":
            if len(parts) < 4:
                warnings.append(
                    f"line {line_no}: a face has fewer than 3 corners "
                    "and was skipped.")
                continue
            corners = [_parse_face_ref(tok, len(vertices), len(texcoords),
                                       len(normals), line_no)
                       for tok in parts[1:]]
            # Fan triangulation: a quad becomes 2 triangles, an
            # n-gon becomes n-2.
            for i in range(1, len(corners) - 1):
                current["faces"].append(
                    (corners[0], corners[i], corners[i + 1]))
        # Every other line (s, l, p, vp, cstype, ...) is skipped —
        # never fatal.
    objects = [g for g in groups if g["faces"]]
    if not objects:
        raise ObjError("no faces found, so there is nothing to import")
    triangles = sum(len(g["faces"]) for g in objects)
    # De-duplicate warnings, keeping first-seen order: a file with
    # fifty multi-material groups warns once per group name, and the
    # same missing mtllib is not repeated per group.
    seen = set()
    unique_warnings = []
    for w in warnings:
        if w not in seen:
            seen.add(w)
            unique_warnings.append(w)
    report = {"objects": len(objects), "triangles": triangles,
              "warnings": unique_warnings}
    return {"format": "obj", "source": source, "path": path,
            "objects": objects, "vertices": vertices,
            "texcoords": texcoords, "normals": normals,
            # "materials" keeps its old shape (name to base colour
            # hex); the whole definitions, textures included, are
            # in "material_defs".
            "materials": {name: d["material"]["base_color"]
                          for name, d in material_defs.items()},
            "material_defs": material_defs,
            "warnings": unique_warnings,
            "report": report}


def _build_indexed(group, parsed, scale):
    """Indexed mesh for one group, using its authored normals (every
    corner has a vn). Vertices are keyed by the full v/vt/vn tuple,
    so a hard edge that shares a position and uv still gets its own
    vertex with its own normal."""
    vertices = parsed["vertices"]
    texcoords = parsed["texcoords"]
    normals = parsed["normals"]
    positions, norms, uvs, indices = [], [], [], []
    seen = {}
    for tri in group["faces"]:
        for vi, vti, vni in tri:
            key = (vi, vti, vni)
            idx = seen.get(key)
            if idx is None:
                idx = len(positions) // 3
                seen[key] = idx
                x, y, z = vertices[vi]
                positions.extend((x * scale, y * scale, z * scale))
                norms.extend(normals[vni])
                u, v = texcoords[vti] if vti is not None else (0.0, 0.0)
                uvs.extend((u, v))
            indices.append(idx)
    return {"positions": positions, "normals": norms, "uvs": uvs,
            "indices": indices}


def _build_computed(group, parsed, scale):
    """Indexed mesh for one group whose corners lack vn: build a soup
    with per-face normals, then weld it with the T2 angle rule, so
    smooth surfaces come out smooth and crisp edges stay crisp."""
    vertices = parsed["vertices"]
    texcoords = parsed["texcoords"]
    soup_positions, soup_normals, soup_uvs = [], [], []
    for tri in group["faces"]:
        pts = []
        for vi, vti, _vni in tri:
            x, y, z = vertices[vi]
            pts.append((x * scale, y * scale, z * scale))
        nx, ny, nz = geometry_mod.face_normal(*pts)
        for (vi, vti, _vni), pt in zip(tri, pts):
            soup_positions.extend(pt)
            soup_normals.extend((nx, ny, nz))
            u, v = texcoords[vti] if vti is not None else (0.0, 0.0)
            soup_uvs.extend((u, v))
    soup = {"positions": soup_positions, "normals": soup_normals,
            "uvs": soup_uvs, "tri_count": len(group["faces"])}
    welded = geometry_mod.weld_soup(soup)
    return {"positions": welded["positions"], "normals": welded["normals"],
            "uvs": welded["uvs"], "indices": welded["indices"]}


def build_meshes(parsed, scale=100.0):
    """[{name, mesh, material}] for a parsed .obj: one mesh object per
    group, positions scaled by `scale`. The material is the group's
    first usemtl mapped through the mtllib Kd colors, or the default
    gray when the file names no material."""
    out = []
    for group in parsed["objects"]:
        has_normals = all(vni is not None
                          for tri in group["faces"] for _vi, _vti, vni in tri)
        if has_normals:
            mesh = _build_indexed(group, parsed, scale)
        else:
            mesh = _build_computed(group, parsed, scale)
        mat_name = group["material"]
        definition = (parsed.get("material_defs") or {}).get(mat_name) \
            if mat_name else None
        if definition is None:
            color = parsed["materials"].get(mat_name, DEFAULT_COLOR) \
                if mat_name else DEFAULT_COLOR
            definition = {"material": {"base_color": color},
                          "texture_refs": {}}
        item = {"name": group["name"], "mesh": mesh,
                "material": copy.deepcopy(definition["material"])}
        if definition.get("texture_refs"):
            item["texture_refs"] = copy.deepcopy(
                definition["texture_refs"])
        out.append(item)
    return out


# --- export (T10) ------------------------------------------------------

# Reblend works in cm; .obj files are usually in meters. Export scales
# cm -> m, the mirror of the import default (100, meters -> cm): an
# export at 0.01 followed by an import at 100 round-trips the
# geometry (within float tolerance).
DEFAULT_EXPORT_SCALE = 0.01

# Shapes that default to smooth shading (T3) — mirrors
# scene.default_smooth_shading. A mesh object always uses its asset
# normals, so the rule only matters for primitives.
_SMOOTH_SHAPES = ("sphere", "cylinder", "cone", "torus")


def _sanitize_name(name):
    """A name safe for an .obj `o` or `usemtl` line. The importer
    reads only the first token of those lines, so spaces and path
    separators become dashes — the same rule as meshio._sanitize, so
    an exported name re-imports unchanged."""
    out = "".join(ch if (ch.isalnum() or ch in "._-") else "-"
                  for ch in str(name))
    while "--" in out:
        out = out.replace("--", "-")
    return out.strip(".-") or "object"


def _hex_to_rgb_fractions(value):
    """'#rrggbb' -> (r, g, b) in 0..1, or the default gray for a bad
    value (the same fallback as scene.hex_to_rgb)."""
    text = str(value).lstrip("#")
    try:
        return tuple(int(text[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    except ValueError:
        return (0.7, 0.7, 0.7)


def _deindex(mesh):
    """An indexed mesh (positions/normals/uvs + indices) to a soup:
    one corner per triangle vertex, in triangle order. The writer
    de-indexes on write (Design 2) — simple, correct, slightly
    larger files; nothing is re-welded."""
    positions, normals, uvs, indices = (mesh["positions"], mesh["normals"],
                                        mesh["uvs"], mesh["indices"])
    soup_pos, soup_nor, soup_uv = [], [], []
    for idx in indices:
        soup_pos.extend(positions[idx * 3:idx * 3 + 3])
        soup_nor.extend(normals[idx * 3:idx * 3 + 3])
        soup_uv.extend(uvs[idx * 2:idx * 2 + 2])
    return {"positions": soup_pos, "normals": soup_nor, "uvs": soup_uv,
            "tri_count": len(indices) // 3}


def _object_soup(obj, base_path):
    """(soup, warning) for one scene object in LOCAL space: the soup
    the viewport would draw — smooth objects through the indexed
    path (T3 averaged normals), flat objects as the raw soup, mesh
    objects de-indexed from their asset. A mesh whose asset cannot
    be loaded returns (None, warning naming the file); the caller
    skips it, never fakes it."""
    name = obj.get("name") or obj.get("id", "object")
    if obj.get("kind") == "light" or obj.get("shape") == "light":
        return None, (f"Light '{name}' was skipped: .obj files carry "
                      "geometry only, so lights do not export.")
    if obj.get("shape") == "mesh":
        if isinstance(obj.get("mesh_data"), dict):
            try:
                return _deindex(meshfile_mod.validate_mesh(
                    obj["mesh_data"])), None
            except ValueError as exc:
                return None, (f"Edited mesh could not be read ({exc}), "
                              f"so object '{name}' was skipped.")
        mesh_file = obj.get("mesh_file")
        if not mesh_file:
            return None, (f"Mesh object '{name}' has no mesh file, "
                          "so it was skipped.")
        path = mesh_file if os.path.isabs(mesh_file) else (
            os.path.join(base_path, mesh_file) if base_path else None)
        if path is None:
            return None, (f"Mesh file {mesh_file} cannot be found "
                          f"without a saved scene, so object '{name}' "
                          "was skipped.")
        try:
            mesh = meshfile_mod.load_mesh(path)
        except FileNotFoundError:
            return None, (f"Mesh file not found: {mesh_file}, so object "
                          f"'{name}' was skipped.")
        except (OSError, ValueError) as exc:
            return None, (f"Mesh file could not be read: {mesh_file} "
                          f"({exc}), so object '{name}' was skipped.")
        return _deindex(mesh), None
    smooth = obj.get("smooth_shading",
                     obj.get("shape") in _SMOOTH_SHAPES)
    if smooth:
        indexed = geometry_mod.tessellate_indexed(
            obj.get("shape", "box"), obj.get("params", {}))
        return _deindex(indexed), None
    return geometry_mod.tessellate(obj.get("shape", "box"),
                                   obj.get("params", {})), None


def _export_factors(material):
    """(roughness, metalness) for export, tolerant of a material
    that never went through the scene normalizer."""
    return (image_maps_mod.map_number(material.get("roughness"), 0.6,
                                      0.0, 1.0),
            image_maps_mod.map_number(material.get("metalness"), 0.0,
                                      0.0, 1.0))


def _prepare_export_textures(material, base_path, object_name):
    """({"maps": {role: payload}}, warnings) for one material,
    resolved at plan time so the export dialog shows missing and
    corrupt images, and the MTL limits, before anything is written.
    The images keep their original bytes: MTL references files, so
    no format conversion is forced here."""
    payloads, warnings = texture_io.collect_scene_maps(
        material, base_path, object_name)
    if payloads:
        transform = image_maps_mod.normalize_map_transform(
            material.get("map_transform"))
        if transform["rotation"] != 0.0:
            warnings.append(
                f"{object_name}: MTL has no standard map rotation, "
                "so the rotation is stored in a Reblend comment "
                "and other tools may ignore it.")
        if "alpha" in payloads:
            warnings.append(
                f"{object_name}: MTL has no alpha cutoff, so the "
                "cutoff is stored in a Reblend comment and other "
                "tools may treat the cutout as plain opacity.")
        if "emissive" in payloads and image_maps_mod.map_number(
                material.get("emissive_strength"), 1.0, 0.0) > 1.0:
            warnings.append(
                f"{object_name}: the emissive strength is past 1, "
                "which MTL carries in Ke and a Reblend comment, "
                "and other tools may clamp it.")
    return {"maps": payloads}, warnings


_MTL_EXPORT_KEYWORDS = {
    "base_color": "map_Kd", "normal": "norm",
    "roughness": "map_Pr", "metalness": "map_Pm", "ao": "map_AO",
    "alpha": "map_d", "emissive": "map_Ke",
}


def plan_export(objects, base_path=None):
    """([(obj, soup, material)], report) for an export: resolves each
    object's local-space soup and its image maps, skips
    non-geometry objects and unloadable meshes with a warning
    naming them. No files are written; the export dialog shows the
    report (missing and corrupt textures and the MTL limits
    included), and export_obj writes from the same plan. The item
    stays a 3-tuple: resolved texture payloads ride on the copied
    material under the private "_export_textures" key."""
    items = []
    warnings = []
    triangles = 0
    for obj in objects:
        name = obj.get("name") or obj.get("id", "object")
        # Lights (C3) are never meshes, and .obj has no lights at
        # all, so a light is skipped and the report says so by name
        # rather than the export quietly dropping it. Shape counts
        # as well as kind, as in scene._is_light.
        if obj.get("kind") == "light" or obj.get("shape") == "light":
            warnings.append(
                f"Light '{name}' was skipped: .obj files carry "
                "geometry only, so lights do not export.")
            continue
        if obj.get("kind", "object") != "object":
            warnings.append(
                f"Object '{name}' is not geometry, so it was skipped.")
            continue
        soup, warning = _object_soup(obj, base_path)
        if warning is not None:
            warnings.append(warning)
            continue
        triangles += soup["tri_count"]
        material = copy.deepcopy(obj.get("material") or {})
        if image_maps_mod.normalize_maps(material.get("maps")):
            textures, texture_warnings = _prepare_export_textures(
                material, base_path, name)
            material["_export_textures"] = textures
            warnings.extend(texture_warnings)
        items.append((obj, soup, material))
    report = {"objects": len(items), "triangles": triangles,
              "warnings": warnings}
    return items, report


def _normal_matrix(model):
    """The 3x3 inverse-transpose of the model's linear part, for
    transforming normals. A pure rotation comes back as itself; a
    non-uniform scale gets the correct (non-rotation) matrix, so the
    exported normals stay perpendicular to the transformed surface.
    The 4x4 inverse's upper 3x3 is the linear inverse, and the
    normal matrix is its transpose."""
    inv = geometry_mod.mat_inverse(model)
    return [[inv[j][i] for j in range(3)] for i in range(3)]


def _fmt(value):
    """A float formatted for the file: repr round-trips exactly, so
    an export at 0.01 followed by an import at 100 lands back on the
    original coordinates (within float tolerance)."""
    return repr(float(value))


def write_obj(items, path, scale=DEFAULT_EXPORT_SCALE,
              base_path=None):
    """Write planned export items to path (.obj), the .mtl next to
    it (same stem), and any image maps into a ``<stem>_textures``
    folder beside them, deduped by bytes. Vertices go through the
    object's world transform (position, rotation, scale) and the
    export scale; normals go through the inverse-transpose and are
    re-normalized. One material per distinct exported look (colour,
    factors, image bytes, placement, cutoff, glow). The MTL carries
    Kd, Pr/Pm with the classic Ns beside them, Ke, and the PBR map
    statements; what MTL cannot say (cutoff, map rotation, the exact
    flat colour behind a map) rides in Reblend comments our importer
    reads back and other tools ignore. A missing or corrupt image
    was already left out at plan time, so no broken reference is
    written. Raises OSError when the files cannot be written; the
    writer does not create the destination folder."""
    # Planned items already exclude lights (C3, with warnings); a
    # direct caller gets the same guarantee, just no report to warn
    # in — a light is never written as a mesh.
    items = [item for item in items
             if item[0].get("kind") != "light"
             and item[0].get("shape") != "light"]
    stem = os.path.splitext(path)[0]
    mtl_path = stem + ".mtl"
    mtl_name = os.path.basename(mtl_path)
    records = {}
    taken = set()
    item_records = []
    for obj, _soup, material in items:
        object_name = str(obj.get("name") or obj.get("id", "object"))
        export_textures = material.get("_export_textures")
        if export_textures is None and image_maps_mod.normalize_maps(
                material.get("maps")):
            export_textures, _warnings = _prepare_export_textures(
                material, base_path, object_name)
        payloads = (export_textures or {}).get("maps") or {}
        color = str(material.get("base_color", DEFAULT_COLOR)).lower()
        roughness, metalness = _export_factors(material)
        transform = image_maps_mod.normalize_map_transform(
            material.get("map_transform")) if payloads else None
        cutoff = image_maps_mod.map_number(
            material.get("alpha_cutoff"),
            image_maps_mod.DEFAULT_ALPHA_CUTOFF, 0.0, 1.0) \
            if "alpha" in payloads else None
        strength = image_maps_mod.map_number(
            material.get("emissive_strength"),
            image_maps_mod.DEFAULT_EMISSIVE_STRENGTH, 0.0) \
            if "emissive" in payloads else None
        key = (color, roughness, metalness,
               tuple((role, texture_io.payload_key(payloads[role]))
                     for role in image_maps_mod.MAP_ROLES
                     if role in payloads),
               (tuple(transform["offset"]), tuple(transform["scale"]),
                transform["rotation"]) if transform else None,
               cutoff, strength)
        if key not in records:
            base = _sanitize_name("mat_" + color.lstrip("#"))
            name = base
            n = 2
            while name in taken:
                name = f"{base}-{n}"
                n += 1
            taken.add(name)
            records[key] = {"name": name, "color": color,
                            "roughness": roughness,
                            "metalness": metalness,
                            "payloads": payloads,
                            "transform": transform, "cutoff": cutoff,
                            "strength": strength, "refs": {}}
        item_records.append(records[key])
    if any(record["payloads"] for record in records.values()):
        parent = os.path.dirname(path) or "."
        if not os.path.isdir(parent):
            raise FileNotFoundError(
                2, "No such file or directory", path)
        folder_name = _sanitize_name(os.path.basename(stem)) \
            + "_textures"
        cache = {}
        for record in records.values():
            for role in image_maps_mod.MAP_ROLES:
                payload = record["payloads"].get(role)
                if payload is None:
                    continue
                filename = texture_io.write_deduped(
                    os.path.join(parent, folder_name),
                    texture_io.safe_file_name(payload["name"],
                                              payload["format"]),
                    payload["data"], cache)
                record["refs"][role] = f"{folder_name}/{filename}"
    obj_lines = ["# Reblend export", f"mtllib {mtl_name}"]
    corner = 0  # running 1-based vertex index across the whole file
    for (obj, soup, material), record in zip(items, item_records):
        name = _sanitize_name(obj.get("name") or obj.get("id", "object"))
        obj_lines.append(f"o {name}")
        obj_lines.append(f"usemtl {record['name']}")
        model = geometry_mod.compose_matrix(
            obj.get("position", [0.0, 0.0, 0.0]),
            obj.get("rotation", [0.0, 0.0, 0.0]),
            obj.get("scale", [1.0, 1.0, 1.0]))
        nmat = _normal_matrix(model)
        pos, nor, uv = soup["positions"], soup["normals"], soup["uvs"]
        corners = len(pos) // 3
        for i in range(corners):
            x, y, z = geometry_mod.apply_matrix(
                model, (pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]))
            obj_lines.append(f"v {_fmt(x * scale)} {_fmt(y * scale)} "
                             f"{_fmt(z * scale)}")
        for i in range(corners):
            obj_lines.append(f"vt {_fmt(uv[i * 2])} {_fmt(uv[i * 2 + 1])}")
        for i in range(corners):
            nx = (nmat[0][0] * nor[i * 3] + nmat[0][1] * nor[i * 3 + 1]
                  + nmat[0][2] * nor[i * 3 + 2])
            ny = (nmat[1][0] * nor[i * 3] + nmat[1][1] * nor[i * 3 + 1]
                  + nmat[1][2] * nor[i * 3 + 2])
            nz = (nmat[2][0] * nor[i * 3] + nmat[2][1] * nor[i * 3 + 1]
                  + nmat[2][2] * nor[i * 3 + 2])
            length = math.sqrt(nx * nx + ny * ny + nz * nz)
            if length < 1e-9:
                nx, ny, nz = 0.0, 0.0, 1.0
            else:
                nx, ny, nz = nx / length, ny / length, nz / length
            obj_lines.append(f"vn {_fmt(nx)} {_fmt(ny)} {_fmt(nz)}")
        for t in range(soup["tri_count"]):
            a = corner + t * 3 + 1
            obj_lines.append(f"f {a}/{a}/{a} {a + 1}/{a + 1}/{a + 1} "
                             f"{a + 2}/{a + 2}/{a + 2}")
        corner += corners
    mtl_lines = ["# Reblend export"]
    for record in records.values():
        mtl_lines.append(f"newmtl {record['name']}")
        mtl_lines.append(f"# Reblend base_color {record['color']}")
        # The shader does not tint a base colour map, so Kd is white
        # when one rides along; the comment above keeps the stored
        # flat colour for a Reblend re-import.
        kd = (1.0, 1.0, 1.0) if "base_color" in record["refs"] \
            else _hex_to_rgb_fractions(record["color"])
        mtl_lines.append("Kd %.4f %.4f %.4f" % kd)
        mtl_lines.append(f"Pr {_fmt(record['roughness'])}")
        mtl_lines.append(f"Pm {_fmt(record['metalness'])}")
        mtl_lines.append(
            f"Ns {_fmt(1000.0 * (1.0 - record['roughness']) ** 2)}")
        if record["strength"] is not None:
            strength = record["strength"]
            mtl_lines.append(
                f"Ke {_fmt(strength)} {_fmt(strength)} "
                f"{_fmt(strength)}")
            mtl_lines.append(
                f"# Reblend emissive_strength {_fmt(strength)}")
        if record["cutoff"] is not None:
            mtl_lines.append("d 1.0")
            mtl_lines.append(
                f"# Reblend alpha_cutoff {_fmt(record['cutoff'])}")
        transform = record["transform"]
        options = ""
        if transform is not None:
            if transform != image_maps_mod.normalize_map_transform(None):
                mtl_lines.append(
                    "# Reblend map_transform offset "
                    f"{_fmt(transform['offset'][0])} "
                    f"{_fmt(transform['offset'][1])} scale "
                    f"{_fmt(transform['scale'][0])} "
                    f"{_fmt(transform['scale'][1])} rotation "
                    f"{_fmt(transform['rotation'])}")
            offset, scale = _reblend_to_mtl_options(transform)
            if offset != [0.0, 0.0] or scale != [1.0, 1.0]:
                options = (f"-o {_fmt(offset[0])} {_fmt(offset[1])} "
                           f"0.0 -s {_fmt(scale[0])} {_fmt(scale[1])} "
                           "1.0 ")
        for role in image_maps_mod.MAP_ROLES:
            ref = record["refs"].get(role)
            if ref is None:
                continue
            shown = f'"{ref}"' if " " in ref else ref
            mtl_lines.append(
                f"{_MTL_EXPORT_KEYWORDS[role]} {options}{shown}")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(obj_lines) + "\n")
    with open(mtl_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(mtl_lines) + "\n")


def export_obj(objects, path, scale=DEFAULT_EXPORT_SCALE, base_path=None):
    """The one .obj export entry point: plan the export (resolve
    geometry, skip what cannot be written, with warnings), write the
    .obj + .mtl pair, and return the report {objects, triangles,
    warnings}. Raises OSError when the files cannot be written."""
    items, report = plan_export(objects, base_path)
    write_obj(items, path, scale, base_path=base_path)
    return report
