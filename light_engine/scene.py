"""Scene data: JSON format, defaults, save/load. No Qt here.

Scene JSON (format v2, T6):
  {
    "name": "...", "version": 2,
    "objects": [ { "id", "name", "shape", "params",
                   "kind": "object" | "emitter" | "light"
                           (default "object"),
                   "light": { ... } (light objects only, C3 — shape
                           is "light", params is {}, and the dict is
                           {type: "sun"|"point"|"spot"|"disc"|"sphere",
                           color,
                           intensity, falloff, radius, spot_angle,
                           spot_blend, shadow, shadow_bias}; see
                           default_light_params. A light shines
                           along its rotated local -Z, so rotation
                           [0, 0, 0] is straight down — see
                           light_direction),
                   "emitter": { ... } (emitter objects only, T16 — see
                           default_emitter_params: shape, rate, lifetime,
                           speed, size, colors, opacity, gravity factor,
                           drag, wind response, turbulence, attract,
                           collide, seed, preset),
                   "mesh_file": "assets/....mesh.json" (mesh objects, T7;
                           geometry comes from that asset file — see
                           meshfile.py for the .mesh.json schema),
                   "mesh_data": {positions, normals, uvs, indices}
                           (M1 edited meshes only; authoritative over
                           mesh_file so undo, save, and export all see
                           the same geometry),
                   "mesh_revision": int (M1 buffer invalidation),
                   "position": [x, y, z], "rotation": [rx, ry, rz] (degrees),
                   "scale": [sx, sy, sz],
                   "smooth_shading": true|false (default by shape, T3),
                   "cast_shadow": true|false (default true, T5),
                   "receive_shadow": true|false (default true, T5),
                   "material": { "base_color": "#rrggbb", "roughness": 0..1,
                                 "metalness": 0..1,
                                 "style": "none" | a style key from
                                        textures.STYLES (PO1 — the
                                        procedural material library),
                                 "texture": mirrors "style" (the
                                        viewport reads this key; old
                                        scenes store only "texture"
                                        with a pre-PO1 name, mapped
                                        at load — see
                                        LEGACY_TEXTURE_MAP),
                                 "params": { ... } (PO2 — the style's
                                        knob values; overrides only,
                                        so a missing key means the
                                        style's default and an old
                                        scene's {} renders exactly
                                        as before),
                                 "maps": {role: path} (TX — image
                                        PBR maps, see image_maps.py;
                                        {} in old scenes),
                                 "map_transform": {"offset": [0, 0],
                                        "scale": [1, 1], "rotation": 0.0}
                                        (TX — one UV transform shared
                                        by every map, rotation in
                                        degrees),
                                 "alpha_cutoff": 0.5,
                                 "emissive_strength": 1.0 (TX),
                                 "density": 1.0, "friction": 0.5,
                                 "restitution": 0.3 (T19 — physics, see
                                 Design 8; missing in old scenes,
                                 defaults apply) } } ],
    "cameras": [ { "name", "position": [x, y, z], "look_at": [x, y, z] } ],
    "lights":  [ { "name", "kind": "ambient",
                   "position": [x, y, z], "color": "#rrggbb",
                   "intensity": float } ]
               (C3 — the ambient entry is the SOLE entry left here;
               real lights are scene objects, above. An old scene's
               "key"/"fill"/"rim" entries migrate at load into point
               light objects with falloff 0, in key/fill/rim shading
               order, so an old scene shades exactly as before),
    "film": { "look": "aces", "exposure_stops": 0.0,
              "transparent_background": false }
              (C4 — the shaded picture's analytic look and
              exposure, plus transparent PNG backgrounds;
              missing in old scenes, and the defaults are the
              exact ACES picture those scenes always had),
    "world": { "gravity": [0, 0, -981], "wind": [0, 0, 0],
               "wind_gust": { "amplitude": 0.0, "frequency": 0.0 } }
               (T16 — scene gravity + wind for particles/physics;
               missing entirely in old scenes, defaults apply),
    "physics": { object_id: { ... } } (T18 — preserved, not used yet),
    "animation": { "fps": 24, "end_frame": 48,
                   "keys": { object_id: { "position": [[frame, [x,y,z]], ...],
                                          "rotation": [...], "scale": [...] } } }
  }
Units are cm, z-up. Loading is tolerant: missing fields get defaults,
and v1 scenes load with defaults for every new field (smooth normals
on for curved primitives, shadows on, kind "object"). Save always
writes v2; no v1 writer is kept.
"""
from __future__ import annotations

import copy
import json
import math
import os
import uuid

from .geometry import apply_matrix, compose_matrix, default_params
from .image_maps import (DEFAULT_ALPHA_CUTOFF, DEFAULT_EMISSIVE_STRENGTH,
                         map_number, normalize_map_transform,
                         normalize_maps)
from .textures import (LEGACY_TEXTURE_MAP, STYLES, resolve_layout,
                        style_look)

# Every texture value a material may carry: "none" plus every style
# key in the PO1 library.
TEXTURES = ("none",) + tuple(STYLES)
MATERIAL_DEFAULTS = {"base_color": "#b0b0b0", "roughness": 0.6,
                     "metalness": 0.0, "style": "none",
                     "texture": "none", "params": {},
                     "layout": "solid", "layout_size": {},
                     "wear": {},
                     "maps": {},
                     "map_transform": {"offset": [0.0, 0.0],
                                       "scale": [1.0, 1.0],
                                       "rotation": 0.0},
                     "alpha_cutoff": DEFAULT_ALPHA_CUTOFF,
                     "emissive_strength": DEFAULT_EMISSIVE_STRENGTH,
                     "density": 1.0, "friction": 0.5,
                     "restitution": 0.3}

# Material physics presets (T19, Design 8): real-world-ish handbook
# midpoints — friction and restitution are pair-dependent in reality,
# so these are standard midpoints, not laboratory measurements. The
# visual hint (roughness / metalness) is what "also set look" applies;
# it is never written silently. The preset name is never stored — only
# the three numbers are, so a scene file stays self-describing; the
# picker derives the name from the numbers (material_preset_for).
MATERIAL_PRESETS = {
    "balsa_wood": {"display": "Balsa wood", "density": 0.16,
                   "friction": 0.4, "restitution": 0.3,
                   "roughness": 0.8, "metalness": 0.0},
    "pine_wood": {"display": "Pine wood", "density": 0.5,
                  "friction": 0.4, "restitution": 0.3,
                  "roughness": 0.7, "metalness": 0.0},
    "oak_wood": {"display": "Oak wood", "density": 0.75,
                 "friction": 0.45, "restitution": 0.35,
                 "roughness": 0.6, "metalness": 0.0},
    "cork": {"display": "Cork", "density": 0.24, "friction": 0.5,
             "restitution": 0.2, "roughness": 0.9, "metalness": 0.0},
    "steel": {"display": "Steel", "density": 7.8, "friction": 0.3,
              "restitution": 0.6, "roughness": 0.3, "metalness": 1.0},
    "aluminium": {"display": "Aluminium", "density": 2.7,
                  "friction": 0.35, "restitution": 0.4,
                  "roughness": 0.4, "metalness": 1.0},
    "copper": {"display": "Copper", "density": 9.0, "friction": 0.3,
               "restitution": 0.5, "roughness": 0.25, "metalness": 1.0},
    "gold": {"display": "Gold", "density": 19.3, "friction": 0.3,
             "restitution": 0.4, "roughness": 0.15, "metalness": 1.0},
    "stone": {"display": "Stone / concrete", "density": 2.4,
              "friction": 0.7, "restitution": 0.1,
              "roughness": 0.9, "metalness": 0.0},
    "glass": {"display": "Glass", "density": 2.5, "friction": 0.2,
              "restitution": 0.5, "roughness": 0.05, "metalness": 0.0},
    "rubber": {"display": "Rubber", "density": 1.1, "friction": 0.9,
               "restitution": 0.8, "roughness": 0.9, "metalness": 0.0},
    "plastic": {"display": "Plastic", "density": 1.2, "friction": 0.4,
                "restitution": 0.4, "roughness": 0.5, "metalness": 0.0},
    "ice": {"display": "Ice", "density": 0.9, "friction": 0.05,
            "restitution": 0.2, "roughness": 0.1, "metalness": 0.0},
    "cloth": {"display": "Cloth", "density": 0.3, "friction": 0.6,
              "restitution": 0.05, "roughness": 1.0, "metalness": 0.0},
    "water": {"display": "Water (as a body)", "density": 1.0,
              "friction": 0.1, "restitution": 0.0,
              "roughness": 0.05, "metalness": 0.0},
}

# Emitter parameter set (T16, Design 5 revised). The emitter dict lives
# on the object under "emitter" — the object's "params" stay the
# primitive geometry params, so the two never collide.
EMITTER_SHAPES = ("point", "box", "sphere", "cone")
EMITTER_COLLIDE = ("none", "kill", "bounce")
EMITTER_PRESETS = ("custom", "fire", "smoke", "sparks", "rain",
                   "snow", "dust", "water")
DEFAULT_GRAVITY = [0.0, 0.0, -981.0]  # cm/s^2, z-up


def _clamp(value, low, high, default):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, value))


def _hex_color(value, default):
    text = str(value or "").strip()
    if len(text) == 7 and text.startswith("#"):
        try:
            int(text[1:], 16)
            return text.lower()
        except ValueError:
            pass
    return default


# Film looks (C4). The order is the shader's uLook order in
# shaders.py: Standard, ACES, AgX-like, PBR Neutral, False Color.
# ACES at 0 stops is the old renderer's exact default, so an old
# scene needs no migration guess and changes no pixel.
FILM_LOOKS = (
    ("standard", "Standard"),
    ("aces", "ACES Filmic"),
    ("agx", "AgX-like"),
    ("pbr_neutral", "PBR Neutral"),
    ("false_color", "False Color"),
)
FILM_LOOK_KEYS = tuple(key for key, _label in FILM_LOOKS)


def default_film(overrides=None):
    """The top-level "film" section (C4), normalized whole.

    ``look`` is one of FILM_LOOK_KEYS; ``exposure_stops`` is any
    finite number of stops, with no Reblend floor or ceiling (the
    GUI slider's -3..+3 travel is only a handy drag range, and a
    typed value past it is stored exactly); and
    ``transparent_background`` is a real bool. A missing section,
    an unknown look, a bool or non-finite exposure, or a mistyped
    flag takes the old ACES, 0 stops, opaque default field by
    field, so a hand-edited file can lose one bad field without
    losing the good ones beside it.
    """
    film = {"look": "aces", "exposure_stops": 0.0,
            "transparent_background": False}
    if not isinstance(overrides, dict):
        return film
    if overrides.get("look") in FILM_LOOK_KEYS:
        film["look"] = overrides["look"]
    film["exposure_stops"] = _finite_number(
        overrides.get("exposure_stops"), 0.0)
    if isinstance(overrides.get("transparent_background"), bool):
        film["transparent_background"] = \
            overrides["transparent_background"]
    return film


def film_settings(scene):
    """One scene's film settings as a normalized copy. Reading a
    hand-built or old scene never writes into it."""
    return default_film(
        scene.get("film") if isinstance(scene, dict) else None)



def exposure_multiplier(stops):
    """2**stops for the shader, finite for every stored value.

    The scene stores any finite number of stops. Past about 40
    stops either way the picture is already white or black for
    any colour this renderer can shade, so the multiplier stops
    growing there instead of handing GLSL an infinity; the stored
    number itself is never changed.
    """
    try:
        stops = float(stops)
    except (TypeError, ValueError, OverflowError):
        return 1.0
    if not math.isfinite(stops):
        return 1.0
    return 2.0 ** max(-40.0, min(40.0, stops))

def default_world(overrides=None):
    """The top-level "world" section: scene gravity + wind (T16).
    Tolerant: a missing or mistyped section gets the defaults."""
    world = {"gravity": list(DEFAULT_GRAVITY), "wind": [0.0, 0.0, 0.0],
             "wind_gust": {"amplitude": 0.0, "frequency": 0.0}}
    if not isinstance(overrides, dict):
        return world
    for key in ("gravity", "wind"):
        try:
            vals = [float(v) for v in overrides.get(key, world[key])]
            if len(vals) == 3:
                world[key] = vals
        except (TypeError, ValueError):
            pass
    gust = overrides.get("wind_gust")
    if isinstance(gust, dict):
        world["wind_gust"]["amplitude"] = _clamp(
            gust.get("amplitude", 0.0), 0.0, 1e9, 0.0)
        world["wind_gust"]["frequency"] = _clamp(
            gust.get("frequency", 0.0), 0.0, 1e9, 0.0)
    return world


def default_emitter_params(overrides=None):
    """The full emitter parameter set (T16, Design 5). Units are cm and
    seconds. Every value is validated: an unknown shape / collide mode /
    preset falls back to its default, numbers clamp into range, and a
    mistyped value keeps the default — loading never fails on a bad
    emitter dict. Nothing here refuses: rate and lifetime only clamp
    at zero (a zero rate simply emits nothing)."""
    params = {
        # Emission shape: point (one spot), box (volume), sphere
        # (volume), cone (apex + direction cone). box_size and
        # sphere_radius size the volume shapes.
        "shape": "point",
        "box_size": [20.0, 20.0, 20.0],
        "sphere_radius": 10.0,
        # Emission: particles per second, seconds of life.
        "rate": 60.0,
        "lifetime": 1.0,
        "lifetime_spread": 0.3,
        # Initial velocity: cm/s along the emitter's forward (+Z,
        # rotated by the object rotation), inside the spread cone.
        "speed": 50.0,
        "speed_spread": 0.3,
        "spread": 15.0,
        # Appearance over life: start size in cm, growth factor at
        # death (smoke grows ~3x, sparks shrink to 0), colors
        # interpolated start -> end, opacity fades as fractions of
        # life (fade in over the first 10%, out over the last 30%).
        "size": 5.0,
        "size_over_life": 1.0,
        "color_start": "#ffffff",
        "color_end": "#ffffff",
        "opacity": {"fade_in": 0.1, "fade_out": 0.3},
        # Forces: gravity_factor multiplies the scene gravity (1 =
        # normal, 0 = floats, negative = rises); drag is the linear
        # drag coefficient (0 = none); wind_response 0-1 is how much
        # the global wind pushes this emitter's particles.
        "gravity_factor": 1.0,
        "drag": 0.0,
        "wind_response": 0.5,
        # Turbulence is the analytic sine wobble strength in cm
        # (T16). Position-dependent turbulence is stepped mode (T18).
        "turbulence": 0.0,
        # Attraction is stepped-only (T18): {"target": object_id,
        # "strength": float} or None. Stored now, ignored by the
        # analytic sim. Collide: "kill" removes a particle at floor
        # impact (analytic, T16); "bounce" needs stepped mode (T18).
        "attract": None,
        "collide": "none",
        # Seed: same seed + same params = same particles, always.
        "seed": 0,
        # Preset: the name the parameters came from ("custom" once
        # any parameter is edited by hand). The parameters are the
        # stored state; the name is a convenience for the picker.
        "preset": "custom",
    }
    if not isinstance(overrides, dict):
        return params
    if overrides.get("shape") in EMITTER_SHAPES:
        params["shape"] = overrides["shape"]
    try:
        vals = [float(v) for v in overrides.get("box_size",
                                                params["box_size"])]
        if len(vals) == 3:
            params["box_size"] = [max(0.0, v) for v in vals]
    except (TypeError, ValueError):
        pass
    params["sphere_radius"] = _clamp(
        overrides.get("sphere_radius", params["sphere_radius"]),
        0.0, 1e9, params["sphere_radius"])
    params["rate"] = _clamp(overrides.get("rate", params["rate"]),
                            0.0, 1e9, params["rate"])
    # Lifetime 0 would mean no particle is ever alive; the floor is a
    # normalization, not a refusal — a 10 ms life still emits.
    params["lifetime"] = _clamp(overrides.get("lifetime",
                                              params["lifetime"]),
                                0.01, 1e9, params["lifetime"])
    params["lifetime_spread"] = _clamp(
        overrides.get("lifetime_spread", params["lifetime_spread"]),
        0.0, 1.0, params["lifetime_spread"])
    params["speed"] = _clamp(overrides.get("speed", params["speed"]),
                             0.0, 1e9, params["speed"])
    params["speed_spread"] = _clamp(
        overrides.get("speed_spread", params["speed_spread"]),
        0.0, 1.0, params["speed_spread"])
    params["spread"] = _clamp(overrides.get("spread", params["spread"]),
                              0.0, 180.0, params["spread"])
    params["size"] = _clamp(overrides.get("size", params["size"]),
                            0.01, 1e9, params["size"])
    params["size_over_life"] = _clamp(
        overrides.get("size_over_life", params["size_over_life"]),
        0.0, 1e9, params["size_over_life"])
    params["color_start"] = _hex_color(
        overrides.get("color_start"), params["color_start"])
    params["color_end"] = _hex_color(overrides.get("color_end"),
                                     params["color_end"])
    opacity = overrides.get("opacity")
    if isinstance(opacity, dict):
        params["opacity"] = {
            "fade_in": _clamp(opacity.get("fade_in", 0.1),
                              0.0, 1.0, 0.1),
            "fade_out": _clamp(opacity.get("fade_out", 0.3),
                               0.0, 1.0, 0.3),
        }
    params["gravity_factor"] = _clamp(
        overrides.get("gravity_factor", params["gravity_factor"]),
        -1e9, 1e9, params["gravity_factor"])
    params["drag"] = _clamp(overrides.get("drag", params["drag"]),
                            0.0, 1e9, params["drag"])
    params["wind_response"] = _clamp(
        overrides.get("wind_response", params["wind_response"]),
        0.0, 1.0, params["wind_response"])
    params["turbulence"] = _clamp(
        overrides.get("turbulence", params["turbulence"]),
        0.0, 1e9, params["turbulence"])
    attract = overrides.get("attract")
    if isinstance(attract, dict) and attract.get("target"):
        params["attract"] = {
            "target": str(attract["target"]),
            "strength": _clamp(attract.get("strength", 0.0),
                               -1e9, 1e9, 0.0),
        }
    if overrides.get("collide") in EMITTER_COLLIDE:
        params["collide"] = overrides["collide"]
    try:
        params["seed"] = int(overrides.get("seed", 0))
    except (TypeError, ValueError):
        params["seed"] = 0
    if overrides.get("preset") in EMITTER_PRESETS:
        params["preset"] = overrides["preset"]
    return params
# Shapes that default to smooth shading (T3): curved primitives.
# Box and plane default flat, so their edges stay crisp.
SMOOTH_SHAPES = ("sphere", "cylinder", "cone", "torus")


def default_smooth_shading(shape):
    """Smooth shading default for a shape."""
    return shape in SMOOTH_SHAPES


def _material_number(value, default, low=None, high=None):
    """One material physics number, tolerant (T19): a missing or
    malformed value (a string, None, a bool) falls back to the
    default, never crashes. A real number is clamped to the given
    range — density and friction have no upper bound (gold is 19.3,
    friction runs 0 to 1 and past), restitution is 0 to 1."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    number = float(value)
    if low is not None:
        number = max(low, number)
    if high is not None:
        number = min(high, number)
    return number


def material_preset_for(mat):
    """The preset whose three physics numbers match a material's
    exactly, or "custom". The preset name is never stored (Design
    8) — the picker derives it from the numbers every time, so a
    hand-edit to exactly steel's numbers shows steel, and any other
    edit shows custom."""
    density = _material_number(mat.get("density"), 1.0, 0.0)
    friction = _material_number(mat.get("friction"), 0.5, 0.0)
    restitution = _material_number(mat.get("restitution"), 0.3, 0.0, 1.0)
    for name, preset in MATERIAL_PRESETS.items():
        if (preset["density"] == density
                and preset["friction"] == friction
                and preset["restitution"] == restitution):
            return name
    return "custom"


def resolve_material_style(overrides):
    """The style a material stores (PO1): the "style" key when it
    names a real style (or "none"), else the legacy "texture" name
    mapped through LEGACY_TEXTURE_MAP (old scenes store only
    "texture"), else "none". Never raises, never returns an
    unknown style."""
    if overrides:
        style = overrides.get("style")
        if style in STYLES or style == "none":
            return style
        return LEGACY_TEXTURE_MAP.get(overrides.get("texture"), "none")
    return "none"


def default_material(overrides=None):
    mat = dict(MATERIAL_DEFAULTS)
    if overrides:
        for key in MATERIAL_DEFAULTS:
            if key in overrides:
                mat[key] = overrides[key]
    # "style" is canonical (PO1); "texture" mirrors it — the
    # viewport reads "texture", so the two stay equal and no
    # viewport change is needed. An old scene's "texture" name
    # maps to its style here (see resolve_material_style).
    mat["style"] = resolve_material_style(overrides)
    mat["texture"] = mat["style"]
    # A style's look (F-COLOR): when the material names a style
    # but carries no explicit look of its own, the style supplies
    # it — oak is brown, brick is red-brown — so a styled
    # material reads as its name instead of as grey with a
    # pattern on it. An explicit base_color / roughness /
    # metalness always wins: old scenes store all three, so they
    # render exactly as before, and a user's custom color
    # survives. Each key is independent — a material with an
    # explicit color but no roughness gets the style's roughness
    # only. A style-less material keeps the grey default.
    if mat["style"] in STYLES:
        look = style_look(mat["style"])
        if not overrides or "base_color" not in overrides:
            mat["base_color"] = look["base_color"]
        if not overrides or "roughness" not in overrides:
            mat["roughness"] = look["roughness"]
        if not overrides or "metalness" not in overrides:
            mat["metalness"] = look["metalness"]
    # "layout" (PO4): how the pattern is laid, in real centimetres.
    # Resolved against the style, so a stored layout from another
    # style (or a mistyped one) becomes the style's default —
    # brick defaults to "stretcher", everything else to "solid".
    # "layout_size" holds the piece sizes as overrides only, like
    # "params": {} means the layout's defaults. Normalized to a
    # fresh dict on every call, for the same shared-{} reason.
    mat["layout"] = resolve_layout(mat["style"], mat.get("layout"))
    raw_sizes = mat.get("layout_size")
    if isinstance(raw_sizes, dict):
        mat["layout_size"] = {
            key: float(value)
            for key, value in raw_sizes.items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)}
    else:
        mat["layout_size"] = {}
    # "params" (PO2): the style's knob values, overrides only.
    # Normalized to a fresh dict on every call — MATERIAL_DEFAULTS
    # holds one shared {} and a shallow copy must never leak it
    # into two materials. A missing or mistyped value is {}, and
    # a non-number value is dropped (the merge in textures would
    # ignore it anyway); unknown keys are kept, so a scene written
    # by a newer Reblend keeps its values.
    raw_params = mat.get("params")
    if isinstance(raw_params, dict):
        mat["params"] = {
            key: float(value)
            for key, value in raw_params.items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)}
    else:
        mat["params"] = {}
    # "wear" (PO5): the weather/age values, overrides only like
    # "params" — {} means clean and dry, no cracks. Normalized
    # the same way: numbers kept, everything else dropped, a
    # fresh dict on every call. The style filter and the clamps
    # live in textures.merged_wear, which the viewport calls at
    # draw time — the scene keeps the stored values as they are.
    raw_wear = mat.get("wear")
    if isinstance(raw_wear, dict):
        mat["wear"] = {
            key: float(value)
            for key, value in raw_wear.items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)}
    else:
        mat["wear"] = {}
    # Image maps (TX): "maps" is {role: path} for the seven PBR
    # roles, "map_transform" the one UV transform they all share,
    # plus the cutout threshold and the glow strength. All additive:
    # an old scene has none of the keys and normalizes to {}, the
    # identity transform, and the defaults, so it renders exactly as
    # before. The normalizers live in image_maps (the module the
    # window and the viewport read too) and hand back fresh dicts on
    # every call, for the same shared-{} reason as "params" above.
    # The cutoff is a fraction; the strength only floors at zero —
    # how bright a glow may be is the user's call, not a cap here.
    mat["maps"] = normalize_maps(mat.get("maps"))
    mat["map_transform"] = normalize_map_transform(
        mat.get("map_transform"))
    mat["alpha_cutoff"] = map_number(mat.get("alpha_cutoff"),
                                     DEFAULT_ALPHA_CUTOFF, 0.0, 1.0)
    mat["emissive_strength"] = map_number(
        mat.get("emissive_strength"), DEFAULT_EMISSIVE_STRENGTH, 0.0)
    mat["roughness"] = max(0.0, min(1.0, float(mat["roughness"])))
    mat["metalness"] = max(0.0, min(1.0, float(mat["metalness"])))
    mat["density"] = _material_number(mat["density"], 1.0, 0.0)
    mat["friction"] = _material_number(mat["friction"], 0.5, 0.0)
    mat["restitution"] = _material_number(mat["restitution"], 0.3,
                                          0.0, 1.0)
    return mat


def new_object(shape, name=None, position=None, params=None, material=None):
    obj = {
        "id": uuid.uuid4().hex[:12],
        "name": name or shape.capitalize(),
        "shape": shape,
        "params": params if params is not None else default_params(shape),
        "position": list(position or [0.0, 0.0, 0.0]),
        "rotation": [0.0, 0.0, 0.0],
        "scale": [1.0, 1.0, 1.0],
        "kind": "object",
        "smooth_shading": default_smooth_shading(shape),
        "cast_shadow": True,
        "receive_shadow": True,
        "material": default_material(material),
    }
    return obj


def new_emitter(name=None, position=None, params=None):
    """An emitter object (T16): kind "emitter" with the full parameter
    set. The shape is a small 10 cm box — the emitter's marker in the
    viewport until T17 draws the particles themselves. The emission
    shape (point/box/sphere/cone) is a parameter, not the object
    shape."""
    obj = new_object("box", name=name or "Emitter", position=position,
                     params={"size": [10.0, 10.0, 10.0]})
    obj["kind"] = "emitter"
    obj["emitter"] = default_emitter_params(params)
    return obj


# Lights (C3). A real light is a scene OBJECT: kind "light", shape
# "light", params {}, the normal id / name / position / rotation /
# scale / visible fields, and a "light" dict (default_light_params).
# It is never geometry: no mesh, no emitter dict, no triangles, and
# the exporters skip it with a warning naming it. Direction is the
# object's rotated local -Z (light_direction), so rotation
# [0, 0, 0] shines straight down in this z-up world; a sun uses
# only that direction, a spot aims its cone along it, and a point
# light ignores it. C6 area-lite lights are a one-sided disc
# (rotation aims its face) or a sphere (every way); both use the
# stored radius as their real size and never cast shadows.
# Ambient is not an object — it stays the sole
# legacy scene["lights"] entry, because it has no place in the
# scene to select or move.
LIGHT_TYPES = ("sun", "point", "spot", "disc", "sphere")
AREA_LIGHT_TYPES = ("disc", "sphere")
_LIGHT_NAMES = {"sun": "Sun", "point": "Point", "spot": "Spot",
                "disc": "Area disc", "sphere": "Area sphere"}
# Per-type starting values for a NEW light. Intensity is a plain
# multiplier on the color (the same numbers the old key/fill/rim
# slots carried, so 0.9 still means what it meant); point and spot
# start brighter than a sun because their falloff eats most of it
# at scene distances. A sun has no distance, so its falloff is 0.
_LIGHT_TYPE_DEFAULTS = {
    "sun": {"intensity": 1.0, "falloff": 0.0},
    "point": {"intensity": 2.0, "falloff": 2.0},
    "spot": {"intensity": 3.0, "falloff": 2.0},
    # An area light with no size would just be a point, so a new
    # disc or sphere starts 50 cm in radius. That is a starting
    # value only: Radius itself is 0 and up with no ceiling.
    "disc": {"intensity": 3.0, "falloff": 2.0, "radius": 50.0},
    "sphere": {"intensity": 3.0, "falloff": 2.0, "radius": 50.0},
}
# The old fixed slots, in the order the viewport shaded them. The
# migration appends in THIS order whatever order an old file stored
# them in, so the shading order of an old scene never changes.
_LEGACY_LIGHT_SLOTS = ("key", "fill", "rim")


def _finite_number(value, default, low=None, high=None):
    """One tolerant light number: an int, a float, or a numeric
    string (the old viewport read intensities through float(), so a
    hand-edited "0.9" worked and still does), clamped to the given
    range. A bool, NaN, an infinity, or anything unparsable keeps
    the default — a bad number in a file never reaches a shader."""
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(number):
        return default
    if low is not None:
        number = max(low, number)
    if high is not None:
        number = min(high, number)
    return number


def _vector3(value, default):
    """A tolerant [x, y, z] of finite numbers, or a copy of the
    default when the value is not exactly three of them."""
    if isinstance(value, (list, tuple)) and len(value) == 3:
        vals = [_finite_number(v, None) for v in value]
        if all(v is not None for v in vals):
            return vals
    return list(default)


def _light_color(value, default="#ffffff"):
    """A valid '#rrggbb' exactly as stored (a migrated light keeps
    its old color string untouched), else the default."""
    text = str(value or "").strip()
    if len(text) == 7 and text.startswith("#"):
        try:
            int(text[1:], 16)
            return text
        except ValueError:
            pass
    return default


def default_light_params(raw=None, light_type="point"):
    """The full "light" dict for one light object (C3), normalized
    from `raw` with defaults, so a missing or partial dict still
    loads whole and loading never fails on a bad one.

      type        "sun" | "point" | "spot" | "disc" | "sphere"
                  — a valid stored type
                  wins, then `light_type`, then "point"
      color       "#rrggbb"
      intensity   multiplier on the color, 0 and up, no ceiling
      falloff     distance falloff exponent, 0 and up, no ceiling;
                  0 means NO falloff (what the old key/fill/rim
                  slots did — distance never dimmed them), 2 is
                  the physical inverse square
      radius      light size in cm, 0 and up (0 = a hard point;
                  a new disc or sphere starts at 50)
      spot_angle  the spot cone's FULL angle in degrees, 0..180
                  (the half-angle a shader wants is half of this)
      spot_blend  0..1, how much of the cone edge fades instead of
                  cutting (0 = a hard edge)
      shadow      bool; whether a sun, point, or spot may make
                  shadows when designated (C5). Kept on an area
                  light for a type switch back, but C6 area
                  lights are always unshadowed
      shadow_bias multiplier on SH3's slope-scaled and normal-
                  offset receiver bias, 0 and up; 1 is SH3 exactly

    Every field is always present, whatever the type, so switching
    a light's type in the inspector loses nothing. The only clamps
    are the mathematical ones above: how bright a light may be is
    the user's call, not a cap here."""
    if not isinstance(raw, dict):
        raw = {}
    resolved = raw.get("type")
    if resolved not in LIGHT_TYPES:
        resolved = light_type if light_type in LIGHT_TYPES else "point"
    starting = _LIGHT_TYPE_DEFAULTS[resolved]
    return {
        "type": resolved,
        "color": _light_color(raw.get("color")),
        "intensity": _finite_number(raw.get("intensity"),
                                    starting["intensity"], 0.0),
        "falloff": _finite_number(raw.get("falloff"),
                                  starting["falloff"], 0.0),
        "radius": _finite_number(raw.get("radius"),
                                 starting.get("radius", 0.0), 0.0),
        "spot_angle": _finite_number(raw.get("spot_angle"), 45.0,
                                     0.0, 180.0),
        "spot_blend": _finite_number(raw.get("spot_blend"), 0.25,
                                     0.0, 1.0),
        "shadow": raw["shadow"] if isinstance(raw.get("shadow"), bool)
        else True,
        "shadow_bias": _finite_number(raw.get("shadow_bias"), 1.0, 0.0),
    }


def new_light(light_type="point", name=None, position=None,
              rotation=None, params=None):
    """A light object (C3): kind "light", shape "light", params {},
    the normal object fields, and the full "light" dict. An unknown
    type means "point"; the requested type wins over a type inside
    `params` (the caller named what it is making), while the rest
    of `params` overrides the type's starting values. Rotation
    [0, 0, 0] shines straight down (light_direction). A light
    casts and receives no shadow itself — it has no surface — so
    both flags are False, and it carries a plain default material
    only so object-shaped code never trips over a missing key."""
    resolved = light_type if light_type in LIGHT_TYPES else "point"
    overrides = dict(params) if isinstance(params, dict) else {}
    overrides["type"] = resolved
    return {
        "id": uuid.uuid4().hex[:12],
        "name": name if isinstance(name, str) and name
        else _LIGHT_NAMES[resolved],
        "shape": "light",
        "params": {},
        "position": _vector3(position, [0.0, 0.0, 0.0]),
        "rotation": _vector3(rotation, [0.0, 0.0, 0.0]),
        "scale": [1.0, 1.0, 1.0],
        "kind": "light",
        "light": default_light_params(overrides, resolved),
        "visible": True,
        "smooth_shading": False,
        "cast_shadow": False,
        "receive_shadow": False,
        "material": default_material(),
    }


def _is_light(obj):
    """True for a light object. Shape counts as well as kind, so a
    hand-edited file that lost one of the two still never has its
    light tessellated, exported, or collided with."""
    return isinstance(obj, dict) and (obj.get("kind") == "light"
                                      or obj.get("shape") == "light")


def light_objects(scene):
    """Every light object in the scene, in scene order — the order
    they shade in. Hidden lights are included; visibility is the
    caller's call (shadow_light skips them, a list shows them)."""
    return [obj for obj in (scene or {}).get("objects", [])
            if _is_light(obj)]


def geometry_objects(scene):
    """Every geometry object in the scene, in scene order: kind
    "object" (or no kind, the v1 default) and not a light. Emitters
    are not geometry either, the same rule the exporters use."""
    return [obj for obj in (scene or {}).get("objects", [])
            if isinstance(obj, dict) and not _is_light(obj)
            and obj.get("kind", "object") == "object"]


def _stored_light_type(obj):
    light = obj.get("light") if isinstance(obj, dict) else None
    kind = light.get("type") if isinstance(light, dict) else None
    return kind if kind in LIGHT_TYPES else "point"


def is_area_light(obj):
    """True for a C6 disc or sphere area-lite light."""
    return _is_light(obj) and _stored_light_type(obj) in AREA_LIGHT_TYPES


def _legacy_shadow_light(scene):
    """C3/SH4's choice, kept for migration and hand-built scenes
    with no usable picker value: first visible shadow-capable
    light with shadow on, else first visible shadow-capable
    light, else None. C6 area lights are never chosen."""
    visible = [obj for obj in light_objects(scene)
               if obj.get("visible", True) is not False
               and not is_area_light(obj)]
    for obj in visible:
        light = obj.get("light")
        if isinstance(light, dict) and light.get("shadow") is True:
            return obj
    return visible[0] if visible else None


def designated_shadow_light(scene):
    """The light named by scene["shadow_light_id"], whether or not
    it can cast right now. None means the picker explicitly chose
    no light, or there is no usable designation. A missing key or
    stale id resolves through the old C3 choice so a hand-built or
    older scene keeps its look; normalize_scene writes the result
    back as a real id."""
    if not isinstance(scene, dict):
        return None
    if "shadow_light_id" not in scene:
        return _legacy_shadow_light(scene)
    wanted = scene.get("shadow_light_id")
    if wanted is None:
        return None
    for obj in light_objects(scene):
        if obj.get("id") == wanted:
            return obj
    return _legacy_shadow_light(scene)


def shadow_light(scene):
    """The one light eligible to render the shadow map (C5): the
    designated light only, and only while visible with Cast shadow
    on. Hiding or unchecking it therefore makes no map and never
    lets another light silently take over; showing or rechecking
    it restores the same designation. Scenes with no usable picker
    value keep the old first-designated/first-visible fallback."""
    obj = designated_shadow_light(scene)
    if obj is None or obj.get("visible", True) is False \
            or is_area_light(obj):
        # An explicitly designated area light stays designated
        # in the data and picker, but makes no map and lets no
        # other light silently take over.
        return None
    # The legacy fallback could be a light whose old flag was off;
    # it really did cast before C5, so an absent/stale picker keeps
    # that look. An explicit matching designation must be checked.
    wanted = (scene or {}).get("shadow_light_id")
    if wanted != obj.get("id"):
        return obj
    light = obj.get("light")
    return obj if isinstance(light, dict) \
        and light.get("shadow") is True else None


def _normalize_shadow_picker(scene, raw):
    """Write one whole C5 picker value. An explicit None or a real
    light id survives even when hidden or unchecked. Missing,
    malformed, or stale values take the light SH4 would have used;
    if every light is hidden, the first checked (else first) light
    is designated so unhiding it has a picker waiting. A fallback
    light is checked, because it was casting before the checkbox
    existed and migration must not change an old scene's look."""
    lights = light_objects(scene)
    if isinstance(raw, dict) and "shadow_light_id" in raw:
        wanted = raw.get("shadow_light_id")
        if wanted is None or any(o.get("id") == wanted for o in lights):
            scene["shadow_light_id"] = wanted
            return
    chosen = _legacy_shadow_light(scene)
    capable = [o for o in lights if not is_area_light(o)]
    if chosen is None and capable:
        chosen = next((o for o in capable
                       if isinstance(o.get("light"), dict)
                       and o["light"].get("shadow") is True), capable[0])
    if chosen is not None:
        chosen["light"] = default_light_params(chosen.get("light"))
        chosen["light"]["shadow"] = True
    scene["shadow_light_id"] = chosen.get("id") if chosen else None


def light_direction(obj_or_rotation):
    """The unit direction a light shines: its rotated local -Z, as
    a tuple. Takes a light object (its "rotation" is read) or a
    rotation [rx, ry, rz] in degrees directly. Pure: the rotation
    goes through geometry.compose_matrix / apply_matrix, the same
    Rz * Ry * Rx convention every object transform uses, with no
    position or scale — a scaled light still aims where it is
    rotated. Rotation [0, 0, 0] is (0, 0, -1), straight down; a
    missing or malformed rotation means that same straight down."""
    if isinstance(obj_or_rotation, dict):
        rotation = obj_or_rotation.get("rotation")
    else:
        rotation = obj_or_rotation
    matrix = compose_matrix([0.0, 0.0, 0.0],
                            _vector3(rotation, [0.0, 0.0, 0.0]),
                            [1.0, 1.0, 1.0])
    x, y, z = apply_matrix(matrix, (0.0, 0.0, -1.0))
    length = math.sqrt(x * x + y * y + z * z)
    if length < 1e-12:
        return (0.0, 0.0, -1.0)
    return (x / length, y / length, z / length)


def default_lights():
    """The legacy four entries a fresh scene starts from: key, fill,
    and rim (which new_scene migrates into light objects) plus the
    ambient entry (which stays in scene["lights"]). Kept in the old
    shape so the starting values have one source and the migration
    is the same code path an old file takes."""
    return [
        {"name": "Key", "kind": "key", "position": [-300.0, -300.0, 400.0],
         "color": "#ffffff", "intensity": 0.9},
        {"name": "Fill", "kind": "fill", "position": [300.0, -200.0, 150.0],
         "color": "#cfe0ff", "intensity": 0.45},
        {"name": "Rim", "kind": "rim", "position": [0.0, 400.0, 250.0],
         "color": "#ffe8c8", "intensity": 0.5},
        {"name": "Ambient", "kind": "ambient", "position": [0.0, 0.0, 0.0],
         "color": "#ffffff", "intensity": 0.35},
    ]


def _normalize_ambient(raw):
    """The sole scene["lights"] entry, normalized field by field: a
    stored name / position / color / intensity survives exactly, a
    missing or malformed one takes the value the old viewport
    shaded with anyway (white at 0.35), so no scene changes look
    by being normalized."""
    if not isinstance(raw, dict):
        raw = {}
    name = raw.get("name")
    return {
        "name": name if isinstance(name, str) and name else "Ambient",
        "kind": "ambient",
        "position": _vector3(raw.get("position"), [0.0, 0.0, 0.0]),
        "color": _light_color(raw.get("color")),
        "intensity": _finite_number(raw.get("intensity"), 0.35, 0.0),
    }


def _migrated_light(slot, entry, used_ids):
    """One old key/fill/rim entry as a point light object: the exact
    stored name, position, color, and intensity, falloff 0 and
    radius 0 (distance never dimmed the old slots, so falloff 0 is
    what keeps an old scene shading exactly as before), and shadow
    on for the key only (the old shadow map followed the key).
    Missing fields take the old viewport's own fallbacks (white,
    0.8, the origin), never the slot's fresh-scene values — a file
    that omitted a position shaded from the origin. The id is the
    stable readable "light-key" / "light-fill" / "light-rim", with
    a -2, -3, ... suffix only when an object already owns it, so
    loading the same file twice gives the same ids."""
    obj = new_light("point", name=entry.get("name")
                    if isinstance(entry.get("name"), str)
                    and entry.get("name") else slot.capitalize(),
                    position=_vector3(entry.get("position"),
                                      [0.0, 0.0, 0.0]),
                    params={
                        "color": _light_color(entry.get("color")),
                        "intensity": _finite_number(
                            entry.get("intensity"), 0.8, 0.0),
                        "falloff": 0.0,
                        "radius": 0.0,
                        "shadow": slot == "key",
                    })
    candidate = f"light-{slot}"
    n = 2
    while candidate in used_ids:
        candidate = f"light-{slot}-{n}"
        n += 1
    obj["id"] = candidate
    used_ids.add(candidate)
    return obj


def _migrate_legacy_lights(entries, objects):
    """Append one point light object per old slot present in
    `entries`, in key/fill/rim shading order whatever order the
    file stored them in, and return the normalized ambient entry.
    A slot the file does not carry stays missing — an old scene lit
    by a key alone stays lit by a key alone. A slot stored twice
    keeps the LAST entry, the one the old viewport shaded with (its
    slot dict was overwritten in list order), so a duplicate never
    doubles the light. Entries of any other kind are dropped: the
    old viewport ignored them too."""
    slots = {}
    ambient = None
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if entry.get("kind") in _LEGACY_LIGHT_SLOTS:
            slots[entry["kind"]] = entry
        elif entry.get("kind") == "ambient":
            ambient = entry
    used_ids = {obj.get("id") for obj in objects
                if isinstance(obj, dict)}
    for slot in _LEGACY_LIGHT_SLOTS:
        if slot in slots:
            objects.append(_migrated_light(slot, slots[slot], used_ids))
    return _normalize_ambient(ambient)


def new_scene(name="Untitled"):
    # A fresh scene starts with the same three lights it always had,
    # as light objects (C3) through the same migration an old file
    # takes, plus the ambient entry in scene["lights"].
    objects = []
    ambient = _migrate_legacy_lights(default_lights(), objects)
    return {
        "name": name,
        "version": 2,
        "objects": objects,
        "cameras": [],
        "lights": [ambient],
        "shadow_light_id": objects[0]["id"] if objects else None,
        "film": default_film(),
        "world": default_world(),
        "animation": {"fps": 24, "end_frame": 48, "keys": {}},
    }


def _normalize_light_object(raw):
    """One stored light object, whole (C3): kind and shape forced to
    "light", params {}, the "light" dict normalized with defaults,
    and no mesh or emitter keys whatever the file carried — a light
    is never geometry, so nothing geometry-shaped may ride along
    and get tessellated, exported, or collided with later. The
    normal object fields survive: id, name, position, rotation,
    scale, visible (a missing key means visible), and a material
    (kept only so object-shaped code never trips). Cast/receive
    shadow stay False: a light has no surface."""
    params = default_light_params(raw.get("light"))
    obj = new_light(params["type"], name=raw.get("name"),
                    position=raw.get("position"),
                    rotation=raw.get("rotation"), params=params)
    obj["id"] = str(raw.get("id") or obj["id"])
    obj["scale"] = _vector3(raw.get("scale"), [1.0, 1.0, 1.0])
    if isinstance(raw.get("visible"), bool):
        obj["visible"] = raw["visible"]
    if isinstance(raw.get("material"), dict):
        try:
            obj["material"] = default_material(raw["material"])
        except (TypeError, ValueError, OverflowError):
            pass  # a light needs no material; keep the plain default
    return obj


def normalize_object(raw):
    """Fill defaults for one object dict loaded from disk."""
    if _is_light(raw):
        return _normalize_light_object(raw)
    shape = raw.get("shape", "box")
    obj = new_object(shape, name=raw.get("name"),
                     position=raw.get("position"),
                     params=raw.get("params"),
                     material=raw.get("material"))
    obj["id"] = str(raw.get("id") or obj["id"])
    # kind is a v2 field (T6): "object" or "emitter". Anything else
    # — including a v1 file with no kind at all — means "object".
    if raw.get("kind") in ("object", "emitter"):
        obj["kind"] = raw["kind"]
    # The emitter parameter set (T16): normalized with defaults, so
    # an emitter with a missing or partial "emitter" dict still loads
    # whole. Non-emitters never carry the dict.
    if obj["kind"] == "emitter":
        obj["emitter"] = default_emitter_params(raw.get("emitter"))
    # mesh_file is a v2 field (T7): preserved if it is a string, so a
    # scene round-trips intact. The viewport resolves it against the
    # scene's folder and renders the asset; the window drops a mesh
    # object whose file is missing (warns, never fakes).
    if isinstance(raw.get("mesh_file"), str) and raw["mesh_file"]:
        obj["mesh_file"] = raw["mesh_file"]
    # M1: edited geometry is scene data, not a rewritten import
    # asset. Keeping it here is what makes whole-scene undo/redo,
    # save/reload, and export agree. Preserve a dict as stored;
    # the window validates it through meshfile.validate_mesh and
    # reports corrupt data in plain words instead of crashing.
    if isinstance(raw.get("mesh_data"), dict):
        obj["mesh_data"] = copy.deepcopy(raw["mesh_data"])
    if isinstance(raw.get("mesh_revision"), int) \
            and not isinstance(raw.get("mesh_revision"), bool):
        obj["mesh_revision"] = raw["mesh_revision"]
    if isinstance(raw.get("mesh_source_shape"), str):
        obj["mesh_source_shape"] = raw["mesh_source_shape"]
    # smooth_shading is additive (T3): a real bool in the file wins,
    # a missing or mistyped value keeps the shape default from
    # new_object.
    if isinstance(raw.get("smooth_shading"), bool):
        obj["smooth_shading"] = raw["smooth_shading"]
    # cast_shadow / receive_shadow are additive the same way (T5):
    # a real bool wins, anything else keeps the True default.
    for flag in ("cast_shadow", "receive_shadow"):
        if isinstance(raw.get(flag), bool):
            obj[flag] = raw[flag]
    # visible is additive the same way (PKL): the pack API can
    # hide an object; a missing key means visible, as before.
    if isinstance(raw.get("visible"), bool):
        obj["visible"] = raw["visible"]
    for key in ("rotation", "scale"):
        try:
            vals = [float(v) for v in raw.get(key, obj[key])]
            if len(vals) == 3:
                obj[key] = vals
        except (TypeError, ValueError):
            pass
    try:
        vals = [float(v) for v in raw.get("position", obj["position"])]
        if len(vals) == 3:
            obj["position"] = vals
    except (TypeError, ValueError):
        pass
    return obj


def normalize_scene(raw):
    scene = new_scene(raw.get("name", "Untitled"))
    # Format v2 (T6): every scene loads as v2, including v1 files —
    # the new fields get their defaults in normalize_object.
    scene["version"] = 2
    scene["objects"] = [normalize_object(o) for o in raw.get("objects", [])
                        if isinstance(o, dict)]
    # film is additive (C4): old scenes take ACES at 0 stops,
    # opaque, which is the picture they always rendered.
    scene["film"] = default_film(raw.get("film"))
    # world is a v2 section (T16): scene gravity + wind. Old scenes
    # without it load with the defaults.
    scene["world"] = default_world(raw.get("world"))
    # physics is a v2 section (T18): preserved as-is so a scene
    # round-trips intact; nothing reads it yet.
    if isinstance(raw.get("physics"), dict):
        scene["physics"] = copy.deepcopy(raw["physics"])
    cams = []
    for cam in raw.get("cameras", []) or []:
        if not isinstance(cam, dict) or not cam.get("name"):
            continue
        try:
            pos = [float(v) for v in cam.get("position", [0, 0, 0])]
            look = [float(v) for v in cam.get("look_at", [0, 0, 0])]
        except (TypeError, ValueError):
            continue
        if len(pos) == 3 and len(look) == 3:
            cams.append({"name": str(cam["name"]),
                         "position": pos, "look_at": look})
    scene["cameras"] = cams
    # Lights (C3): real lights are objects; scene["lights"] keeps
    # the ambient entry alone. Three file shapes land here:
    #   * light objects already present — they are the lights, so
    #     any legacy key/fill/rim entries still in the file are NOT
    #     migrated again (that would duplicate every light on each
    #     save/load round-trip); only the ambient entry is read,
    #     normalized, and a missing one takes the default ambient.
    #   * no light objects, a non-empty legacy list — the slots the
    #     file carries migrate into point light objects in
    #     key/fill/rim order, a missing slot stays missing, and the
    #     ambient entry (or its default) is what remains. This is
    #     also what makes deleting every light stick: the saved
    #     file carries the ambient entry alone, so nothing
    #     migrates back.
    #   * no light objects, lights missing / empty / not a list —
    #     the defaults, exactly as before C3, migrated the same way.
    lights = raw.get("lights")
    if any(_is_light(obj) for obj in scene["objects"]):
        entries = lights if isinstance(lights, list) else []
        ambient = None
        for entry in entries:
            if isinstance(entry, dict) \
                    and entry.get("kind") == "ambient":
                ambient = entry
        scene["lights"] = [_normalize_ambient(ambient)]
    elif isinstance(lights, list) and lights:
        scene["lights"] = [_migrate_legacy_lights(lights,
                                                  scene["objects"])]
    else:
        scene["lights"] = [_migrate_legacy_lights(default_lights(),
                                                  scene["objects"])]
    _normalize_shadow_picker(scene, raw)
    anim = raw.get("animation")
    if isinstance(anim, dict):
        try:
            scene["animation"]["fps"] = max(1, int(anim.get("fps", 24)))
            scene["animation"]["end_frame"] = max(
                1, int(anim.get("end_frame", 48)))
        except (TypeError, ValueError):
            pass
        if isinstance(anim.get("keys"), dict):
            scene["animation"]["keys"] = anim["keys"]
    return scene


def load_scene(path):
    with open(path, "r", encoding="utf-8") as fh:
        return normalize_scene(json.load(fh))


def save_scene(scene, path):
    # Save always writes v2 (T6); no v1 writer is kept. The version is
    # forced on a shallow copy so a hand-built scene dict can never
    # write a v1 file, and the caller's dict is not mutated.
    data = dict(scene)
    data["version"] = 2
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


def scene_copy(scene):
    return copy.deepcopy(scene)


def find_object(scene, object_id):
    for obj in scene["objects"]:
        if obj["id"] == object_id:
            return obj
    return None


def hex_to_rgb(value):
    value = str(value).lstrip("#")
    try:
        return tuple(int(value[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    except ValueError:
        return (0.7, 0.7, 0.7)


def total_triangles(scene, base_path=None, mesh_counts=None):
    """Triangle count for the whole scene (primitives tessellate in
    memory, cheap at these sizes; the viewport caches the result in
    GPU buffers). Mesh objects count from the asset's RECORDED
    triangle_count, without building any vertex data (v2 spec):
    mesh_counts maps object id -> count when the caller already has
    the assets loaded (the viewport cache); otherwise, with
    base_path, the count is read from the asset file. Without either
    source a mesh counts 0 — never a tessellated guess. Light
    objects (C3) count nothing: they have no geometry, and their
    shape must never reach the tessellator (an unknown shape there
    is a box)."""
    from .geometry import tessellate
    from .meshfile import read_counts
    total = 0
    for obj in scene["objects"]:
        if _is_light(obj):
            continue
        if obj.get("shape") == "mesh":
            if isinstance(obj.get("mesh_data"), dict):
                indices = obj["mesh_data"].get("indices")
                if isinstance(indices, list):
                    total += len(indices) // 3
            elif mesh_counts is not None and obj["id"] in mesh_counts:
                total += mesh_counts[obj["id"]]
            elif base_path and obj.get("mesh_file"):
                path = obj["mesh_file"]
                if not os.path.isabs(path):
                    path = os.path.join(base_path, path)
                try:
                    _verts, tris = read_counts(path)
                    total += tris
                except (OSError, ValueError):
                    pass
            continue
        total += tessellate(obj["shape"], obj.get("params", {})).get(
            "tri_count", 0)
    return total
