"""The live 3D viewport: a real OpenGL view in a Qt window. No web tech.

OpenGL 3.3 Core profile, shader-based rendering (T1). The orbit camera
(drag orbit, right-drag pan, scroll zoom) and the grid + axes follow the
pattern in the Design Shell v1.0 Bench viewport (design-shell/
designshell/qtbench.py). This is new code written for this engine;
nothing is imported from Design Shell. What differs here: geometry lives
in GPU vertex buffers (VBOs) with one VAO each, rebuilt only when an
object changes, so paintGL never re-tessellates the scene. Objects
routed through the indexed path — smooth-shaded objects (T3) and
anything forced via set_indexed — also get an index buffer (IBO) and
draw with glDrawElements; everything else draws with glDrawArrays
from the triangle soup. Mesh objects (T7) always draw indexed, from
the .mesh.json asset file (see meshfile.py), cached once per scene
by resolved path; they cast and receive shadows through the same
VAOs as primitives. One shadow map (T5): the designated shadow light only, a
2048x2048 depth map rendered each paint from the light's viewpoint,
sampled in the main pass with a 3x3 PCF. Per-object cast/receive
flags decide who casts and who receives. Gizmo (T12): a Move/Rotate/
Scale gizmo on the selected object, drawn with the lines program only
(cones and cubes are wireframe outlines), constant screen size from
the camera distance, depth test off so it is never hidden inside the
object. Renders (render_frame_to) suppress it — it is
interactive-viewport only. Gizmo dragging (T13): the handles are
pickable (ray vs cylinder / ring / AABB, from the same constants
the draw uses), a press on a handle drags that axis — Move on a
camera-perpendicular plane, Rotate on the ring plane, Scale by
distance from the centre — Shift snaps (10 cm / 15 deg / 0.1), the
hovered handle brightens, and the inspector follows live. Drags
write the transform directly; one undo step per drag (T14), armed
on press and committed on release through the window's live-edit
snapshot. Particles (T17): every live particle of every emitter is
merged into one interleaved VBO per frame (position + color + size +
alpha) and drawn with the points program in two calls by blend mode
(alpha for smoke/dust/snow/rain/water, additive for fire/sparks),
depth test on, depth write off. A scene with no live particles skips
the draw entirely, so the tavern renders exactly as before.

Frame stats (UI10): every paint is timed (one perf_counter pair per
paint — nothing measurable) and the last 30 costs feed a rolling
average, shared through frame_stats() for the window's FPS readout
and the tuner below. Self-tuning quality (UI11): when paints arrive
steadily and the rolling average stays over the 24 fps budget, the
viewport steps down a quality ladder (smaller shadow map, shadows
off, lower render scale) and steps back up when frames are fast
again — hysteresis-guarded. SH5 shows the current rung in plain
words in the window's info row (QUALITY_LEVEL_LABELS), display
only: the label follows the viewport's own level the moment it
changes, and an export override never moves it, so a render
causes no flicker and leaves no stale label behind. Exports
always render at full quality (full_quality), whatever level the
tuner sits at.

Viewport shading modes (SHD): Shaded is the render above and the
launch default, so an existing scene opens looking exactly as it
did. Wireframe draws each mesh's real unique edges (the editable
topology's derivation, cached per object by the same key its VBO
uses, so a dense mesh is walked once per geometry change, never per
paint) through the lines program, depth test on — with no faces
written, the far side's edges show through, which is what modelling
wants. Solid and Matcap share one cheap shader over the same object
VAOs: Solid flat-lights the real triangles in the base colour with
no texture, scene light, or shadow read; Matcap maps the view-space
normal into a procedural studio computed in the shader. The shadow
pass runs for Shaded only. The grid, selection box, M1 edit overlay,
gizmo, particles, and pack overlays draw the same in every mode —
particles are points, not mesh, so hiding them in a modelling mode
would only hide the user's work, and an emitter's small marker box
is a mesh like any other. The mode is session view state, never
scene data, and full_quality() forces Shaded as well as level 0, so
every render and export is full Shaded quality whatever the
viewport is showing.

Image PBR maps (TX): the shaded pass also binds a material's seven
image maps (image_maps.py) on texture units 2-8, loaded with QImage.
Level 0 and every export upload the original pixels; lower quality
rungs upload a downscaled copy and the file on disk is never touched.
A missing or unreadable image draws a magenta/black checker in that
role and lands in map_warnings() in plain words — visible, named,
never a crash and never a silent grey. Solid, Matcap, and Wireframe
read no maps at all.

Textures whole (TX2, texture_cache.py): every real texture — image
map and procedural style alike — uploads with its full mipmap chain
and the anisotropic filtering the card really offers (its measured
maximum at full quality, less down the ladder, none where the
extension is absent), so a floor at an angle stays readable instead
of shimmering. Uploads cache on the card by content — one picture
serving two roles or sitting in two folders is one texture, because
the shader, not the upload, decides colour against data — and
upload-ready copies cache on disk under the user's cache folder, so
a big map is decoded and a style is baked once, not once a launch.
A paint checks one file stamp a map and hashes only what changed.
Procedural styles bake at the quality ladder's size (256 at full)
with generated normal and roughness detail on units 9-10, overridden
role by role by the user's own maps. texture_cache_stats() is the
measured cost, mipmaps included, the Image maps dialog shows.

Light objects (C3/C6): sun, point, spot, disc, and sphere lights
are scene objects,
but never geometry. They stay out of every mesh draw, buffer, bound,
shadow-caster list, mesh count, edit session, and geometry pick.
The shaded program is compiled and cached for the exact visible
light count -- no Reblend cap and no silently dropped light; a card
that cannot link the uniforms lands in the plain shader-error state.
One designated light owns the existing single shadow map. In the
interactive viewport each visible light draws a screen-size icon
(point rays, sun arrow, spot cone, oriented disc, or sphere rings),
the
icon picks by pixel distance, and the ordinary transform gizmo then
moves and rotates it. Icons never draw while the gizmo is suppressed
or full_quality() is making a clean render. light_cost_info() gives
the window the visible count, the last measured shaded frame, and a
warning only when that measured frame was actually heavy.

Film (C4): the scene's look and exposure stops feed two uniforms
in the shaded material shader, so the viewport, stills, frame PNGs,
and video all take the same analytic operator with no recompile.
Particles keep their authored display colours: there is no HDR
framebuffer or post pass to grade a finished composite honestly,
and grading each sprite would change every old particle scene.
A transparent PNG is different work, not a clear-colour trick on
the widget: grab_transparent_framebuffer() paints the shaded scene
alone into its own RGBA framebuffer, with no grid or editor overlay,
then returns straight alpha. The interactive viewport and opaque
exports keep the widget framebuffer they always had.

Units are cm, z-up.
"""
from __future__ import annotations

import contextlib
import copy
import math
import os
import time
from array import array
from collections import deque

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtOpenGL import (QOpenGLBuffer, QOpenGLFramebufferObject,
                              QOpenGLFramebufferObjectFormat,
                              QOpenGLFunctions_3_3_Core, QOpenGLShader,
                              QOpenGLShaderProgram, QOpenGLTexture,
                              QOpenGLVertexArrayObject)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
import shiboken6

from . import animation as anim_mod
from . import image_maps as image_maps_mod
from . import meshfile as meshfile_mod
from . import meshedit as meshedit_mod
from . import particles as particles_mod
from . import scene as scene_mod
from . import shaders as shader_mod
from . import style as style_mod
from . import texture_cache as texture_cache_mod
from .geometry import (GIZMO_MIN_SCALE, GIZMO_MODES, GIZMO_MOVE_TIP,
                       GIZMO_PICK_TOLERANCE, GIZMO_RING_RADIUS,
                       GIZMO_SCALE_CUBE_CENTER, GIZMO_SCALE_CUBE_HALF,
                       GIZMO_SNAP_MOVE, GIZMO_SNAP_ROTATE, GIZMO_SNAP_SCALE,
                       _gizmo_axis_frame, apply_matrix, compose_matrix,
                       gizmo_lines, gizmo_size, local_bounds, mat_inverse,
                       ray_hits_aabb, ray_vs_cylinder_segment,
                       ray_vs_plane, ray_vs_ring, tessellate,
                       tessellate_indexed)
from .scene import default_smooth_shading, hex_to_rgb
from .textures import (build_procedural_qimages,
                       detail_profile, layout_affects_bake,
                       layout_shader_mode,
                       merged_layout_size, merged_params,
                       pattern_grid, procedural_size_for_quality,
                       resolve_layout,
                       resolve_style, wear_uniforms)

# GL enum values (kept numeric, as in the Bench pattern, so the calls read
# the same as the OpenGL docs). Core profile only — no fixed-function
# lighting or material enums exist here by design.
GL_DEPTH_TEST = 0x0B71
GL_PROGRAM_POINT_SIZE = 0x8642
GL_COLOR_BUFFER_BIT = 0x00004000
GL_DEPTH_BUFFER_BIT = 0x00000100
GL_TRIANGLES = 0x0004
GL_LINES = 0x0001
GL_FLOAT = 0x1406
GL_UNSIGNED_INT = 0x1405
# Particle rendering (T17) enums: points + blending.
GL_POINTS = 0x0000
GL_BLEND = 0x0BE2
GL_SRC_ALPHA = 0x0302
GL_ONE_MINUS_SRC_ALPHA = 0x0303
GL_ONE = 0x0001
# Contact shadows (AO): multiply blending — the drawn factor
# replaces the blend source and the surface colour is the factor's
# input (blend func ZERO / SRC_COLOR).
GL_ZERO = 0x0000
GL_SRC_COLOR = 0x0300

# Interleaved particle VBO layout (T17): position (3) + color (3) +
# size (1) + alpha (1) = 8 floats, matching particles.PARTICLE_FLOATS
# and the points program's attribute locations 0-3.
PARTICLE_STRIDE = 32
# The points vertex shader attenuates size by distance with
# uPointScale = viewport_height / (2 * tan(fov / 2)); the viewport's
# field of view is 45 degrees (see _matrices).
POINTS_FOV_DEGREES = 45.0
# Shadow map (T5) enums.
GL_TEXTURE0 = 0x84C0
GL_TEXTURE1 = 0x84C1
GL_TEXTURE_2D = 0x0DE1
# Render-scale blit (UI11): linear filtering on the scaled FBO's
# texture, so the upscale is smooth, not blocky.
GL_TEXTURE_MIN_FILTER = 0x2801
GL_TEXTURE_MAG_FILTER = 0x2800
GL_LINEAR = 0x2601
GL_FRAMEBUFFER = 0x8D40
GL_DEPTH_ATTACHMENT = 0x8D00
GL_FRAMEBUFFER_COMPLETE = 0x8CD5
GL_NONE = 0x0
GL_POLYGON_OFFSET_FILL = 0x8037
GL_MAX_TEXTURE_SIZE = 0x0D33
GL_RGBA8 = 0x8058
# Anisotropic filtering (TX2): the extension's own ceiling query.
# Only asked when the context names the extension, so a card without
# it is never handed an enum it does not know.
GL_MAX_TEXTURE_MAX_ANISOTROPY = 0x84FF

# Image maps (TX): texture units 2-8, one per role in MAP_ROLES order
# — the procedural texture keeps unit 0 and the shadow map unit 1, so
# nothing that already worked moves. The sampler and flag uniform
# names the pbr_lite shader declares, keyed by the same roles.
MAP_TEXTURE_UNITS = {role: 2 + i
                     for i, role in enumerate(image_maps_mod.MAP_ROLES)}
MAP_SAMPLER_UNIFORMS = {
    "base_color": "uMapBaseColor", "normal": "uMapNormal",
    "roughness": "uMapRoughness", "metalness": "uMapMetalness",
    "ao": "uMapAO", "alpha": "uMapAlpha", "emissive": "uMapEmissive"}
MAP_FLAG_UNIFORMS = {
    "base_color": "uHasBaseColorMap", "normal": "uHasNormalMap",
    "roughness": "uHasRoughnessMap", "metalness": "uHasMetalnessMap",
    "ao": "uHasAOMap", "alpha": "uHasAlphaMap",
    "emissive": "uHasEmissiveMap"}
# Generated procedural detail (TX2): units 9 and 10, after the image
# maps, so nothing that already worked moves.
PROCEDURAL_NORMAL_UNIT = 9
PROCEDURAL_ROUGHNESS_UNIT = 10

# Interleaved object VBO layout: position (3) + normal (3) + uv (2).
VERTEX_STRIDE = 32

# One shadow map, designated light only, 2048x2048 (T5; SH1 raised it from
# 1024 — the 1024 map showed 4-8 px stair-steps on diagonal shadow
# edges in the close-up shot).
SHADOW_MAP_SIZE = 2048

# Contact shadows (AO): the cheap grounding fix from the plan —
# a soft dark patch on the surface each object rests on, computed
# fresh every paint from the objects' real world bounds, so it
# follows animation and edits and is never stored in the scene.
# The patch is an ellipse over the caster's footprint, widened a
# little past the footprint and further as the caster rises (a
# lifted object's grounding spreads and fades, like a real shadow
# losing its contact). Strength is the centre darkening fraction
# at rest; the fade range is the caster's own height (at least
# CONTACT_MIN_FADE_CM), past which there is no patch at all.
# Receivers are the flat-topped shapes — plane and box — plus
# mesh objects, whose receiving surface is taken as their
# bounds top: exact for a flat ground or tabletop mesh, an
# approximation for anything else. Curved primitive tops
# (sphere, cylinder, cone, torus) are not receivers: a patch
# floating at a curved top's bounds height would be a lie.
# A caster must have cast_shadow on and a receiver receive_shadow
# on, the same two flags the shadow map reads.
CONTACT_MAX_STRENGTH = 0.5
CONTACT_MIN_FADE_CM = 10.0
CONTACT_REST_TOLERANCE_CM = 0.5
CONTACT_SPREAD = 0.35
CONTACT_RISE_SPREAD = 0.4
CONTACT_Z_LIFT_CM = 0.2
CONTACT_RECEIVER_SHAPES = ("plane", "box", "mesh")


def contact_shadow_patches(bounds):
    """The contact patches for one frame, from world bounds.

    ``bounds`` is a list of (object_id, shape, cast_shadow,
    receive_shadow, mn, mx) with mn/mx world-space AABB corners.
    Returns a list of dicts — caster, receiver, centre (x, y),
    radii (x, y), z (the receiving surface height), strength
    (centre darkening fraction, 0..CONTACT_MAX_STRENGTH) — in
    caster order. Pure (no GL, no scene), so the suite can check
    the geometry without a context.

    A caster's surface is the highest eligible receiver top at
    or below its base (within the rest tolerance): the floor
    under a table's legs is not the table's surface, and the
    table top is the mug's. A caster intersecting a receiver
    (base below its top by more than the tolerance) gets no
    patch from it, and neither does a caster whose footprint
    misses the receiver entirely.
    """
    patches = []
    receivers = [b for b in bounds
                 if b[3] and b[1] in CONTACT_RECEIVER_SHAPES]
    for cid, shape, cast, _recv, cmn, cmx in bounds:
        if not cast:
            continue
        if shape == "sphere":
            # A sphere touches at a point, not across its whole
            # silhouette: its grounding patch is drawn from the
            # middle of the footprint, not the bounds' edge.
            cx = (cmn[0] + cmx[0]) / 2.0
            cy = (cmn[1] + cmx[1]) / 2.0
            hx = (cmx[0] - cmn[0]) / 2.0 * 0.6
            hy = (cmx[1] - cmn[1]) / 2.0 * 0.6
            cmn = (cx - hx, cy - hy, cmn[2])
            cmx = (cx + hx, cy + hy, cmx[2])
        height = cmx[2] - cmn[2]
        fade = max(height, CONTACT_MIN_FADE_CM)
        best = None
        for rid, _rshape, _rcast, _rrecv, rmn, rmx in receivers:
            if rid == cid:
                continue
            top = rmx[2]
            gap = cmn[2] - top
            if gap < -CONTACT_REST_TOLERANCE_CM or gap >= fade:
                continue
            # The footprint itself, clipped to the receiver: a
            # caster hanging off a table's edge grounds only the
            # part over the table.
            fx0 = max(cmn[0], rmn[0])
            fx1 = min(cmx[0], rmx[0])
            fy0 = max(cmn[1], rmn[1])
            fy1 = min(cmx[1], rmx[1])
            if fx1 <= fx0 or fy1 <= fy0:
                continue
            # The drawn quad is the footprint widened by the
            # spread this gap earns (the fade zone the shader
            # softens across), clipped to the receiver again so
            # no darkening ever lands past the surface's edge.
            spread_x = CONTACT_SPREAD * (fx1 - fx0) / 2.0 \
                + CONTACT_RISE_SPREAD * max(gap, 0.0)
            spread_y = CONTACT_SPREAD * (fy1 - fy0) / 2.0 \
                + CONTACT_RISE_SPREAD * max(gap, 0.0)
            x0 = max(fx0 - spread_x, rmn[0])
            x1 = min(fx1 + spread_x, rmx[0])
            y0 = max(fy0 - spread_y, rmn[1])
            y1 = min(fy1 + spread_y, rmx[1])
            if best is None or top > best[0]:
                best = (top, gap, x0, x1, y0, y1, rid,
                        fx0, fx1, fy0, fy1)
        if best is None:
            continue
        top, gap, x0, x1, y0, y1, rid, fx0, fx1, fy0, fy1 = best
        t = max(gap, 0.0) / fade
        strength = CONTACT_MAX_STRENGTH * (1.0 - t) ** 2
        if strength <= 0.0:
            continue
        patches.append({
            "caster": cid, "receiver": rid,
            "center": ((x0 + x1) / 2.0, (y0 + y1) / 2.0),
            "radii": ((x1 - x0) / 2.0, (y1 - y0) / 2.0),
            "footprint_center": ((fx0 + fx1) / 2.0,
                                 (fy0 + fy1) / 2.0),
            "footprint_radii": ((fx1 - fx0) / 2.0,
                                (fy1 - fy0) / 2.0),
            "z": top, "gap": max(gap, 0.0), "strength": strength,
        })
    return patches

# Frame stats (UI10) + self-tuning quality (UI11).
# The rolling average covers the last 30 paints; the readout appears
# once 10 paints are measured (a single-frame grab shows the
# placeholder, never a half-formed number).
FRAME_STATS_WINDOW = 30
FRAME_STATS_MIN_SAMPLES = 10
# The fps floor is 24 fps (T20's promise): a paint slower than this
# budget cannot hold it. The step-up threshold sits comfortably
# below the budget, so the tuner cannot flicker between levels.
FRAME_BUDGET_MS = 1000.0 / 24.0
FRAME_FAST_MS = 20.0
# Hysteresis: 30 consecutive slow samples to step down, 60
# consecutive fast samples to step back up (recovery is twice as
# slow as relief, so a scene hovering near the budget does not
# oscillate — and the dead band between the two thresholds does the
# rest). After a level change, 30 paints are ignored while the
# rolling window flushes the old level's costs.
TUNER_DOWN_FRAMES = 30
TUNER_UP_FRAMES = 60
TUNER_SETTLE_FRAMES = FRAME_STATS_WINDOW
# Only sustained painting counts toward the tuner: a paint is a
# load sample only when the app barely idled before it — the gap
# from the END of the previous paint to the START of this one
# must be under 500 ms. Playback at 24 fps idles ~0 ms between
# paints (the next frame is requested as soon as the last
# finishes); isolated demand paints — an orbit, a grab — idle
# for seconds and never engage the tuner. The gap is
# end-to-start, not start-to-start, so a slow paint does not
# count against itself: a heavy scene painting back-to-back at
# 150 ms a frame idles ~0 ms and is clearly sustained load,
# while a light scene painted once every 400 ms idles 400 ms
# and is not. (A start-to-start 200 ms window was tried first
# and failed on the real heavy scene: the drive loop idles
# ~195 ms mean / ~261 ms max between paints under sandbox
# load, so every paint read as isolated and the tuner never
# engaged. 500 ms has 2x margin over that max and is far below
# the seconds separating isolated paints.)
TUNER_CONTINUOUS_GAP_MS = 500.0
# Quality ladder (UI11; SH1 added the top rung): (shadow map size
# or None for off, render scale). Each level is strictly cheaper
# than the one before it: full quality (2048 map), the old full
# quality as fallback (1024 map), smaller shadow map (512),
# shadows off, then two steps of lower render scale.
QUALITY_LEVELS = ((2048, 1.0), (1024, 1.0), (512, 1.0),
                  (None, 1.0), (None, 0.75), (None, 0.5))
# SH5: one plain label per rung, in ladder order, for the info
# row under the viewport. Display only — no new setting, and
# the words are the plan's exact six.
QUALITY_LEVEL_LABELS = ("Shadows: Full", "Shadows: High",
                        "Shadows: Half", "Shadows: Off",
                        "Shadows: Off, smaller picture",
                        "Shadows: Off, half-size picture")

# Quality modes (R2's wheel Depth page and UI15's info-row
# buttons, the same one setting).
# "auto" is the tuner itself; the other three pin the ladder to a
# fixed level — Final is the top rung, Balanced the old full
# quality, Draft shadows off at three-quarter render scale.
QUALITY_MODES = ("auto", "final", "balanced", "draft")
QUALITY_MODE_LEVELS = {"final": 0, "balanced": 1, "draft": 4}

# Viewport shading modes (SHD), in the order the window's picker
# lists them and the Z shortcut steps through them. "shaded" is the
# full material render and the launch default; the other three are
# modelling views. Session view state only — never scene data, never
# remembered across launches, so a scene always opens Shaded.
SHADING_MODES = ("wireframe", "solid", "shaded", "matcap")
# The wireframe line colour: a pale blue-grey that reads on the dark
# viewport without competing with the yellow selection box or the
# cyan and orange M1 edit overlay drawn over it.
WIREFRAME_COLOR = (0.62, 0.70, 0.82)

# Render-scale blit (UI11): a fullscreen triangle that samples the
# scaled framebuffer's texture, upscaling it to the widget. No
# vertex attributes — positions come from gl_VertexID — so it draws
# with an empty VAO bound. Compiled inline here (viewport.py), not
# in shaders.py: the blit is a viewport mechanism, not a scene
# program.
_BLIT_VERT = """#version 330 core
out vec2 vUv;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    vUv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""
_BLIT_FRAG = """#version 330 core
in vec2 vUv;
uniform sampler2D uTex;
out vec4 fragColor;
void main() { fragColor = texture(uTex, vUv); }
"""

# The grid + axes sit 0.5 cm below the ground plane (z = 0). Drawn at
# exactly z = 0 they z-fight with any floor plane there and the grid
# lines bleed through the floor — visible in v0.1 too, once you look.
# 0.5 cm is far above depth-buffer precision at scene scale and far
# below anything a user can see.
GRID_Z = -0.5

# Light icons (C3): fixed, readable type colours rather than the
# stored light colour, so a black or very dark light can still be
# found and grabbed. Shape carries the meaning too (short point
# rays, long sun rays plus direction, a spot cone); colour is only
# the second cue. The pick radius is in widget pixels, matching the
# screen-size icon instead of pretending a light has mesh bounds.
LIGHT_ICON_COLORS = {"point": (0.94, 0.78, 0.22),
                     "sun": (0.94, 0.52, 0.10),
                     "spot": (0.22, 0.82, 0.94),
                     "disc": (0.72, 0.42, 0.96),
                     "sphere": (0.30, 0.88, 0.52)}
LIGHT_ICON_SELECTED_COLOR = (1.0, 1.0, 1.0)
LIGHT_ICON_HIGHLIGHT_COLOR = (1.0, 0.85, 0.2)
LIGHT_ICON_PICK_RADIUS_PX = 20.0


# Shadow texel snapping (SH4). Rounding the edges of a box whose
# size is still fitted continuously to the scene would not stop
# shimmer: every AABB change would still change the size of a texel.
# Each ortho extent therefore steps up to the next eighth of an
# octave (at most about 9% of headroom, at any scene scale), and the
# low edge sits on that extent's texel grid in absolute light-basis
# coordinates. Small AABB changes then leave both the texel size and
# every texel boundary where they were; only growing past a rung
# rescales the map, once, instead of rescaling it every frame.
SHADOW_EXTENT_STEPS_PER_OCTAVE = 8


def snap_shadow_axis(low, high, map_size, translation=0.0):
    """Snap one fitted shadow axis to whole texels (SH4).

    ``low`` and ``high`` are view-space centimetres. A view coordinate
    is ``basis . world + translation``, so subtracting the view
    matrix's translation gives absolute light-basis coordinates:
    the grid stays nailed to the world even when the sun's eye moves
    with the scene centre. The returned view-space interval always
    contains the fitted one, its extent is a fixed rung, and its
    absolute low edge is a whole number of texels of ``map_size``. If aligning the low edge makes
    the first rung a hair too small, the next rung is used.
    """
    low, high = float(low), float(high)
    translation = float(translation)
    map_size = int(map_size)
    if (not all(math.isfinite(v) for v in (low, high, translation))
            or high <= low or map_size <= 0):
        raise ValueError("bad shadow axis")
    absolute_low = low - translation
    absolute_high = high - translation
    steps = SHADOW_EXTENT_STEPS_PER_OCTAVE
    rung = math.ceil(math.log2(high - low) * steps)
    while True:
        extent = 2.0 ** (rung / steps)
        texel = extent / map_size
        start = math.floor(absolute_low / texel) * texel
        if start + extent >= absolute_high:
            return start + translation, start + extent + translation
        rung += 1


def probe_shadow_filter(texture_class=None):
    """SH2 binding probe: (filter, reason).

    Hardware PCF needs both comparison setters/getters and both
    enum values. Missing any piece selects rotated Poisson-16;
    initializeGL also verifies the allocated texture really kept
    comparison mode before compiling the hardware shader.
    """
    cls = QOpenGLTexture if texture_class is None else texture_class
    needed = ("setComparisonMode", "setComparisonFunction",
              "comparisonMode", "comparisonFunction",
              "ComparisonMode", "ComparisonFunction")
    missing = [name for name in needed if not hasattr(cls, name)]
    if not missing:
        if not hasattr(cls.ComparisonMode, "CompareRefToTexture"):
            missing.append("ComparisonMode.CompareRefToTexture")
        if not hasattr(cls.ComparisonFunction, "CompareLessEqual"):
            missing.append("ComparisonFunction.CompareLessEqual")
    if missing:
        return ("poisson", "QOpenGLTexture comparison binding "
                f"missing {', '.join(missing)}")
    return ("hardware", "QOpenGLTexture comparison binding present")


def _interleaved(mesh):
    """Pack position/normal/uv soup into one float array (8 floats/vert)."""
    pos, nor, uv = mesh["positions"], mesh["normals"], mesh["uvs"]
    verts = len(pos) // 3
    flat = array("f", [0.0]) * (verts * 8)
    for i in range(verts):
        base = i * 8
        flat[base] = pos[i * 3]
        flat[base + 1] = pos[i * 3 + 1]
        flat[base + 2] = pos[i * 3 + 2]
        flat[base + 3] = nor[i * 3]
        flat[base + 4] = nor[i * 3 + 1]
        flat[base + 5] = nor[i * 3 + 2]
        flat[base + 6] = uv[i * 2]
        flat[base + 7] = uv[i * 2 + 1]
    return flat, verts


def _set_scalar(gl, prog, name, value):
    """Set a float/int uniform by name, with raw GL calls.

    PySide6's QOpenGLShaderProgram.setUniformValue silently drops
    float values set by location: the call resolves to the color
    overload (whose signature accepts typing.Any), which a float
    uniform ignores — roughness, metalness and exposure all read as
    0 that way. T4 caught it because an exposure of 0 renders the
    whole scene black; the same bug had left roughness and metalness
    stuck at 0 since T1. The raw glUniform1f/glUniform1i calls set
    the value for real. The program must be bound when this runs,
    as it is in _draw_objects."""
    loc = prog.uniformLocation(name)
    if loc < 0:
        return
    if isinstance(value, int):
        gl.glUniform1i(loc, value)
    else:
        gl.glUniform1f(loc, float(value))


def _line_vao(gl, vertices):
    """Build a VAO+VBO for lines from interleaved pos(3)+color(3)
    floats. Returns (vao, vbo, vertex count)."""
    flat = array("f", vertices)
    vao = QOpenGLVertexArrayObject()
    vao.create()
    vao.bind()
    buf = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
    buf.create()
    buf.bind()
    buf.allocate(flat.tobytes(), len(flat.tobytes()))
    # PySide6 quirk (verified in the sandbox): normalized must be an int
    # (0), not False, and the offset must be a shiboken VoidPtr — a plain
    # int offset is rejected even though the signature prints as int.
    gl.glEnableVertexAttribArray(0)
    gl.glVertexAttribPointer(0, 3, GL_FLOAT, 0, 24, shiboken6.VoidPtr(0))
    gl.glEnableVertexAttribArray(1)
    gl.glVertexAttribPointer(1, 3, GL_FLOAT, 0, 24, shiboken6.VoidPtr(12))
    buf.release()
    vao.release()
    return vao, buf, len(flat) // 6


def _grid_verts(span):
    """Grid + axes vertices for a scene span: interleaved pos(3) +
    color(3) floats, two vertices per line segment. Pure (no GL),
    so the suite can check the geometry without a context. The
    grid is 10 cells across the span, 20% larger than the span
    each way. The X (red) and Y (green) axes lie on the floor
    and run 60% of the span — they are orientation cues, not
    clutter. The Z (blue) axis is a stub one grid step tall
    (F-COLOR): it used to run 60% of the span straight up through
    the middle of the scene, and a new user read the full-height
    blue line as a rendering bug. A stub at the origin still
    says which way is up without cutting through anything."""
    step = span / 10.0
    half = span * 1.2
    grid_rgb = (0.25, 0.25, 0.28)
    verts = []
    n = int(half / step)
    for i in range(-n, n + 1):
        verts += [i * step, -half, GRID_Z, *grid_rgb,
                  i * step, half, GRID_Z, *grid_rgb,
                  -half, i * step, GRID_Z, *grid_rgb,
                  half, i * step, GRID_Z, *grid_rgb]
    # Axes: X red, Y green, Z blue (a stub, not a line).
    for color, end in (((0.85, 0.25, 0.25), (span * 0.6, 0.0, GRID_Z)),
                       ((0.25, 0.75, 0.30), (0.0, span * 0.6, GRID_Z)),
                       ((0.30, 0.45, 0.9), (0.0, 0.0, GRID_Z + step))):
        verts += [0.0, 0.0, GRID_Z, *color,
                  end[0], end[1], end[2], *color]
    return verts


class Viewport(QOpenGLWidget):
    object_selected = QtCore.Signal(str)  # object id, or "" for none
    # Fired on every gizmo-drag step (T13): the window refreshes the
    # inspector from the object, so the spin boxes follow the drag
    # live. No payload — the selected object is the one that moved.
    transform_changed = QtCore.Signal()
    # Gizmo-drag undo (T14): the window arms its live-edit snapshot
    # when a drag starts and commits it as one undo step when the
    # drag ends. No payload — the snapshot covers the whole scene.
    gizmo_drag_started = QtCore.Signal()
    gizmo_drag_finished = QtCore.Signal()
    # Frame stats (UI10): fired after every paint that was measured.
    # The window updates its FPS readout from frame_stats(); no
    # payload — the numbers live on the viewport.
    frame_stats_changed = QtCore.Signal()
    # SH5: fired the moment the viewport's ladder level really
    # changes — a tuner step or a pinned mode — so the window's
    # plain label is never a frame behind. An export override
    # does not change the viewport level and never fires it.
    quality_level_changed = QtCore.Signal()
    # M1: element selection or edit controls changed; the window
    # refreshes its plain-words selection label and buttons.
    edit_selection_changed = QtCore.Signal()
    # M4 knife: a plain-words line for the status bar while two
    # points are being clicked, then the two local points and the
    # local viewing direction, for the window to cut with.
    knife_status = QtCore.Signal(str)
    knife_finished = QtCore.Signal(object, object, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        fmt = QtGui.QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QtGui.QSurfaceFormat.CoreProfile)
        fmt.setDepthBufferSize(24)
        fmt.setSamples(4)
        self.setFormat(fmt)
        self.setMinimumSize(320, 240)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        # Mouse tracking (T13): hover highlighting needs move events
        # with no button held, which Qt only sends when tracking is
        # on. (QTest sends the events directly, so tests pass either
        # way — this is for real use.)
        self.setMouseTracking(True)
        self._scene = None
        self._base_path = None  # folder the scene was loaded from;
        # mesh_file paths resolve against it (T7). None for a fresh
        # unsaved scene, which has no mesh files to resolve.
        self._gl = None
        # Mesh assets (T7): _mesh_assets maps a resolved asset path to
        # its loaded mesh dict (loaded once per scene, shared by every
        # object that references the file); _mesh_paths maps an object
        # id to its resolved path (or None when the file cannot load —
        # a paint never crashes on a mesh, it just skips the object).
        self._mesh_assets = {}
        self._mesh_paths = {}
        # M1 inline edited meshes: object id -> (revision, buffer
        # version, validated mesh). The scene dict remains the
        # authority; this only avoids validating arrays every paint.
        self._inline_meshes = {}
        self._mesh_buffer_versions = {}
        self._programs = {}  # name -> QOpenGLShaderProgram
        self._shader_error = None  # plain message if init failed, else None
        self._shader_error_shown = False
        # Dynamic PBR programs (C3): exact visible-light count ->
        # compiled program. The launch 3-light program seeds it;
        # another count compiles once and is reused when the scene
        # returns to it. _light_shader_error_count marks a
        # _shader_error as one count's hardware compile/link failure
        # rather than a dead renderer, so deleting or hiding a
        # light can recover and the same failure is not recompiled
        # on every paint. No count is capped or trimmed here.
        self._pbr_programs = {}
        self._light_shader_error_count = None
        # One dynamic line buffer for every light icon, re-uploaded
        # per interactive paint (camera, animation, and selection
        # all move icons); None until a scene actually shows one.
        self._light_icon_vao = None
        self._light_icon_vbo = None
        # Measured light cost (C3): the last completed shaded paint
        # that frame stats accepted, and the visible count it was
        # measured with. None until such a paint exists.
        self._last_light_frame_ms = None
        self._last_light_frame_count = None
        # object id -> (vbo, vao, ibo or None, draw count, indexed, key)
        # draw count is a vertex count for soup objects (glDrawArrays) or
        # an index count for indexed objects (glDrawElements).
        self._vbos = {}
        # Object ids routed through the indexed mesh path (T2 test hook).
        # Mesh objects are indexed by definition (T7, via _is_indexed)
        # and never need this hook.
        self._indexed = set()
        # Procedural styles (TX2): _textures caches one baked style
        # per (texture name, base color, merged params, bond, bake
        # size) — the entry dict _ensure_procedural builds (colour
        # texture, measured bytes, mip levels, filtering, where the
        # bake came from). _procedural_details caches the generated
        # normal + roughness pair per (name, params, bond, size),
        # without the colour: the relief of oak does not change with
        # the stain on it, so every colour of a style shares one
        # pair on the card. _procedural_detail_enabled is a test and
        # diagnosis hook, not a setting — False draws the styles
        # flat, the way TX did, so a probe can measure the relief
        # against its absence.
        self._textures = {}
        self._procedural_details = {}
        self._procedural_detail_enabled = True
        # Image maps (TX, TX2): _map_textures caches one uploaded
        # texture per (resolved path, file stamp, quality bucket) —
        # the stamp (texture_cache.file_stamp) means an image edited
        # on disk reloads on the next paint, and the bucket means
        # each quality rung keeps its own copy. Colour against data
        # is not in the key: the uploaded bytes are the same either
        # way and the shader decodes, so one picture serving as a
        # colour map and a data map is one texture. _map_content
        # carries that further, (content hash, bucket, hardware
        # limit) to the same entry, so the same picture in two
        # folders uploads once; the path dict then aliases it, which
        # is why the memory maths counts distinct entries. Each
        # entry is the dict _ensure_map_texture builds (texture,
        # measured bytes with mipmaps, problem, sizes, filtering,
        # where the upload came from). _map_placeholder is the one
        # shared magenta/black checker every missing or unreadable
        # image draws as. _map_warnings is the plain-words list from
        # the last shaded draw. _gl_max_texture_size and
        # _gl_max_anisotropy are the hardware's own numbers, asked
        # once with a context current. _texture_cache_dir overrides
        # the disk cache's folder when it is not None ("" turns the
        # disk cache off); None means the environment or the user's
        # cache folder, resolved when asked.
        self._map_textures = {}
        self._map_content = {}
        self._map_placeholder = None
        self._map_warnings = []
        self._gl_max_texture_size = None
        self._gl_max_anisotropy = None
        self._texture_cache_dir = None
        # Hover-preview (UI12): (object id, material overrides) or
        # None. While set, that one object renders with the
        # overrides instead of its stored material; the scene is
        # untouched, so leaving the preview restores the object
        # exactly. The window sets this on combo highlight and
        # clears it when the popup closes or a pick applies.
        self._material_preview = None
        # Shadow map (T5): one 2048x2048 depth map from the shadow light.
        # _shadow_fbo is a QOpenGLFramebufferObject (NoAttachment) whose
        # handle carries the depth texture; _shadow_tex is the depth
        # texture itself. _shadow_error is set (plain words) when the
        # map could not be built — the scene still renders, shadowless.
        # _shadow_size is the size the map is built at now (UI11: the
        # tuner rebuilds it smaller, or drops it entirely).
        self._shadow_fbo = None
        self._shadow_tex = None
        self._shadow_error = None
        self._shadow_size = SHADOW_MAP_SIZE
        self._shadow_filter, self._shadow_filter_reason = \
            probe_shadow_filter()
        self._shadow_comparison_failed = False
        # C5 static cache: the exact depth-input signature the
        # current texture was rendered from, plus a measured count
        # of real depth passes. None is dirty.
        self._shadow_cache_key = None
        self._shadow_render_count = 0
        # Frame stats (UI10) + self-tuning quality (UI11).
        # _frame_times holds the last FRAME_STATS_WINDOW paint costs
        # in ms. _skip_next_frame_time drops the first paint after a
        # scene load: it builds every VBO at once (a one-time setup
        # cost, ~1 s on the tavern in the sandbox), which says
        # nothing about the scene's sustained frame rate.
        self._frame_times = deque(maxlen=FRAME_STATS_WINDOW)
        self._skip_next_frame_time = True
        self._last_paint_end = None
        # Test hook (UI11): extra seconds slept inside each paint,
        # so a test can drive the tuner with a slow scene without
        # building one. Always 0 in real use.
        self._paint_delay = 0.0
        # PKL: pack overlay draw callbacks (§5.2), each called
        # with (gl, proj, view) after the scene and the gizmo.
        self._overlay_callbacks = []
        # Tuner state (UI11): the current ladder level, the
        # consecutive slow/fast streaks, and the settle countdown
        # after a level change. _quality_override counts nested
        # full_quality() uses (exports); while it is nonzero the
        # effective level is 0 and the tuner does not count.
        self._quality_level = 0
        self._tuner_slow = 0
        self._tuner_fast = 0
        self._tuner_settle = 0
        self._quality_override = 0
        # Quality mode (R2): "auto" lets the tuner move the level;
        # a pinned mode holds the ladder at one level and the
        # tuner steps aside until the mode returns to "auto".
        self._quality_mode = "auto"
        self._quality_pinned = None
        # Shading mode (SHD): Shaded at launch, always, so an
        # existing scene opens looking exactly as it did before
        # the modes existed. _wireframes caches one line buffer
        # per object id — (mesh key, (vao, vbo, vertex count) or
        # None for a mesh with no edges) — built lazily on the
        # first wireframe paint and rebuilt only when the mesh key
        # changes, the same lifecycle as _vbos.
        self._shading_mode = "shaded"
        self._wireframes = {}
        # Render scale (UI11): the scaled FBO + blit program, built
        # lazily on the first scaled paint and rebuilt when the
        # widget size or the scale changes. _target_fbo/_target_size
        # are the framebuffer + viewport the current paint draws
        # into (the widget's own FBO at full scale); the shadow pass
        # restores them, not the widget FBO directly.
        self._scale_fbo = None
        self._scale_fbo_size = None
        self._blit_program = None
        self._blit_vao = None
        self._target_fbo = None
        self._target_size = (0, 0)
        self._grid = None    # (vao, vbo, vertex count, span key)
        self._sel_vao = None  # unit-cube edge VAO for the selection box
        self._sel_vbo = None
        self._sel_count = 0
        # Particles (T17): one VAO + one VBO, created lazily on the
        # first paint that has live particles and reused after — the
        # VBO's storage is re-uploaded every frame, the VAO's
        # attribute bindings never change. _particle_count is the
        # live count from the last paint (0 for a scene with no
        # emitters, or before the first paint).
        self._particle_vao = None
        self._particle_vbo = None
        self._particle_count = 0
        # Contact shadows (AO): one unit-quad VAO, created lazily;
        # _contact_count is the patch count from the last paint.
        # _disable_contact_shadows is a test/proof hook only — no
        # user control reads it; the feature is automatic (U41).
        self._contact_vao = None
        self._contact_vbo = None
        self._contact_count = 0
        self._disable_contact_shadows = False
        self._frame = 0
        self.selected_id = None
        # Gizmo (T12): the transform mode, default Move. One VAO per
        # (mode, highlight) pair is built lazily and cached in
        # _gizmo_vaos (T13 adds the highlight dimension: the hovered
        # handle draws brighter, so each mode has one plain VAO plus
        # one per hovered axis).
        # _gizmo_suppressed hides the gizmo while a render is being
        # grabbed (render_frame_to sets it): the gizmo is
        # interactive-viewport only and never appears in an exported
        # frame. The selection box is NOT suppressed — it has always
        # been part of the grabbed viewport, and T12 does not change
        # that.
        # _gizmo_hover (T13) is the axis under the pointer ("x", "y",
        # "z") or None; _gizmo_drag is the drag state dict while a
        # handle is being dragged, else None.
        self.gizmo_mode = "move"
        self._gizmo_vaos = {}
        self._gizmo_suppressed = False
        self._gizmo_hover = None
        self._gizmo_drag = None
        # C4 transparent PNG capture: the RGBA framebuffer one
        # paint is drawing into, else None. Its presence is also
        # the clean-scene switch (no grid or editor overlay).
        self._transparent_capture_fbo = None
        # Orbit camera: target + distance + azimuth/elevation (degrees).
        self.target = (0.0, 0.0, 0.0)
        self.distance = 400.0
        self.azimuth = -126.0
        self.elevation = 29.0
        self._drag_button = None
        self._drag_pos = None
        self._press_pos = None
        # M1 edit session. Selection is session state, never scene
        # data, and entering Edit mode always starts with nothing
        # selected unless undo/redo is restoring a live session.
        self._edit_object_id = None
        self._edit_topology = None
        self._edit_element_mode = "vertex"
        self._edit_selection = set()
        self._box_select_enabled = False
        self._box_drag_start = None
        self._box_drag_current = None
        self._box_drag_add = False
        self._edit_overlay_cache = None
        # M4 precision session state, never scene data: the pivot
        # and axes an edit gizmo works with, proportional editing
        # and its radius in local centimetres, and a knife waiting
        # for its clicks. The defaults are M1 exactly.
        self._edit_pivot = "selection"
        self._edit_orientation = "world"
        self._proportional = False
        self._proportional_radius = 50.0
        self._knife_active = False
        self._knife_start = None

    # -- scene ----------------------------------------------------------
    def set_scene(self, scene, base_path=None):
        self._scene = scene
        self._base_path = base_path
        self._frame = 0
        self.selected_id = None
        self._mesh_assets = {}
        self._mesh_paths = {}
        self._inline_meshes = {}
        self._mesh_buffer_versions = {}
        self._edit_object_id = None
        self._edit_topology = None
        self._edit_selection = set()
        self._edit_element_mode = "vertex"
        self._box_select_enabled = False
        self._box_drag_start = None
        self._box_drag_current = None
        self._edit_overlay_cache = None
        self._edit_pivot = "selection"
        self._edit_orientation = "world"
        self._proportional = False
        self._knife_active = False
        self._knife_start = None
        # A new scene invalidates a preview (UI12): the previewed
        # object belongs to the old scene.
        self._material_preview = None
        self._shadow_cache_key = None
        self._drop_vbos()
        # A new scene has its own load: the old scene's frame times
        # and tuner streaks describe nothing about it, so they go —
        # and the next paint (a full VBO rebuild) is skipped, the
        # same as the first paint after construction.
        self._frame_times.clear()
        self._last_light_frame_ms = None
        self._last_light_frame_count = None
        self._tuner_slow = 0
        self._tuner_fast = 0
        self._tuner_settle = 0
        self._skip_next_frame_time = True
        self.frame()
        self.update()

    # -- light objects (C3) --------------------------------------------
    @staticmethod
    def _is_light(obj):
        """A light object by either half of its schema identity
        (kind and shape are both "light"), so a hand-built or
        partly repaired dict can never fall into the mesh path."""
        return isinstance(obj, dict) and (
            obj.get("kind") == "light" or obj.get("shape") == "light")

    def _geometry_objects(self):
        """Every scene object that is real geometry, in scene
        order. This is the one list mesh draws, buffers, bounds,
        framing, shadow casters, counts, and geometry picking use;
        lights are excluded by construction, not remembered at
        each call site. Emitters stay in: their marker box is a
        mesh the viewport has always drawn, unlike the exporters'
        narrower scene.geometry_objects()."""
        if not self._scene:
            return []
        return [obj for obj in self._scene.get("objects", [])
                if not self._is_light(obj)]

    def _light_objects(self):
        """Every light object in scene order, through scene.py's
        ``light_objects`` API -- the order they shade in."""
        return scene_mod.light_objects(self._scene) if self._scene else []

    def _visible_light_objects(self):
        """The lights that shade, cast, and show an icon: visible
        ones, in scene order. A hidden light contributes nothing
        and does not occupy a shader array element."""
        return [obj for obj in self._light_objects()
                if obj.get("visible", True) is not False]

    def _shadow_light(self, lights=None):
        """The designated shadow light when it is visible, else
        None. scene.py's ``shadow_light`` decides which light is
        designated and eligible (C5 picker, visible, Cast shadow
        on; old scenes migrate through the C3 fallback);
        intersecting it with the lights
        being shaded keeps the shadow index and the map on the
        same light."""
        if lights is None:
            lights = self._visible_light_objects()
        chosen = scene_mod.shadow_light(self._scene) if self._scene else None
        if not isinstance(chosen, dict):
            return None
        return next((obj for obj in lights
                     if obj.get("id") == chosen.get("id")), None)

    @staticmethod
    def _light_data(obj):
        data = obj.get("light") if isinstance(obj, dict) else None
        return data if isinstance(data, dict) else {}

    @classmethod
    def _light_type(cls, obj):
        kind = cls._light_data(obj).get("type")
        return kind if kind in shader_mod.LIGHT_TYPE_CODES else "point"

    @staticmethod
    def _light_number(value, default, minimum=None, maximum=None):
        """One finite light number. Scene normalization owns the
        stored ranges; this only keeps a hand-built dict from
        putting NaN or text into a uniform, and applies the
        physical floor/ceiling the shader maths itself needs."""
        try:
            number = float(value)
        except (TypeError, ValueError):
            return default
        if not math.isfinite(number):
            return default
        if minimum is not None:
            number = max(minimum, number)
        if maximum is not None:
            number = min(maximum, number)
        return number

    def _sampled_light(self, obj):
        """A light dict whose transform is sampled at the current
        frame, so position, direction, shadow, icon, and pick all
        follow the same animation the gizmo sits on. The scene
        dict itself is never touched."""
        sampled = dict(obj)
        sampled.setdefault("id", "")
        sampled.setdefault("position", [0.0, 0.0, 0.0])
        sampled.setdefault("rotation", [0.0, 0.0, 0.0])
        sampled.setdefault("scale", [1.0, 1.0, 1.0])
        sampled.update(anim_mod.sample_object(
            self._scene or {}, sampled, self._frame))
        return sampled

    def _light_direction_for(self, sampled):
        """The unit direction a sampled light travels: scene.py's
        ``light_direction`` (rotated local -Z) on the sampled
        transform. Scale is deliberately absent, so scaling a light
        with the gizmo is harmless. A degenerate answer points
        down, the unrotated local -Z in this z-up world."""
        direction = scene_mod.light_direction(sampled)
        try:
            direction = tuple(float(v) for v in direction[:3])
        except (TypeError, ValueError):
            return (0.0, 0.0, -1.0)
        length = math.sqrt(sum(v * v for v in direction))
        if len(direction) != 3 or not math.isfinite(length) \
                or length < 1e-12:
            return (0.0, 0.0, -1.0)
        return tuple(v / length for v in direction)

    def _light_icons_visible(self):
        """Icons are interactive furniture: hidden while a render
        suppresses the gizmo, and hidden under full_quality() even
        if a caller forgot to suppress it, so a clean render can
        never carry one."""
        return not self._gizmo_suppressed and not self._quality_override

    # -- mesh assets (T7) ----------------------------------------------
    def _mesh_for(self, obj):
        """The loaded mesh dict for a mesh object, or None when the
        asset cannot load (missing file, corrupt file, no base path).
        Each asset loads once per scene and is cached by resolved
        path; the per-object memo means a failed load is not retried
        on every paint."""
        if obj.get("shape") != "mesh":
            return None
        obj_id = obj["id"]
        if isinstance(obj.get("mesh_data"), dict):
            revision = obj.get("mesh_revision", 0)
            version = self._mesh_buffer_versions.get(obj_id, 0)
            cached = self._inline_meshes.get(obj_id)
            if cached is not None and cached[:2] == (revision, version):
                return cached[2]
            try:
                mesh = meshfile_mod.validate_mesh(obj["mesh_data"])
            except ValueError:
                return None
            self._inline_meshes[obj_id] = (revision, version, mesh)
            return mesh
        if obj_id in self._mesh_paths:
            path = self._mesh_paths[obj_id]
            return self._mesh_assets.get(path) if path else None
        mesh_file = obj.get("mesh_file")
        path = None
        if mesh_file and (self._base_path or os.path.isabs(mesh_file)):
            path = mesh_file if os.path.isabs(mesh_file) \
                else os.path.join(self._base_path, mesh_file)
            try:
                if path not in self._mesh_assets:
                    self._mesh_assets[path] = meshfile_mod.load_mesh(path)
            except (OSError, ValueError):
                path = None
        self._mesh_paths[obj_id] = path
        return self._mesh_assets.get(path) if path else None

    def mesh_triangle_counts(self):
        """{object id: triangle_count} for the scene's mesh objects,
        from the assets' recorded counts. Loads any asset not yet
        cached — the window's triangle readout uses this."""
        counts = {}
        if self._scene:
            for obj in self._geometry_objects():
                if obj.get("shape") == "mesh":
                    mesh = self._mesh_for(obj)
                    if mesh is not None:
                        counts[obj["id"]] = mesh["triangle_count"]
        return counts

    def _object_bounds(self, obj):
        """Local bounds for picking, framing, selection and shadows:
        primitives use their analytic bounds; mesh objects use the
        bounds of the asset's vertices (an unloadable mesh falls back
        to the same 100 cm box local_bounds uses for unknown
        shapes). A light has no mesh bounds; geometry callers use
        _geometry_objects(), and the tiny box here only keeps a
        stray direct call harmless."""
        if self._is_light(obj):
            return (-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)
        if obj.get("shape") == "mesh":
            mesh = self._mesh_for(obj)
            if mesh is not None:
                return mesh["bounds"]
            return (-50.0, -50.0, -50.0), (50.0, 50.0, 50.0)
        return local_bounds(obj["shape"], obj.get("params", {}))

    def refresh(self):
        """Rebuild changed buffers on the next paint. Cheap: only objects
        whose shape/params changed get re-tessellated."""
        self.update()

    def set_frame(self, frame):
        self._frame = int(frame)
        self.update()

    def current_frame(self):
        return self._frame

    # -- gizmo (T12) -----------------------------------------------------
    def set_gizmo_mode(self, mode):
        """Switch the gizmo mode: "move", "rotate", or "scale".
        Raises ValueError on an unknown mode. No-op when the mode is
        already current — the toolbar buttons and shortcuts both call
        here, and a redundant call must not repaint."""
        if mode not in GIZMO_MODES:
            raise ValueError(
                f"unknown gizmo mode: {mode!r} "
                f"(expected one of {', '.join(GIZMO_MODES)})")
        if mode == self.gizmo_mode:
            return
        self.gizmo_mode = mode
        self.update()

    def set_gizmo_suppressed(self, suppressed):
        """Hide the gizmo while a render is being grabbed.
        render_frame_to sets this around its grab and clears it
        after; either change repaints, so the gizmo comes back in
        the live view as soon as the grab is done."""
        self._gizmo_suppressed = bool(suppressed)
        self.update()

    def set_material_preview(self, obj_id, overrides):
        """Hover-preview (UI12): render one object with these
        material values instead of its stored ones — a fragment
        of a material dict (roughness, metalness, texture,
        base_color). The scene is untouched: the preview lives
        only in the viewport until clear_material_preview. The
        overrides are copied, so the caller keeps its own dict."""
        self._material_preview = (obj_id, dict(overrides))
        self.update()

    def clear_material_preview(self):
        """End a hover-preview (UI12): the object renders from
        its stored material again. Idempotent — safe to call
        from every exit path, and a no-op repaint when nothing
        is previewed."""
        if self._material_preview is not None:
            self._material_preview = None
            self.update()

    def _gizmo_center(self):
        """Sampled world position of the selected object — the point
        the gizmo is drawn on (T12) and picked and dragged around
        (T13) — or None with no selection. Sampled, not the base
        transform, so the gizmo follows the animation."""
        if not self._scene or not self.selected_id:
            return None
        obj = next((o for o in self._scene["objects"]
                    if o["id"] == self.selected_id), None)
        if obj is None:
            return None
        model = self._model_matrix(obj)
        if self._edit_object_id == obj["id"] \
                and self._edit_topology is not None:
            center = meshedit_mod.pivot_point(
                self._edit_topology, self._edit_element_mode,
                self._edit_selection, self._edit_pivot)
            return None if center is None else apply_matrix(model, center)
        return (model[0][3], model[1][3], model[2][3])

    def _destroy_entry(self, entry):
        """Destroy one object's VAO + VBO + optional IBO. Caller must
        have the GL context current (paint time, or via the
        makeCurrent pattern in _drop_vbos / cleanup_gl)."""
        buf, vao, ibo = entry[0], entry[1], entry[2]
        for obj in (vao, buf, ibo):
            if obj is None:
                continue
            try:
                obj.destroy()
            except Exception:
                pass

    def _drop_vbos(self):
        # GL objects must be destroyed with the context current, or Qt
        # warns at shutdown ("destroyed without a current context").
        made_current = False
        try:
            if self.context() is not None:
                self.makeCurrent()
                made_current = True
        except Exception:
            pass
        for entry in self._vbos.values():
            self._destroy_entry(entry)
        self._vbos = {}
        for _key, entry in self._wireframes.values():
            self._destroy_wireframe(entry)
        self._wireframes = {}
        # A new scene drops the old scene's textures too (TX, TX2):
        # the context is current here, and a long session must not
        # hold every texture it ever opened. What the new scene
        # actually uses comes back on its first paint, from the disk
        # cache where it can, so dropping the card copies is cheap.
        self._destroy_map_textures()
        self._destroy_procedural_textures()
        if made_current:
            try:
                self.doneCurrent()
            except Exception:
                pass

    @staticmethod
    def _destroy_wireframe(entry):
        """Destroy one cached wireframe line VAO + VBO (SHD), or
        nothing for a mesh that had no edges. Caller must have the
        GL context current, as with _destroy_entry."""
        if entry is None:
            return
        for gl_obj in entry[:2]:
            try:
                gl_obj.destroy()
            except Exception:
                pass

    def _prune_vbos(self):
        """Destroy entries for objects no longer in the scene. Called
        from _draw_objects, where the context is current. Without this,
        deleting an object leaked its VAO/VBO until the next scene
        change — the one lifecycle gap T1 left behind."""
        if self._scene is None:
            return
        live = {o["id"] for o in self._geometry_objects()}
        stale = [oid for oid in self._vbos if oid not in live]
        for oid in stale:
            self._destroy_entry(self._vbos.pop(oid))
            self._indexed.discard(oid)
            self._mesh_paths.pop(oid, None)
            self._inline_meshes.pop(oid, None)
            self._mesh_buffer_versions.pop(oid, None)
        # Wireframe buffers (SHD) prune on their own: an object
        # only ever painted in wireframe has no VBO entry above.
        for oid in [oid for oid in self._wireframes if oid not in live]:
            self._destroy_wireframe(self._wireframes.pop(oid)[1])

    def _is_indexed(self, obj):
        """True when the object draws through the indexed path: mesh
        objects (T7) always do — their asset data is indexed by
        definition. Smooth shading (T3) routes through it, and the
        set_indexed hook can force any object onto it. A missing flag
        falls back to the shape default, so hand-built object dicts
        behave."""
        if obj.get("shape") == "mesh":
            return True
        if obj["id"] in self._indexed:
            return True
        return bool(obj.get("smooth_shading",
                            default_smooth_shading(obj.get("shape", "box"))))

    def set_indexed(self, object_id, indexed=True):
        """Force one object onto (or off) the indexed mesh path (T2
        test hook). Smooth-shaded objects and mesh objects are
        indexed regardless of this hook. The mesh key covers the
        indexed flag, so the next paint rebuilds the object's buffers
        through the other builder. No GL calls here — the rebuild
        happens at paint time."""
        if indexed:
            self._indexed.add(object_id)
        else:
            self._indexed.discard(object_id)
        self.update()

    # -- mesh edit mode (M1) -------------------------------------------
    def _object_by_id(self, object_id):
        if not self._scene or not object_id:
            return None
        return next((o for o in self._scene["objects"]
                     if o["id"] == object_id), None)

    @property
    def edit_mode(self):
        return self._edit_object_id is not None

    @property
    def edit_object_id(self):
        return self._edit_object_id

    @property
    def edit_element_mode(self):
        return self._edit_element_mode

    @property
    def edit_selection(self):
        return set(self._edit_selection)

    @property
    def box_select_enabled(self):
        return self._box_select_enabled

    def edit_topology(self):
        return self._edit_topology

    def enter_edit_mode(self, object_id, element_mode="vertex",
                        selection=None):
        """Enter Edit mode for an object that already has scene mesh
        data. The window owns explicit primitive/import conversion;
        the viewport never silently changes scene data here."""
        obj = self._object_by_id(object_id)
        if obj is None or self._is_light(obj) \
                or not isinstance(obj.get("mesh_data"), dict):
            return False
        try:
            meshfile_mod.validate_mesh(obj["mesh_data"])
        except ValueError:
            return False
        if element_mode not in meshedit_mod.ELEMENT_MODES:
            raise ValueError(f"unknown element mode: {element_mode!r}")
        self._edit_object_id = object_id
        self.selected_id = object_id
        self._edit_topology = meshedit_mod.MeshTopology(obj["mesh_data"])
        self._edit_element_mode = element_mode
        self._edit_selection = self._edit_topology.valid_selection(
            element_mode, selection or set())
        self._box_select_enabled = False
        self._box_drag_start = None
        self._box_drag_current = None
        self._edit_overlay_cache = None
        self._gizmo_hover = None
        self._knife_active = False
        self._knife_start = None
        self.edit_selection_changed.emit()
        self.update()
        return True

    def exit_edit_mode(self):
        if self._edit_object_id is None:
            return
        self._edit_object_id = None
        self._edit_topology = None
        self._edit_selection = set()
        self._box_select_enabled = False
        self._box_drag_start = None
        self._box_drag_current = None
        self._edit_overlay_cache = None
        self._gizmo_hover = None
        self._knife_active = False
        self._knife_start = None
        self.edit_selection_changed.emit()
        self.update()

    def set_edit_element_mode(self, mode):
        if mode not in meshedit_mod.ELEMENT_MODES:
            raise ValueError(f"unknown element mode: {mode!r}")
        if mode == self._edit_element_mode:
            return
        self._edit_element_mode = mode
        self._edit_selection = set()
        self._edit_overlay_cache = None
        self.edit_selection_changed.emit()
        self.update()

    def set_edit_selection(self, selection):
        if self._edit_topology is None:
            return
        self._edit_selection = self._edit_topology.valid_selection(
            self._edit_element_mode, selection)
        self._edit_overlay_cache = None
        self.edit_selection_changed.emit()
        self.update()

    def clear_edit_selection(self):
        if self._edit_selection:
            self.set_edit_selection(set())

    def set_box_select_enabled(self, enabled):
        self._box_select_enabled = bool(enabled)
        self.update()

    def _project_local_points(self, points, model):
        """Project local points to widget pixels with one matrix.

        Manual matrix math avoids building a Qt vector per vertex on
        dense meshes. Qt matrix data is column-major.
        """
        proj, view = self._matrices()
        qmodel = QtGui.QMatrix4x4(*[v for row in model for v in row])
        data = (proj * view * qmodel).data()
        rows = [[data[col * 4 + row] for col in range(4)]
                for row in range(4)]
        width, height = max(1, self.width()), max(1, self.height())
        (a, b, c, d), (e, f, g, h), (i, j, k, l), (m, n, o, q) = rows
        projected = []
        append = projected.append
        for x, y, z in points:
            w = m * x + n * y + o * z + q
            if w <= 1e-9:
                append(None)
                continue
            append((((a * x + b * y + c * z + d) / w + 1.0) * width / 2.0,
                    (1.0 - (e * x + f * y + g * z + h) / w) * height / 2.0,
                    (i * x + j * y + k * z + l) / w))
        return projected

    def project_edit_vertices(self):
        obj = self._object_by_id(self._edit_object_id)
        if obj is None or self._edit_topology is None:
            return []
        return self._project_local_points(
            self._edit_topology.vertex_positions, self._model_matrix(obj))

    def pick_edit_element(self, x, y):
        if self._edit_topology is None:
            return None
        return meshedit_mod.pick_element(
            self._edit_topology, self.project_edit_vertices(),
            self._edit_element_mode, x, y)

    def select_edit_element_at(self, x, y, add=False):
        picked = self.pick_edit_element(x, y)
        if picked is None:
            if not add:
                self.clear_edit_selection()
            return None
        if add:
            selection = set(self._edit_selection)
            if picked in selection:
                selection.remove(picked)
            else:
                selection.add(picked)
            self.set_edit_selection(selection)
        else:
            self.set_edit_selection({picked})
        return picked

    def box_select_edit(self, left, top, right, bottom, add=False):
        if self._edit_topology is None:
            return set()
        found = meshedit_mod.box_select(
            self._edit_topology, self.project_edit_vertices(),
            self._edit_element_mode, left, top, right, bottom)
        self.set_edit_selection(found | self._edit_selection
                                if add else found)
        return found

    def delete_edit_selection(self):
        """Delete the current elements. The caller snapshots undo."""
        obj = self._object_by_id(self._edit_object_id)
        if obj is None or self._edit_topology is None:
            return False
        result = self._edit_topology.delete_selection(
            obj["mesh_data"], self._edit_element_mode,
            self._edit_selection)
        if result is None:
            return False
        obj["mesh_data"] = result
        obj["mesh_revision"] = int(obj.get("mesh_revision", 0)) + 1
        self._mesh_buffer_versions[obj["id"]] = (
            self._mesh_buffer_versions.get(obj["id"], 0) + 1)
        self._inline_meshes.pop(obj["id"], None)
        self._edit_topology = meshedit_mod.MeshTopology(result)
        self._edit_selection = set()
        self._edit_overlay_cache = None
        self.edit_selection_changed.emit()
        self.update()
        return True

    def replace_edit_mesh(self, mesh, mode, selection):
        """Put a finished M3 tool result on the edited object.

        The window works the tool out on a copy and snapshots undo
        only once it has succeeded, so this never has to refuse a
        half-done edit: it validates the mesh before touching the
        scene, then swaps the geometry in one step. The revision
        and the buffer version both move, which is what makes the
        object buffer, the wireframe buffer, and the edit overlay
        rebuild on the next paint (their cache keys carry both);
        the inline mesh memo goes too. The topology is derived
        again from the new mesh, and the selection is the tool's
        own, filtered to elements that really exist.
        """
        obj = self._object_by_id(self._edit_object_id)
        if obj is None or mode not in meshedit_mod.ELEMENT_MODES:
            return False
        try:
            checked = meshfile_mod.validate_mesh(mesh)
        except ValueError:
            return False
        obj["mesh_data"] = {
            key: list(checked[key])
            for key in ("positions", "normals", "uvs", "indices")}
        obj["mesh_revision"] = int(obj.get("mesh_revision", 0)) + 1
        self._mesh_buffer_versions[obj["id"]] = (
            self._mesh_buffer_versions.get(obj["id"], 0) + 1)
        self._inline_meshes.pop(obj["id"], None)
        self._edit_topology = meshedit_mod.MeshTopology(obj["mesh_data"])
        self._edit_element_mode = mode
        self._edit_selection = self._edit_topology.valid_selection(
            mode, selection or set())
        self._edit_overlay_cache = None
        self._gizmo_hover = None
        self.edit_selection_changed.emit()
        self.update()
        return True

    # -- mesh precision session (M4) ---------------------------------
    @property
    def edit_pivot(self):
        return self._edit_pivot

    @property
    def edit_orientation(self):
        return self._edit_orientation

    @property
    def proportional_enabled(self):
        return self._proportional

    @property
    def proportional_radius(self):
        return self._proportional_radius

    @property
    def knife_active(self):
        return self._knife_active

    def set_edit_pivot(self, pivot):
        if pivot not in meshedit_mod.PIVOT_MODES:
            raise ValueError(f"unknown pivot: {pivot!r}")
        self._edit_pivot = pivot
        self.update()

    def set_edit_orientation(self, orientation):
        if orientation not in meshedit_mod.ORIENTATION_MODES:
            raise ValueError(f"unknown orientation: {orientation!r}")
        self._edit_orientation = orientation
        self._gizmo_hover = None
        self.update()

    def set_proportional(self, enabled, radius=None):
        self._proportional = bool(enabled)
        if radius is not None:
            self._proportional_radius = float(radius)
        self.update()

    def _gizmo_axes(self):
        """The gizmo's three unit axes in world space.

        World axes everywhere except an edit session set to Local,
        where the axes are the object's own, read from its sampled
        model matrix so rotation and animation carry them. Scale
        only stretches a column of that matrix, never turns it, so
        normalising each column gives the true local directions.
        Object mode is untouched: its drag writes position,
        rotation, and scale fields, which are world fields.
        """
        axes = {axis: _gizmo_axis_frame(axis)[0]
                for axis in ("x", "y", "z")}
        obj = self._object_by_id(self._edit_object_id)
        if obj is None or self._edit_orientation != "local":
            return axes
        model = self._model_matrix(obj)
        for i, axis in enumerate(("x", "y", "z")):
            column = tuple(model[row][i] for row in range(3))
            length = math.sqrt(sum(v * v for v in column))
            if length > 1e-12:
                axes[axis] = tuple(v / length for v in column)
        return axes

    @staticmethod
    def _axis_frame(axes, axis):
        order = ("x", "y", "z")
        i = order.index(axis)
        return (axes[axis], axes[order[(i + 1) % 3]],
                axes[order[(i + 2) % 3]])

    def start_knife(self):
        """Wait for two clicks on the edited mesh. False off Edit."""
        if self._edit_object_id is None:
            return False
        self._knife_active = True
        self._knife_start = None
        self._gizmo_hover = None
        self.update()
        return True

    def cancel_knife(self):
        self._knife_active = False
        self._knife_start = None
        self.update()

    def knife_point_at(self, x, y):
        """The edited mesh's surface under a pixel, in local cm.

        A real ray against the real triangles, nearest first, so a
        knife click lands where it looks like it lands. None when
        the pixel is not on the shape.
        """
        obj = self._object_by_id(self._edit_object_id)
        ray = self._pick_ray(x, y)
        if obj is None or self._edit_topology is None or ray is None:
            return None
        inverse = mat_inverse(self._model_matrix(obj))
        origin = apply_matrix(inverse, ray[0])
        direction = tuple(
            sum(inverse[i][j] * ray[1][j] for j in range(3))
            for i in range(3))
        best = None
        for face in self._edit_topology.faces:
            if len(set(face)) < 3:
                continue
            a, b, c = (self._edit_topology.vertex_positions[v]
                       for v in face)
            u = tuple(b[i] - a[i] for i in range(3))
            v = tuple(c[i] - a[i] for i in range(3))
            p = (direction[1] * v[2] - direction[2] * v[1],
                 direction[2] * v[0] - direction[0] * v[2],
                 direction[0] * v[1] - direction[1] * v[0])
            bottom = sum(u[i] * p[i] for i in range(3))
            if abs(bottom) < 1e-12:
                continue
            delta = tuple(origin[i] - a[i] for i in range(3))
            first = sum(delta[i] * p[i] for i in range(3)) / bottom
            q = (delta[1] * u[2] - delta[2] * u[1],
                 delta[2] * u[0] - delta[0] * u[2],
                 delta[0] * u[1] - delta[1] * u[0])
            second = sum(direction[i] * q[i]
                         for i in range(3)) / bottom
            t = sum(v[i] * q[i] for i in range(3)) / bottom
            if first < -1e-9 or second < -1e-9 \
                    or first + second > 1.0 + 1e-9 or t < 0.0:
                continue
            if best is None or t < best[0]:
                best = (t, tuple(origin[i] + direction[i] * t
                                 for i in range(3)))
        return None if best is None else best[1]

    def _knife_click(self, x, y):
        point = self.knife_point_at(x, y)
        if point is None:
            self.knife_status.emit(
                "That click missed the shape. Click a point on "
                "the selected faces, or press Escape to stop.")
            return
        if self._knife_start is None:
            self._knife_start = point
            self.knife_status.emit(
                "Knife: first point set. Click the second point "
                "on the selected faces, or press Escape to stop.")
            self.update()
            return
        start, self._knife_start = self._knife_start, None
        self._knife_active = False
        obj = self._object_by_id(self._edit_object_id)
        inverse = mat_inverse(self._model_matrix(obj))
        view = self._view_dir()
        local_view = tuple(
            sum(inverse[i][j] * view[j] for j in range(3))
            for i in range(3))
        self.knife_finished.emit(start, point, local_view)
        self.update()

    def keyPressEvent(self, event):
        if self._knife_active and event.key() == QtCore.Qt.Key_Escape:
            self.cancel_knife()
            self.knife_status.emit("Knife stopped. Nothing was cut.")
            return
        super().keyPressEvent(event)

    def cleanup_gl(self):
        """Destroy all GL objects with the context current. Called on
        window close so shutdown is quiet."""
        made_current = False
        try:
            if self.context() is not None:
                self.makeCurrent()
                made_current = True
        except Exception:
            pass
        for entry in self._vbos.values():
            self._destroy_entry(entry)
        self._vbos = {}
        for _key, entry in self._wireframes.values():
            self._destroy_wireframe(entry)
        self._wireframes = {}
        self._indexed = set()
        if self._grid is not None:
            try:
                self._grid[0].destroy()
            except Exception:
                pass
            try:
                self._grid[1].destroy()
            except Exception:
                pass
            self._grid = None
        if self._sel_vao is not None:
            try:
                self._sel_vao.destroy()
            except Exception:
                pass
            self._sel_vao = None
        if self._sel_vbo is not None:
            try:
                self._sel_vbo.destroy()
            except Exception:
                pass
            self._sel_vbo = None
        for vao, buf, _count in self._gizmo_vaos.values():
            try:
                vao.destroy()
            except Exception:
                pass
            try:
                buf.destroy()
            except Exception:
                pass
        self._gizmo_vaos = {}
        if self._particle_vao is not None:
            try:
                self._particle_vao.destroy()
            except Exception:
                pass
            self._particle_vao = None
        if self._particle_vbo is not None:
            try:
                self._particle_vbo.destroy()
            except Exception:
                pass
            self._particle_vbo = None
        self._particle_count = 0
        if self._contact_vao is not None:
            try:
                self._contact_vao.destroy()
            except Exception:
                pass
            self._contact_vao = None
        if self._contact_vbo is not None:
            try:
                self._contact_vbo.destroy()
            except Exception:
                pass
            self._contact_vbo = None
        self._contact_count = 0
        self._destroy_procedural_textures()
        self._destroy_map_textures()
        if self._shadow_fbo is not None:
            try:
                self._shadow_fbo.destroy()
            except Exception:
                pass
            self._shadow_fbo = None
        if self._shadow_tex is not None:
            try:
                self._shadow_tex.destroy()
            except Exception:
                pass
            self._shadow_tex = None
        self._shadow_cache_key = None
        # Render scale (UI11): the scaled FBO + blit program have no
        # destroy() in this build — dropping the references frees
        # them. The blit VAO does have one.
        self._scale_fbo = None
        self._scale_fbo_size = None
        self._blit_program = None
        if self._blit_vao is not None:
            try:
                self._blit_vao.destroy()
            except Exception:
                pass
            self._blit_vao = None
        if self._edit_overlay_cache is not None:
            for entry in self._edit_overlay_cache[1].values():
                if entry is None:
                    continue
                for gl_obj in entry[:2]:
                    try:
                        gl_obj.destroy()
                    except Exception:
                        pass
            self._edit_overlay_cache = None
        for gl_obj in (self._light_icon_vao, self._light_icon_vbo):
            if gl_obj is not None:
                try:
                    gl_obj.destroy()
                except Exception:
                    pass
        self._light_icon_vao = None
        self._light_icon_vbo = None
        self._programs = {}
        self._pbr_programs = {}
        self._mesh_assets = {}
        self._mesh_paths = {}
        self._inline_meshes = {}
        if made_current:
            try:
                self.doneCurrent()
            except Exception:
                pass

    def _mesh_key(self, obj):
        # The indexed flag is part of the key, so switching an object
        # between the soup and indexed paths — by toggling smooth
        # shading or via set_indexed — rebuilds its buffers. A mesh
        # object's key is its asset file: re-pointing it at another
        # file rebuilds the buffers.
        if obj.get("shape") == "mesh":
            if isinstance(obj.get("mesh_data"), dict):
                return ("mesh-data", obj.get("mesh_revision", 0),
                        self._mesh_buffer_versions.get(obj["id"], 0), True)
            return ("mesh", obj.get("mesh_file", ""), True)
        return (obj["shape"], repr(sorted(obj.get("params", {}).items())),
                self._is_indexed(obj))

    def _geometry_for(self, obj):
        """The mesh dict one object draws from, through the exact
        path its VBO uses: the asset or inline data for a mesh
        object (an empty mesh when it cannot load, so a paint never
        crashes on a bad file), the indexed tessellation for a
        smooth or forced-indexed primitive, the soup otherwise.
        The wireframe buffer (SHD) reads the same dict, so the
        edges are the edges of the triangles on screen, never a
        second opinion about the shape."""
        if obj.get("shape") == "mesh":
            return self._mesh_for(obj) or {"positions": [], "normals": [],
                                           "uvs": [], "indices": []}
        if self._is_indexed(obj):
            return tessellate_indexed(obj["shape"], obj.get("params", {}))
        return tessellate(obj["shape"], obj.get("params", {}))

    def _ensure_vbo(self, obj):
        key = self._mesh_key(obj)
        entry = self._vbos.get(obj["id"])
        if entry is not None and entry[5] == key:
            return entry
        if entry is not None:
            self._destroy_entry(entry)
        indexed = self._is_indexed(obj)
        # An unloadable mesh draws nothing: an empty mesh builds an
        # empty VAO/IBO and glDrawElements with count 0 is a no-op.
        mesh = self._geometry_for(obj)
        flat, verts = _interleaved(mesh)
        buf = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
        buf.create()
        vao = QOpenGLVertexArrayObject()
        vao.create()
        vao.bind()
        buf.bind()
        buf.allocate(flat.tobytes(), len(flat.tobytes()))
        gl = self._gl
        # Attribute locations match the pbr_lite shader: 0 position,
        # 1 normal, 2 uv. See _line_vao for the PySide6 arg quirks.
        gl.glEnableVertexAttribArray(0)
        gl.glVertexAttribPointer(0, 3, GL_FLOAT, 0, VERTEX_STRIDE,
                                 shiboken6.VoidPtr(0))
        gl.glEnableVertexAttribArray(1)
        gl.glVertexAttribPointer(1, 3, GL_FLOAT, 0, VERTEX_STRIDE,
                                 shiboken6.VoidPtr(12))
        gl.glEnableVertexAttribArray(2)
        gl.glVertexAttribPointer(2, 2, GL_FLOAT, 0, VERTEX_STRIDE,
                                 shiboken6.VoidPtr(24))
        buf.release()
        ibo = None
        count = verts
        if indexed:
            # The element-buffer binding is part of VAO state, so the
            # IBO must be bound while the VAO is bound — and released
            # only AFTER the VAO is released, or the release would
            # unbind it from the VAO.
            ibo = QOpenGLBuffer(QOpenGLBuffer.IndexBuffer)
            ibo.create()
            ibo.bind()
            idx = array("I", mesh["indices"])
            ibo.allocate(idx.tobytes(), len(idx.tobytes()))
            count = len(mesh["indices"])
        vao.release()
        if ibo is not None:
            ibo.release()
        entry = (buf, vao, ibo, count, indexed, key)
        self._vbos[obj["id"]] = entry
        return entry

    def _ensure_wireframe(self, obj):
        """One object's cached wireframe line buffer (SHD), or None
        when its mesh has no edges (an unloadable or emptied mesh).

        Keyed by _mesh_key, exactly like the VBO: a geometry change
        — new parameters, an M1 edit's revision or buffer version,
        another asset file — rebuilds it, and nothing else does.
        The topology walk that welds split render vertices and
        dedupes shared edges therefore runs once per geometry
        change, never per paint, however dense the mesh is. There
        is no edge cap; the buffer is two line vertices per real
        edge."""
        key = self._mesh_key(obj)
        cached = self._wireframes.get(obj["id"])
        if cached is not None and cached[0] == key:
            return cached[1]
        if cached is not None:
            self._destroy_wireframe(cached[1])
        points, edges = meshedit_mod.wireframe_edges(
            self._geometry_for(obj))
        entry = None
        if edges:
            verts = []
            for a, b in edges:
                verts += [*points[a], *WIREFRAME_COLOR,
                          *points[b], *WIREFRAME_COLOR]
            entry = _line_vao(self._gl, verts)
        self._wireframes[obj["id"]] = (key, entry)
        return entry

    # -- textures whole (TX2) -------------------------------------------
    def _quality_level_now(self):
        """The ladder rung this paint is really on: 0 while an export
        override forces full quality, else the tuner's level."""
        return 0 if self._quality_override else self._quality_level

    def _cache_folder(self):
        """The disk texture cache's folder, or None when it is off:
        this viewport's own override first, then the environment or
        the user's cache folder (texture_cache.texture_cache_dir)."""
        return texture_cache_mod.texture_cache_dir(
            self._texture_cache_dir)

    def _hardware_anisotropy(self):
        """The card's own anisotropic-filtering maximum, asked once
        with a context current: the extension's measured ceiling
        where the context names the extension, an honest 1.0 (none)
        where it does not. None before there is a context to ask, so
        an early stats call never caches a guess as the hardware."""
        if self._gl_max_anisotropy is not None:
            return self._gl_max_anisotropy
        context = self.context()
        if self._gl is None or context is None:
            return None
        # The stats can be asked from the dialog, with no context
        # current — a GL query then answers 0, which must never be
        # cached as the hardware. Make this viewport's context
        # current for the one query when it is not already.
        made_current = False
        if QtGui.QOpenGLContext.currentContext() is not context:
            try:
                self.makeCurrent()
                made_current = True
            except Exception:
                return None
        value = 1.0
        try:
            if context.hasExtension(
                    b"GL_EXT_texture_filter_anisotropic") \
                    or context.hasExtension(
                        b"GL_ARB_texture_filter_anisotropic"):
                measured = float(self._gl.glGetFloatv(
                    GL_MAX_TEXTURE_MAX_ANISOTROPY))
                if measured >= 1.0:
                    value = measured
        except Exception:
            value = 1.0
        finally:
            if made_current:
                try:
                    self.doneCurrent()
                except Exception:
                    pass
        self._gl_max_anisotropy = value
        return value

    def _upload_texture(self, img, level):
        """One real texture onto the card (TX2): the full mipmap
        chain QOpenGLTexture generates from the image, trilinear
        minification, repeat wrapping, and the anisotropic filtering
        this quality rung asks for, clamped by the card's measured
        maximum. Returns (texture, anisotropy really set) — read
        back from the texture, so the stats say what the driver
        took, not what was asked for."""
        tex = QOpenGLTexture(img)
        tex.setMinificationFilter(QOpenGLTexture.LinearMipMapLinear)
        tex.setMagnificationFilter(QOpenGLTexture.Linear)
        tex.setWrapMode(QOpenGLTexture.Repeat)
        wanted = texture_cache_mod.anisotropy_for_quality(
            level, self._hardware_anisotropy())
        if wanted > 1.0:
            tex.setMaximumAnisotropy(wanted)
        return tex, float(tex.maximumAnisotropy())

    def _destroy_procedural_textures(self):
        """Destroy every baked style and generated detail pair.
        Caller must have the GL context current, as with
        _destroy_entry. Detail pairs are shared between colours, so
        each texture object is destroyed once."""
        seen = set()
        textures = [entry["texture"]
                    for entry in self._textures.values()]
        for detail in self._procedural_details.values():
            textures.append(detail["normal_texture"])
            textures.append(detail["roughness_texture"])
        for tex in textures:
            if tex is None or id(tex) in seen:
                continue
            seen.add(id(tex))
            try:
                tex.destroy()
            except Exception:
                pass
        self._textures = {}
        self._procedural_details = {}

    def _ensure_procedural(self, name, base_color, params=None,
                           layout=None):
        """The baked style entry for one material (TX2): colour,
        generated normal, and generated roughness, at the quality
        ladder's size, cached on the card and on disk.

        The card key includes the merged params (PO2): a knob change
        bakes a new texture instead of reusing the old one, and the
        key is built from the same merge the bake uses, so the two
        can never disagree. It also carries the brick bond (PO4 —
        the layout changes the baked tile for brick only) and the
        bake size, so each quality rung keeps its own copy and an
        export's 256 never evicts the draft view's 64. The detail
        pair is keyed without the colour and shared: oak's relief
        does not change with the stain on it.

        On disk the three images are separate cache files keyed by
        everything the bake read (the colour image by the colour
        too), so a style baked last launch — or the same style in a
        new colour, whose detail is already there — loads instead of
        baking. Anything missing bakes the style whole from one
        pattern grid and stores what was missing; a corrupt cache
        file reads as missing, and an unwritable cache is just a
        slower launch. The entry says where it came from
        ("hit", "partial", "miss", or "off") and what the bake cost
        when there was one."""
        merged = merged_params(name, params)
        bond = layout if layout_affects_bake(name) else None
        level = self._quality_level_now()
        size = procedural_size_for_quality(level)
        params_key = tuple(sorted(merged.items()))
        key = (name, base_color, params_key, bond, size)
        entry = self._textures.get(key)
        if entry is not None:
            return entry
        style = resolve_style(name)
        detail_key = (style, params_key, bond, size)
        detail = self._procedural_details.get(detail_key)
        folder = self._cache_folder()
        wanted = ["color"] if detail is not None \
            else ["color", "normal", "roughness"]
        # The detail keys carry the style's detail profile too, so
        # retuning the relief in a later version orphans the old
        # bakes instead of serving them stale.
        disk_keys = {
            kind: texture_cache_mod.cache_key(
                ["procedural", kind, style, merged, bond, size]
                + ([base_color] if kind == "color"
                   else [list(detail_profile(style))]))
            for kind in wanted}
        images = {}
        hits = 0
        for kind in wanted:
            cached = texture_cache_mod.read_cached_image(
                folder, disk_keys[kind])
            if cached is not None and cached[0].width() == size \
                    and cached[0].height() == size:
                images[kind] = cached[0]
                hits += 1
        bake_seconds = 0.0
        grid = detail.get("_grid") if detail is not None else None
        if len(images) < len(wanted):
            started = time.perf_counter()
            if grid is None:
                grid = pattern_grid(name, size, params=merged,
                                    layout=bond)
            missing = [kind for kind in wanted if kind not in images]
            baked = build_procedural_qimages(
                name, hex_to_rgb(base_color), size=size,
                params=merged, layout=bond, grid=grid, kinds=missing)
            bake_seconds = time.perf_counter() - started
            for kind in missing:
                images[kind] = baked[kind]
                texture_cache_mod.write_cached_image(
                    folder, disk_keys[kind], baked[kind])
        if folder is None:
            disk_cache = "off"
        elif hits == len(wanted):
            disk_cache = "hit"
        elif hits:
            disk_cache = "partial"
        else:
            disk_cache = "miss"
        if detail is None:
            normal, anisotropy = self._upload_texture(
                images["normal"], level)
            roughness, _same = self._upload_texture(
                images["roughness"], level)
            detail = {
                "normal_texture": normal,
                "roughness_texture": roughness,
                "bytes": 2 * texture_cache_mod.gpu_texture_bytes(
                    size, size),
                "size": size,
                "mip_levels": int(normal.mipLevels()),
                "anisotropy": anisotropy,
                # The scene's one pattern grid for this style, when a
                # bake ran: the next colour of the style multiplies
                # it instead of running the pattern again. Dropped
                # with the detail pair on a scene change.
                "_grid": grid,
            }
            self._procedural_details[detail_key] = detail
        elif grid is not None:
            detail["_grid"] = grid
        tex, anisotropy = self._upload_texture(images["color"], level)
        color_bytes = texture_cache_mod.gpu_texture_bytes(size, size)
        entry = {
            "texture": tex,
            "normal_texture": detail["normal_texture"],
            "roughness_texture": detail["roughness_texture"],
            "detail": detail,
            "bytes": color_bytes,
            "color_bytes": color_bytes,
            "detail_bytes": detail["bytes"],
            "size": size,
            "mip_levels": int(tex.mipLevels()),
            "mipmaps": True,
            "anisotropy": anisotropy,
            "disk_cache": disk_cache,
            "bake_seconds": bake_seconds,
        }
        self._textures[key] = entry
        return entry

    def _ensure_texture(self, name, base_color, params=None, layout=None):
        """The style's colour texture alone — _ensure_procedural is
        the whole entry, detail included."""
        return self._ensure_procedural(
            name, base_color, params, layout)["texture"]

    # -- image maps (TX) -------------------------------------------------
    def map_warnings(self):
        """Plain-words warnings from the last shaded draw: a missing
        or unreadable image, an image past the graphics card's own
        size limit, a very large upload. Empty when every map loaded
        clean. The window shows these; nothing here refuses to draw."""
        return list(self._map_warnings)

    def _distinct_map_entries(self):
        """The uploaded image-map entries once each: the path cache
        aliases one entry under every path and role its picture
        serves, and the card holds it once."""
        seen = {}
        for entry in self._map_textures.values():
            seen[id(entry)] = entry
        return list(seen.values())

    def map_memory_bytes(self):
        """Measured graphics memory the uploaded image maps hold right
        now: every distinct cached upload with its whole mipmap
        chain (TX2 — each quality bucket counted, because each is
        really on the card; one picture under two paths counted
        once, because it is there once), plus the shared checker
        when it exists. Not file sizes — a small PNG can decode to a
        huge image, and this is the number that matters."""
        total = sum(entry["bytes"]
                    for entry in self._distinct_map_entries())
        if self._map_placeholder is not None:
            total += texture_cache_mod.gpu_texture_bytes(
                64, 64, mipmaps=False)
        return total

    def texture_cache_stats(self):
        """The measured texture cost, whole (TX2): what the card
        holds (image maps, procedural styles with their generated
        detail, mipmaps in every number), what the disk cache holds
        and where, and the filtering really in force. The Image maps
        dialog shows this in plain words; nothing here is a cap or a
        budget, only the measured size of what the user has."""
        folder = self._cache_folder()
        disk = texture_cache_mod.cache_stats(folder)
        image_bytes = self.map_memory_bytes()
        procedural_bytes = (
            sum(entry["color_bytes"] for entry in self._textures.values())
            + sum(detail["bytes"]
                  for detail in self._procedural_details.values()))
        hardware = self._hardware_anisotropy()
        return {
            "cache_dir": disk["cache_dir"],
            "disk_files": disk["disk_files"],
            "disk_bytes": disk["disk_bytes"],
            "gpu_bytes": image_bytes + procedural_bytes,
            "image_gpu_bytes": image_bytes,
            "procedural_gpu_bytes": procedural_bytes,
            "image_textures": sum(
                1 for entry in self._distinct_map_entries()
                if entry["problem"] is None),
            "procedural_textures": len(self._textures),
            "procedural_detail_sets": len(self._procedural_details),
            "mipmaps": True,
            "anisotropy_max": hardware,
            "anisotropy": (
                texture_cache_mod.anisotropy_for_quality(
                    self._quality_level_now(), hardware)
                if hardware is not None else None),
        }

    def clear_texture_cache(self):
        """Delete the disk cache's own files and return what went
        ({"removed_files", "removed_bytes", "cache_dir"}). The
        card copies stay — the scene on screen does not flicker or
        rebake — and the user's original images were never in the
        cache. Copies are made again as they are needed."""
        folder = self._cache_folder()
        removed = texture_cache_mod.clear_cache(folder)
        removed["cache_dir"] = folder
        return removed

    def _destroy_map_textures(self):
        """Destroy every uploaded image map and the checker. Caller
        must have the GL context current, as with _destroy_entry.
        Entries can share the checker, and one entry can sit under
        several paths, so each texture object is destroyed once."""
        seen = set()
        textures = [entry["texture"]
                    for entry in self._map_textures.values()]
        textures.append(self._map_placeholder)
        for tex in textures:
            if tex is None or id(tex) in seen:
                continue
            seen.add(id(tex))
            try:
                tex.destroy()
            except Exception:
                pass
        self._map_textures = {}
        self._map_content = {}
        self._map_placeholder = None
        self._map_warnings = []

    def _map_checker(self):
        """The shared missing-image checker: magenta and black, the
        colours every 3D tool uses for "this texture is not there",
        because no real material looks like it by accident. It reads
        in every role — magenta/black albedo, a hard normal swing,
        rough against smooth, lit against cut away — so a broken data
        map is as visible as a broken colour one. Nearest filtering
        and no mipmaps, so the squares stay squares at any distance:
        the one texture TX2 deliberately leaves unfiltered."""
        if self._map_placeholder is not None:
            return self._map_placeholder
        img = QtGui.QImage(64, 64, QtGui.QImage.Format_RGBA8888)
        for y in range(64):
            for x in range(64):
                magenta = (x // 8 + y // 8) % 2 == 0
                img.setPixelColor(
                    x, y, QtGui.QColor(255, 0, 255, 255) if magenta
                    else QtGui.QColor(0, 0, 0, 255))
        tex = QOpenGLTexture(img, QOpenGLTexture.DontGenerateMipMaps)
        tex.setMinificationFilter(QOpenGLTexture.Nearest)
        tex.setMagnificationFilter(QOpenGLTexture.Nearest)
        tex.setWrapMode(QOpenGLTexture.Repeat)
        self._map_placeholder = tex
        return tex

    def _max_texture_size(self):
        """The graphics card's own largest texture, asked once. A
        driver that will not say gets 8192 — every OpenGL 3.3 card
        clears that, and guessing low only downscales an upload with
        a warning, never the file."""
        if self._gl_max_texture_size is None:
            size = 0
            try:
                size = int(self._gl.glGetIntegerv(GL_MAX_TEXTURE_SIZE))
            except Exception:
                size = 0
            self._gl_max_texture_size = size if size > 0 else 8192
        return self._gl_max_texture_size

    def _ensure_map_texture(self, role, stored_path):
        """The uploaded texture entry for one map. PNG and JPG load
        through QImage, whatever else Qt reads loads the same way,
        and a file Qt cannot read is a checker and a warning, never
        a crash.

        Identity, in the order a paint pays for it (TX2). Every paint
        stats the file: the stamp carries device, inode, size, and
        both nanosecond times, so an edit — even one that puts the
        modification time back at the same size, which still moves
        the change time — is a new stamp and reloads on the next
        paint, never a stale texture. Only a stamp the card has not
        seen reads the file, for its SHA-256: the content hash is
        what the card cache and the disk cache are really keyed by,
        so one picture in two folders or two roles uploads once,
        and an edited picture is a different cache file by
        construction. The role itself is not in any key — the
        uploaded bytes are the same and the shader decides colour
        against data — it only names the warnings.

        Level 0 (and every export, which forces it) uploads the
        original pixels. A lower quality rung uploads a downscaled
        copy — the file on disk is never touched, so the detail comes
        back the moment the quality does. The one hard limit is the
        hardware's own maximum texture size: past it the upload
        shrinks to fit and says so, because the card would refuse the
        texture outright. Nothing else caps or refuses: a huge map
        uploads huge, with a plain warning about its memory, mipmaps
        included in that number. The decoded, sized, flipped copy
        caches on disk by content hash, bucket, and hardware limit,
        so the next launch skips the decode; a corrupt cache file
        rebuilds, and an unwritable cache is just a slower launch."""
        resolved = image_maps_mod.resolve_map_path(stored_path,
                                                   self._base_path)
        try:
            stamp = texture_cache_mod.file_stamp(os.stat(resolved))
        except OSError:
            stamp = None
        level = self._quality_level_now()
        bucket = image_maps_mod.upload_scale_for_quality(level)
        key = (os.path.abspath(resolved), stamp, bucket)
        entry = self._map_textures.get(key)
        if entry is not None:
            return entry
        entry = {"texture": None, "bytes": 0, "problem": None,
                 "original_size": None, "upload_size": None,
                 "hardware_limited": False, "mip_levels": 0,
                 "mipmaps": False, "anisotropy": 1.0,
                 "content_hash": None, "disk_cache": None,
                 "disk_stored": False}
        if stamp is None:
            entry["problem"] = "missing"
            entry["texture"] = self._map_checker()
            self._map_textures[key] = entry
            return entry
        try:
            content = texture_cache_mod.sha256_file(resolved)
        except OSError:
            entry["problem"] = "unreadable"
            entry["texture"] = self._map_checker()
            self._map_textures[key] = entry
            return entry
        entry["content_hash"] = content
        limit = self._max_texture_size()
        content_key = (content, bucket, limit)
        shared = self._map_content.get(content_key)
        if shared is not None:
            self._map_textures[key] = shared
            return shared
        folder = self._cache_folder()
        disk_key = texture_cache_mod.cache_key(
            ["image", content, bucket, limit, "rgba8888-flipped"])
        cached = texture_cache_mod.read_cached_image(folder, disk_key)
        if cached is not None:
            img, meta = cached
            entry["original_size"] = meta["original_size"]
            entry["hardware_limited"] = meta["hardware_limited"]
            entry["disk_cache"] = "hit"
        else:
            img = QtGui.QImage(resolved)
            if img.isNull():
                entry["problem"] = "unreadable"
                entry["texture"] = self._map_checker()
                self._map_textures[key] = entry
                return entry
            img = img.convertToFormat(QtGui.QImage.Format_RGBA8888)
            width, height = img.width(), img.height()
            entry["original_size"] = (width, height)
            up_w = max(1, round(width * bucket))
            up_h = max(1, round(height * bucket))
            if up_w > limit or up_h > limit:
                factor = min(limit / up_w, limit / up_h)
                up_w = max(1, int(up_w * factor))
                up_h = max(1, int(up_h * factor))
                entry["hardware_limited"] = True
            if (up_w, up_h) != (width, height):
                img = img.scaled(up_w, up_h, QtCore.Qt.IgnoreAspectRatio,
                                 QtCore.Qt.SmoothTransformation)
            # QImage row 0 is the top of the picture; OpenGL v=0 is
            # the first row uploaded, and Reblend's UVs put v=0 at
            # the bottom of a face (geometry.py: a plane's -y edge, a
            # cylinder's low ring). Flipping here is what makes a
            # photograph stand the right way up. The procedural
            # textures never flip — a baked pattern has no up to get
            # wrong, and its detail follows its own rows.
            img = img.mirrored(False, True)
            entry["disk_cache"] = "miss" if folder is not None else "off"
            entry["disk_stored"] = texture_cache_mod.write_cached_image(
                folder, disk_key, img,
                original_size=entry["original_size"],
                hardware_limited=entry["hardware_limited"])
        tex, anisotropy = self._upload_texture(img, level)
        if not tex.isCreated():
            entry["problem"] = "unreadable"
            entry["texture"] = self._map_checker()
            self._map_textures[key] = entry
            return entry
        entry["texture"] = tex
        entry["upload_size"] = (img.width(), img.height())
        entry["bytes"] = texture_cache_mod.gpu_texture_bytes(
            img.width(), img.height())
        entry["mip_levels"] = int(tex.mipLevels())
        entry["mipmaps"] = True
        entry["anisotropy"] = anisotropy
        self._map_textures[key] = entry
        self._map_content[content_key] = entry
        return entry

    @staticmethod
    def _map_entry_warnings(role, stored_path, entry):
        """The plain words for one map entry, said for the role it is
        serving — one cached file can serve two roles, and each row
        the user set deserves its own sentence."""
        label = image_maps_mod.MAP_LABELS[role]
        if entry["problem"] == "missing":
            return [f"The {label} image is missing ({stored_path}), "
                    f"so a magenta checker stands in for it."]
        if entry["problem"] == "unreadable":
            return [f"The {label} image could not be read "
                    f"({stored_path}), so a magenta checker stands "
                    f"in for it."]
        warnings = []
        if entry["hardware_limited"]:
            ow, oh = entry["original_size"]
            uw, uh = entry["upload_size"]
            warnings.append(
                f"The {label} image is {ow}x{oh}, past what this "
                f"graphics card can hold in one texture, so "
                f"{uw}x{uh} was uploaded. The file itself is "
                f"unchanged.")
        if entry["bytes"] > image_maps_mod.LARGE_MAP_MEMORY_BYTES:
            warnings.append(
                f"The {label} image takes "
                f"{entry['bytes'] / (1024 * 1024):.0f} MB on the "
                f"graphics card. It is being used as it is; a smaller "
                f"image would leave more room.")
        return warnings

    def _bind_material_maps(self, gl, prog, mat, warnings):
        """Bind one material's image maps and set every map uniform,
        on every draw — uniforms persist across draws, so a mapped
        object after an unmapped one (or the reverse) must never
        inherit a flag. Returns the normalized maps dict, so the
        caller knows a base colour map is present. Leaves texture
        unit 0 active, where the procedural bind expects to land.
        The material is the possibly preview-merged dict, so a hover
        preview carrying maps previews them for real."""
        maps = image_maps_mod.normalize_maps(mat.get("maps"))
        transform = image_maps_mod.normalize_map_transform(
            mat.get("map_transform"))
        prog.setUniformValue("uMapOffset",
                             QtGui.QVector2D(*transform["offset"]))
        prog.setUniformValue("uMapScale",
                             QtGui.QVector2D(*transform["scale"]))
        _set_scalar(gl, prog, "uMapRotation",
                    math.radians(transform["rotation"]))
        _set_scalar(gl, prog, "uAlphaCutoff",
                    image_maps_mod.map_number(
                        mat.get("alpha_cutoff"),
                        image_maps_mod.DEFAULT_ALPHA_CUTOFF, 0.0, 1.0))
        _set_scalar(gl, prog, "uEmissiveStrength",
                    image_maps_mod.map_number(
                        mat.get("emissive_strength"),
                        image_maps_mod.DEFAULT_EMISSIVE_STRENGTH, 0.0))
        for role in image_maps_mod.MAP_ROLES:
            path = maps.get(role)
            if path is None:
                _set_scalar(gl, prog, MAP_FLAG_UNIFORMS[role], 0)
                continue
            entry = self._ensure_map_texture(role, path)
            gl.glActiveTexture(GL_TEXTURE0 + MAP_TEXTURE_UNITS[role])
            entry["texture"].bind()
            _set_scalar(gl, prog, MAP_FLAG_UNIFORMS[role], 1)
            for warning in self._map_entry_warnings(role, path, entry):
                if warning not in warnings:
                    warnings.append(warning)
        gl.glActiveTexture(GL_TEXTURE0)
        return maps

    def span(self):
        # Geometry only (C3): a distant sun or spot must not grow
        # the grid, camera distance, or far plane.
        objects = self._geometry_objects()
        if not objects:
            return 200.0
        span = 0.0
        for obj in objects:
            mn, mx = self._object_bounds(obj)
            size = max(mx[i] - mn[i] for i in range(3))
            span = max(span, size)
            pos = obj.get("position", [0, 0, 0])
            span = max(span, math.sqrt(sum(v * v for v in pos)) + size)
        return max(span, 50.0)

    def frame(self):
        # The target is the geometry's centre (C3), exactly the old
        # average with light objects left out of both sums and the
        # count, so migrating lights into objects moves no camera.
        objects = self._geometry_objects()
        if objects:
            self.target = tuple(
                sum(o.get("position", [0, 0, 0])[i] for o in objects)
                / len(objects) for i in range(3))
        else:
            self.target = (0.0, 0.0, 0.0)
        self.distance = self.span() * 1.6
        self.azimuth = -126.0
        self.elevation = 29.0
        self.update()

    # -- camera math -----------------------------------------------------
    def camera_position(self):
        az, el = math.radians(self.azimuth), math.radians(self.elevation)
        d = self.distance
        return (self.target[0] + d * math.cos(el) * math.cos(az),
                self.target[1] + d * math.cos(el) * math.sin(az),
                self.target[2] + d * math.sin(el))

    def set_camera_position(self, position, look_at):
        self.target = (float(look_at[0]), float(look_at[1]), float(look_at[2]))
        dx = float(position[0]) - self.target[0]
        dy = float(position[1]) - self.target[1]
        dz = float(position[2]) - self.target[2]
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist < 1e-6:
            return
        self.distance = dist
        self.elevation = math.degrees(math.asin(max(-1.0, min(1.0, dz / dist))))
        self.azimuth = math.degrees(math.atan2(dy, dx))
        self.update()

    def current_camera(self, name):
        eye = self.camera_position()
        return {"name": name,
                "position": [round(v, 2) for v in eye],
                "look_at": [round(v, 2) for v in self.target]}

    def _view_dir(self):
        eye = self.camera_position()
        dx = self.target[0] - eye[0]
        dy = self.target[1] - eye[1]
        dz = self.target[2] - eye[2]
        length = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
        return (dx / length, dy / length, dz / length)

    def _pan(self, dx_pixels, dy_pixels):
        vx, vy, vz = self._view_dir()
        rx, ry = vy, -vx
        rlen = math.sqrt(rx * rx + ry * ry) or 1.0
        rx, ry = rx / rlen, ry / rlen
        ux, uy, uz = ry * vz, -rx * vz, rx * vy - ry * vx
        ulen = math.sqrt(ux * ux + uy * uy + uz * uz) or 1.0
        ux, uy, uz = ux / ulen, uy / ulen, uz / ulen
        scale = self.distance * 0.0012
        self.target = (self.target[0] - rx * dx_pixels * scale
                       + ux * dy_pixels * scale,
                       self.target[1] - ry * dx_pixels * scale
                       + uy * dy_pixels * scale,
                       self.target[2] + uz * dy_pixels * scale)
        self.update()

    # -- GL --------------------------------------------------------------
    def initializeGL(self):
        gl = QOpenGLFunctions_3_3_Core()
        if not gl.initializeOpenGLFunctions():
            self._shader_error = (
                "This computer's graphics driver did not provide "
                "OpenGL 3.3, which Reblend needs to draw. Check for a "
                "graphics driver update.")
            QtCore.QTimer.singleShot(0, self._show_shader_error)
            return
        self._gl = gl
        gl.glEnable(GL_DEPTH_TEST)
        gl.glEnable(GL_PROGRAM_POINT_SIZE)
        gl.glClearColor(0.09, 0.09, 0.10, 1.0)
        # SH2: allocate/verify comparison texture before choosing
        # sampler type. A binding that exists but does not stick
        # falls back for real, instead of compiling a shadow
        # sampler over an ordinary depth texture.
        self._build_shadow_map()
        if self._shadow_filter == "hardware" \
                and self._shadow_comparison_failed:
            self._shadow_filter = "poisson"
            self._shadow_filter_reason = (
                "QOpenGLTexture comparison mode did not stick "
                "on the allocated depth texture")
            self._build_shadow_map()
        try:
            self._programs = shader_mod.compile_all(self._shadow_filter)
            self._pbr_programs = {3: self._programs["pbr_lite"]}
        except shader_mod.ShaderError as exc:
            self._shader_error = str(exc)
            QtCore.QTimer.singleShot(0, self._show_shader_error)
            return
        self._build_selection_vao()

    def _show_shader_error(self):
        """Plain error dialog, once per failure, when the renderer
        could not start or a light count could not compile (C3).
        Deferred so it never pops during initializeGL or a paint."""
        if self._shader_error is None or self._shader_error_shown:
            return
        self._shader_error_shown = True
        opening = ("Reblend could not draw this scene's lights:\n\n"
                   if self._light_shader_error_count is not None
                   else "Reblend could not start its 3D renderer:\n\n")
        QtWidgets.QMessageBox.critical(
            self, "Graphics error", opening + self._shader_error)

    def resizeGL(self, width, height):
        if self._gl is not None:
            self._gl.glViewport(0, 0, max(1, width), max(1, height))

    def _matrices(self):
        width, height = max(1, self.width()), max(1, self.height())
        eye = self.camera_position()
        proj = QtGui.QMatrix4x4()
        proj.perspective(45.0, width / height,
                         max(0.1, self.distance / 100.0),
                         self.distance * 20.0 + self.span() * 10.0)
        view = QtGui.QMatrix4x4()
        view.lookAt(QtGui.QVector3D(*eye),
                    QtGui.QVector3D(*self.target),
                    QtGui.QVector3D(0.0, 0.0, 1.0))
        return proj, view

    def paintGL(self):
        gl = self._gl
        if gl is None or (self._shader_error is not None
                          and self._light_shader_error_count is None):
            return
        # A C3 light-count failure is not a dead renderer: the grid,
        # icons, and modelling modes still paint, and a changed
        # visible count gets its own compile attempt in the shaded
        # pass. Only an init failure stops the paint outright.
        # Frame stats (UI10): one perf_counter pair around the paint
        # — the measurement itself costs nothing measurable. The
        # shaded light count rides along so light_cost_info() can
        # name what its last measured frame actually contained.
        light_count = (len(self._visible_light_objects())
                       if self._scene
                       and self._effective_shading_mode() == "shaded"
                       else None)
        start = time.perf_counter()
        try:
            self._paint_scene(gl)
        finally:
            self._record_frame(start, light_count)

    def _paint_scene(self, gl):
        # Test hook (UI11): a slow scene, simulated.
        if self._paint_delay:
            time.sleep(self._paint_delay)
        # Base GL state (F-FIRE): Qt hands paintGL a context with
        # blending ENABLED — its own compositing uses it and never
        # turns it off — and the particle pass used to leave the
        # additive blend func behind, so from the next frame on the
        # opaque passes added instead of replacing and the whole
        # viewport ghosted (brighter, blown white, see-through).
        # Every frame re-asserts its own base state here, so no
        # frame depends on what Qt or a previous frame left.
        gl.glDisable(GL_BLEND)
        gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        gl.glDepthMask(True)
        gl.glEnable(GL_DEPTH_TEST)
        # The effective quality may have changed since the last
        # paint (a tuner step, or an export override): the shadow
        # map is rebuilt lazily here, where the context is current.
        shadow_size, scale = self._effective_quality()
        if shadow_size != self._shadow_size:
            self._rebuild_shadow_map(shadow_size)
        # The target this paint draws into: the widget's own FBO at
        # full scale, the scaled FBO below it (only when the blit
        # program is available — without it there is no way to get
        # the scaled image onto the widget, so the paint stays full
        # size instead of showing a stale frame).
        fbo = None
        capture = self._transparent_capture_fbo
        if capture is None and scale < 1.0 \
                and self._ensure_blit_program() is not None:
            fbo = self._ensure_scale_fbo(scale)
        if capture is not None:
            # C4: a transparent PNG has its own RGBA target at the
            # viewport's full size. The caller holds full_quality(),
            # so this is Shaded level 0 whatever the editor shows.
            self._target_fbo = capture.handle()
            self._target_size = (max(1, self.width()),
                                 max(1, self.height()))
            gl.glBindFramebuffer(GL_FRAMEBUFFER, capture.handle())
            gl.glViewport(0, 0, *self._target_size)
        elif fbo is not None:
            self._target_fbo = fbo.handle()
            self._target_size = self._scale_fbo_size
            gl.glBindFramebuffer(GL_FRAMEBUFFER, fbo.handle())
            gl.glViewport(0, 0, *self._scale_fbo_size)
        else:
            self._target_fbo = self.defaultFramebufferObject()
            self._target_size = (max(1, self.width()),
                                 max(1, self.height()))
        # Shadow pass first (T5): the scene from the shadow light into
        # the depth map, only when C5's depth-input signature is
        # dirty. A static shaded scene therefore re-renders it zero
        # times per frame. The modelling modes (SHD) read no shadow map,
        # so they skip the pass outright; that is most of why they
        # are fast on a heavy scene.
        light_space = None
        if self._scene and self._shadow_fbo is not None \
                and self._effective_shading_mode() == "shaded":
            # None with no visible designated shadow light (C3):
            # no map is rendered and the shaded pass is unshadowed.
            light_space = self._light_space_matrix()
            if light_space is not None:
                self._render_shadow_map_if_dirty(gl, light_space)
            else:
                self._shadow_cache_key = None
        # Clear colour is frame state too: transparent black for a
        # C4 capture, the editor background for every other paint,
        # re-asserted here so a capture can never leak into the
        # next interactive frame.
        if capture is not None:
            gl.glClearColor(0.0, 0.0, 0.0, 0.0)
        else:
            gl.glClearColor(0.09, 0.09, 0.10, 1.0)
        gl.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        proj, view = self._matrices()
        if capture is None:
            self._draw_grid(gl, proj, view)
        if self._scene:
            self._draw_objects(gl, proj, view, light_space)
            # Contact shadows (AO) over the shaded objects, under
            # everything transparent or editorial: they are scene
            # shading, so clean captures keep them and the grid
            # (drawn before the objects) never receives them.
            if self._effective_shading_mode() == "shaded":
                self._draw_contact_shadows(gl, proj, view)
            # Particles (T17) draw after the opaque objects and
            # before the selection box and gizmo: they are transparent
            # scene content, so they need the depth buffer filled and
            # must not write to it themselves.
            self._draw_particles(gl, proj, view)
            if capture is not None:
                # Scene content only: no light icon, selection,
                # edit overlay, gizmo, or pack overlay can leave
                # editor pixels in a transparent background.
                return
            # Light icons (C3) over the scene, under the selected
            # object's gizmo; the method itself refuses suppressed
            # and full-quality clean renders.
            self._draw_light_icons(gl, proj, view)
            if self.selected_id:
                if self._edit_object_id is None:
                    self._draw_selection(gl, proj, view)
                else:
                    self._draw_edit_overlay(gl, proj, view)
                if not self._gizmo_suppressed:
                    self._draw_gizmo(gl, proj, view)
            # PKL: pack overlays draw last, over the scene, in
            # the same pass (§5.2). Each callback guards itself;
            # a failing overlay is reported once and removed by
            # the pack manager, never by the draw loop.
            for callback in list(self._overlay_callbacks):
                callback(gl, proj, view)
        if fbo is not None:
            self._blit_to_widget(gl, fbo)

    def grab_transparent_framebuffer(self):
        """The shaded scene alone as a straight-alpha QImage (C4).

        The widget's own framebuffer is not promised an alpha
        channel, and asking for one could move every opaque pixel
        path, so a transparent PNG paints into a fresh RGBA8
        framebuffer with depth and the viewport's four samples.
        The caller holds full_quality(): Shaded, level 0, the real
        shadow map and textures. _paint_scene skips the grid and
        every editor overlay while this target is set. Alpha
        cutouts discard before colour or depth is written, so a
        hole is a real hole; particle blending and multisample
        edges arrive premultiplied and are unpremultiplied here.
        A framebuffer the card refuses is a null image, which the
        window reports in plain words instead of saving an opaque
        picture under a transparent name.
        """
        gl = self._gl
        if gl is None or (self._shader_error is not None
                          and self._light_shader_error_count is None):
            return QtGui.QImage()
        self.makeCurrent()
        fbo = None
        try:
            fmt = QOpenGLFramebufferObjectFormat()
            fmt.setAttachment(
                QOpenGLFramebufferObject.CombinedDepthStencil)
            fmt.setInternalTextureFormat(GL_RGBA8)
            fmt.setSamples(4)
            fbo = QOpenGLFramebufferObject(
                QtCore.QSize(max(1, self.width()),
                             max(1, self.height())), fmt)
            if not fbo.isValid():
                return QtGui.QImage()
            self._transparent_capture_fbo = fbo
            try:
                self._paint_scene(gl)
            finally:
                self._transparent_capture_fbo = None
                gl.glBindFramebuffer(
                    GL_FRAMEBUFFER, self.defaultFramebufferObject())
                gl.glViewport(0, 0, max(1, self.width()),
                              max(1, self.height()))
                gl.glClearColor(0.09, 0.09, 0.10, 1.0)
            image = fbo.toImage()
        finally:
            self.doneCurrent()
        if image.isNull():
            return image
        if image.format() in (
                QtGui.QImage.Format_ARGB32_Premultiplied,
                QtGui.QImage.Format_RGBA8888_Premultiplied):
            return image.convertToFormat(QtGui.QImage.Format_RGBA8888)
        image = image.convertToFormat(QtGui.QImage.Format_RGBA8888)
        # Qt labelled the readback straight, but the framebuffer
        # composite is premultiplied (see above). Only partial
        # pixels need work; empty pixels stay exactly 0,0,0,0 and
        # opaque scene pixels keep every byte.
        bits = image.bits()
        stride = image.bytesPerLine()
        for y in range(image.height()):
            row = y * stride
            for x in range(image.width()):
                i = row + x * 4
                alpha = bits[i + 3]
                if 0 < alpha < 255:
                    bits[i] = min(255, round(bits[i] * 255 / alpha))
                    bits[i + 1] = min(
                        255, round(bits[i + 1] * 255 / alpha))
                    bits[i + 2] = min(
                        255, round(bits[i + 2] * 255 / alpha))
        return image

    def add_overlay_callback(self, callback):
        """PKL: register a pack overlay draw callback."""
        if callback not in self._overlay_callbacks:
            self._overlay_callbacks.append(callback)

    def remove_overlay_callback(self, callback):
        """PKL: drop a pack overlay draw callback."""
        if callback in self._overlay_callbacks:
            self._overlay_callbacks.remove(callback)

    # -- frame stats (UI10) + self-tuning quality (UI11) -------------
    def frame_stats(self):
        """(fps, ms_per_frame, samples): the rolling average paint
        cost over the last FRAME_STATS_WINDOW paints, as the frame
        rate the viewport can sustain. (None, None, n) while fewer
        than FRAME_STATS_MIN_SAMPLES paints are measured — the
        readout shows nothing until the average means something."""
        n = len(self._frame_times)
        if n < FRAME_STATS_MIN_SAMPLES:
            return None, None, n
        avg_ms = sum(self._frame_times) / n
        if avg_ms <= 0:
            return None, avg_ms, n
        return 1000.0 / avg_ms, avg_ms, n

    def light_cost_info(self):
        """Measured light cost for the window (C3), as a plain dict:

        ``count`` is the visible lights right now;
        ``last_frame_ms`` and ``measured_count`` describe the last
        shaded paint frame stats accepted (both None before one);
        ``frame_budget_ms`` is the existing 24 fps budget;
        ``shader_error`` is the current plain shader error, if any;
        and ``warning`` is a plain sentence only when that measured
        frame had this same nonzero count and really took longer
        than the budget. There is no count threshold, cap, or
        refusal: many fast lights warn about nothing, and a heavy
        frame is reported as a measurement, not blamed on a number
        Reblend picked."""
        count = len(self._visible_light_objects())
        warning = None
        if count and self._last_light_frame_count == count \
                and self._last_light_frame_ms is not None \
                and self._last_light_frame_ms > FRAME_BUDGET_MS:
            noun = "light" if count == 1 else "lights"
            warning = (
                f"{count} {noun} on; the last shaded frame took "
                f"{self._last_light_frame_ms:.1f} ms, over the "
                f"{FRAME_BUDGET_MS:.1f} ms 24 fps budget. Every "
                "light is still being drawn.")
        return {"count": count,
                "last_frame_ms": self._last_light_frame_ms,
                "measured_count": self._last_light_frame_count,
                "frame_budget_ms": FRAME_BUDGET_MS,
                "warning": warning,
                "shader_error": self._shader_error}

    # -- shading modes (SHD) ---------------------------------------------
    @property
    def shading_mode(self):
        """The viewport shading mode: "wireframe", "solid",
        "shaded", or "matcap". Session view state — it is never
        written into the scene and never remembered across
        launches, so every launch starts Shaded."""
        return self._shading_mode

    def set_shading_mode(self, mode):
        """Switch the viewport shading mode and repaint. View state
        only: no scene change, no undo step, no unsaved mark — the
        window's picker and Z shortcut land here."""
        if mode not in SHADING_MODES:
            raise ValueError(
                "unknown shading mode %r (expected one of %s)"
                % (mode, ", ".join(SHADING_MODES)))
        self._shading_mode = mode
        self.update()

    def _effective_shading_mode(self):
        # An export override (full_quality) is full Shaded quality,
        # whatever the viewport is showing: a render is the scene,
        # not the modelling view of it.
        return "shaded" if self._quality_override else self._shading_mode

    @property
    def quality_mode(self):
        """The quality mode: "auto", "final", "balanced" or "draft"
        (R2: the wheel's Depth page sets it; the window persists it
        in QSettings)."""
        return self._quality_mode

    def set_quality_mode(self, mode):
        """Pin the ladder to a fixed level ("final", "balanced",
        "draft") or hand it back to the tuner ("auto"). A pinned
        mode takes effect at once and the tuner steps aside until
        the mode returns to "auto"."""
        if mode not in QUALITY_MODES:
            raise ValueError(
                "unknown quality mode %r (expected one of %s)"
                % (mode, ", ".join(QUALITY_MODES)))
        self._quality_mode = mode
        if mode == "auto":
            self._quality_pinned = None
            return
        self._quality_pinned = QUALITY_MODE_LEVELS[mode]
        self._set_quality_level(self._quality_pinned)

    def quality_info(self):
        """(level, shadow_size, render_scale) for the effective
        quality right now — level 0 while an export override is
        active. Tests and the verify script read this; the wheel's
        Depth page shows the mode (R2)."""
        shadow_size, scale = self._effective_quality()
        level = 0 if self._quality_override else self._quality_level
        return level, shadow_size, scale

    @property
    def quality_level(self):
        """The viewport's own ladder level (SH5), 0..5. This is
        not quality_info()'s effective level: a full_quality()
        export override renders at 0 without moving the
        viewport, so this stays where the editor really sits
        through the whole export and after it."""
        return self._quality_level

    def quality_label(self):
        """The plain info-row words for the viewport's current
        ladder level (SH5)."""
        return QUALITY_LEVEL_LABELS[self._quality_level]

    def shadow_filter_info(self):
        """(filter, reason): hardware PCF or Poisson fallback."""
        return self._shadow_filter, self._shadow_filter_reason

    def _effective_quality(self):
        if self._quality_override:
            return QUALITY_LEVELS[0]
        return QUALITY_LEVELS[self._quality_level]

    def _record_frame(self, start, light_count=None):
        now = time.perf_counter()
        if self._skip_next_frame_time:
            self._skip_next_frame_time = False
            self._last_paint_end = now
            return
        # Sustained load is measured by IDLE time: how long the
        # app sat between the previous paint finishing and this
        # one starting. A slow paint does not count against
        # itself (see TUNER_CONTINUOUS_GAP_MS).
        continuous = (self._last_paint_end is not None
                      and (start - self._last_paint_end) * 1000.0
                      <= TUNER_CONTINUOUS_GAP_MS)
        self._last_paint_end = now
        cost_ms = (now - start) * 1000.0
        if light_count is not None \
                and self._light_shader_error_count != light_count:
            # Before _record_frame_time emits, so a window listening
            # for frame stats reads this paint in light_cost_info().
            # A failed light compile drew no shaded objects, so its
            # time is not a light measurement.
            self._last_light_frame_ms = cost_ms
            self._last_light_frame_count = light_count
        self._record_frame_time(cost_ms, continuous)

    def _record_frame_time(self, cost_ms, continuous):
        """Feed one measured paint cost (ms) into the rolling
        average and the tuner. Split from _record_frame so tests
        can drive the tuner with synthetic costs instead of real
        paints; continuous says whether this paint arrived close
        after the previous one (sustained load) or on its own."""
        self._frame_times.append(cost_ms)
        if self._quality_override == 0:
            self._tuner_step(continuous)
        self.frame_stats_changed.emit()

    def _tuner_step(self, continuous):
        if self._quality_pinned is not None:
            # A pinned mode owns the level; the tuner steps aside.
            return
        if not continuous:
            # An isolated paint is not sustained load: it breaks
            # both streaks, so a single slow paint (an orbit, a
            # grab) can never step the quality down.
            self._tuner_slow = 0
            self._tuner_fast = 0
            return
        if self._tuner_settle > 0:
            self._tuner_settle -= 1
            return
        _fps, avg_ms, _n = self.frame_stats()
        if avg_ms is None:
            return
        if avg_ms > FRAME_BUDGET_MS:
            self._tuner_slow += 1
            self._tuner_fast = 0
            if (self._tuner_slow >= TUNER_DOWN_FRAMES
                    and self._quality_level < len(QUALITY_LEVELS) - 1):
                self._set_quality_level(self._quality_level + 1)
        elif avg_ms < FRAME_FAST_MS:
            self._tuner_fast += 1
            self._tuner_slow = 0
            if (self._tuner_fast >= TUNER_UP_FRAMES
                    and self._quality_level > 0):
                self._set_quality_level(self._quality_level - 1)
        else:
            # Between the thresholds: hold. Neither streak grows,
            # so a scene hovering near the budget never flickers.
            self._tuner_slow = 0
            self._tuner_fast = 0

    def _set_quality_level(self, level):
        level = max(0, min(len(QUALITY_LEVELS) - 1, level))
        if level == self._quality_level:
            return
        self._quality_level = level
        self._tuner_slow = 0
        self._tuner_fast = 0
        self._tuner_settle = TUNER_SETTLE_FRAMES
        # SH5: the label moves with the level itself, in this
        # same call — a tuner step is visible within the frame
        # that caused it, not on some later repaint.
        self.quality_level_changed.emit()
        # The shadow map + scaled FBO change lazily on the next
        # paint, where the GL context is current; this just asks
        # for that paint.
        self.update()

    @contextlib.contextmanager
    def full_quality(self):
        """Force full quality (level 0) for the duration: exports
        render at full quality even when the tuner has stepped
        down. SHD: the override forces the Shaded mode too (see
        _effective_shading_mode), so a wireframe, solid, or matcap
        viewport still exports the full material render; the
        viewport's own mode is untouched and returns with the next
        interactive paint. Re-entrant — nested uses share one
        override, so an export loop and its per-frame grab can both
        hold it. The
        tuner does not count paints while the override is active
        (an export is a batch render, not interactive load), and
        its streaks restart when the override lifts."""
        self._quality_override += 1
        if self._quality_override == 1:
            self._tuner_slow = 0
            self._tuner_fast = 0
            self.update()
        try:
            yield
        finally:
            self._quality_override -= 1
            if self._quality_override == 0:
                self._tuner_slow = 0
                self._tuner_fast = 0
                self._tuner_settle = TUNER_SETTLE_FRAMES
                self.update()

    @classmethod
    def _light_position(cls, sampled):
        values = sampled.get("position")
        if not isinstance(values, (list, tuple)):
            values = []
        return tuple(cls._light_number(
            values[i] if i < len(values) else 0.0, 0.0)
            for i in range(3))

    def _ensure_pbr_program(self, light_count):
        """The cached PBR program for exactly this many visible
        lights (C3), compiling it once when the count first
        appears. Exact counts keep the migrated three on the launch
        program and make the shader arrays the scene's real size;
        the cache means adding and removing a light does not
        recompile a count already seen. There is no cap: a card
        that cannot compile, link, or expose every light uniform
        sets the plain _shader_error state (and shows it once) and
        returns None, rather than drawing a trimmed scene. That
        one failed count is remembered so paints do not hammer the
        driver; any other count is tried for real, and a success
        clears the error."""
        prog = self._pbr_programs.get(light_count)
        if prog is None and self._light_shader_error_count == light_count:
            return None
        if prog is None:
            try:
                prog = shader_mod.compile_pbr_lite(
                    light_count, self._shadow_filter)
                if light_count:
                    names = ["uShadowLightIndex"]
                    for i in range(light_count):
                        names += [f"uLightPos[{i}]",
                                  f"uLightColor[{i}]",
                                  f"uLightDirection[{i}]",
                                  f"uLightType[{i}]",
                                  f"uLightParams[{i}]"]
                    missing = [name for name in names
                               if prog.uniformLocation(name) < 0]
                    if missing:
                        raise shader_mod.ShaderError(
                            "the graphics driver linked the shader "
                            f"without {missing[0]}"
                            + (f" and {len(missing) - 1} more light "
                               "uniforms" if len(missing) > 1 else "")
                            + ", so not every light could be sent "
                              "to the card")
            except shader_mod.ShaderError as exc:
                self._shader_error = (
                    "This graphics card could not build the shaded "
                    f"renderer for {light_count} visible lights. No "
                    "lights were dropped or changed. Delete "
                    "a light to try another count, or keep working "
                    "in a modelling mode.\n\n"
                    f"Driver said: {exc}")
                self._light_shader_error_count = light_count
                self._shader_error_shown = False
                QtCore.QTimer.singleShot(0, self._show_shader_error)
                return None
            self._pbr_programs[light_count] = prog
        if self._light_shader_error_count is not None:
            self._light_shader_error_count = None
            self._shader_error = None
            self._shader_error_shown = False
        self._programs["pbr_lite"] = prog
        return prog

    def _light_uniforms(self, prog, lights=None):
        """Set ambient and every visible light on a count-matched
        PBR program (C3). Ambient is the sole scene ``lights``
        entry, read with the old fallback and multiplication.
        Direct lights upload in scene order from their sampled
        transforms, one array element at a time -- PySide6 array
        uploads are not trusted here -- and scalar values go
        through the raw _set_scalar calls. The designated shadow
        light's index is -1 when none is visible. A migrated point
        therefore gets its old position, colour times intensity,
        falloff 0, and radius 0 in its old scene place."""
        if lights is None:
            lights = self._visible_light_objects()
        ambient = (0.35, 0.35, 0.35)
        entries = (self._scene or {}).get("lights", [])
        for entry in entries if isinstance(entries, list) else []:
            if isinstance(entry, dict) \
                    and entry.get("kind") == "ambient":
                r, g, b = hex_to_rgb(entry.get("color", "#ffffff"))
                inten = self._light_number(
                    entry.get("intensity", 0.35), 0.35)
                ambient = (r * inten, g * inten, b * inten)
        prog.setUniformValue("uAmbient", QtGui.QVector3D(*ambient))
        eye = self.camera_position()
        prog.setUniformValue("uViewPos", QtGui.QVector3D(*eye))
        shadow = self._shadow_light(lights)
        shadow_index = next(
            (i for i, obj in enumerate(lights)
             if shadow is not None and obj.get("id") == shadow.get("id")),
            -1)
        _set_scalar(self._gl, prog, "uShadowLightIndex", shadow_index)
        _set_scalar(self._gl, prog, "uShadowBias",
                    self._light_number(
                        self._light_data(shadow).get("shadow_bias", 1.0),
                        1.0, 0.0) if shadow is not None else 1.0)
        for i, obj in enumerate(lights):
            sampled = self._sampled_light(obj)
            data = self._light_data(obj)
            r, g, b = hex_to_rgb(data.get("color", "#ffffff"))
            inten = self._light_number(data.get("intensity", 0.8), 0.8)
            angle = self._light_number(
                data.get("spot_angle", 45.0), 45.0, 0.0, 180.0)
            blend = self._light_number(
                data.get("spot_blend", 0.25), 0.25, 0.0, 1.0)
            outer = math.radians(angle / 2.0)
            inner = outer * (1.0 - blend)
            params = (self._light_number(
                          data.get("falloff", 0.0), 0.0, 0.0),
                      self._light_number(
                          data.get("radius", 0.0), 0.0, 0.0),
                      math.cos(outer), math.cos(inner))
            prog.setUniformValue(
                f"uLightPos[{i}]",
                QtGui.QVector3D(*self._light_position(sampled)))
            prog.setUniformValue(
                f"uLightColor[{i}]",
                QtGui.QVector3D(r * inten, g * inten, b * inten))
            prog.setUniformValue(
                f"uLightDirection[{i}]",
                QtGui.QVector3D(*self._light_direction_for(sampled)))
            _set_scalar(self._gl, prog, f"uLightType[{i}]",
                        shader_mod.LIGHT_TYPE_CODES[
                            self._light_type(obj)])
            prog.setUniformValue(f"uLightParams[{i}]",
                                 QtGui.QVector4D(*params))
        return lights

    # -- shadow map (T5) -------------------------------------------------
    def _build_shadow_map(self, size=SHADOW_MAP_SIZE):
        """Create the depth-only FBO + depth texture at (size, size).

        PySide6 gap, found while building this: this PySide6 build
        binds no glGenFramebuffers / glGenTextures on any
        QOpenGLFunctions class, so the FBO name comes from a
        QOpenGLFramebufferObject (NoAttachment) and the texture from
        a QOpenGLTexture in a depth format; the attach itself is the
        one raw call, glFramebufferTexture2D, which IS bound. If
        anything here fails, the scene still renders — shadowless —
        and _shadow_error says why in plain words.
        """
        gl = self._gl
        self._shadow_cache_key = None
        self._shadow_comparison_failed = False
        try:
            tex = QOpenGLTexture(QOpenGLTexture.Target2D)
            tex.setFormat(QOpenGLTexture.D32F)
            tex.setSize(size, size)
            if self._shadow_filter == "hardware":
                tex.setMinificationFilter(QOpenGLTexture.Linear)
                tex.setMagnificationFilter(QOpenGLTexture.Linear)
                tex.setComparisonMode(
                    QOpenGLTexture.ComparisonMode.CompareRefToTexture)
                tex.setComparisonFunction(
                    QOpenGLTexture.ComparisonFunction.CompareLessEqual)
            else:
                tex.setMinificationFilter(QOpenGLTexture.Nearest)
                tex.setMagnificationFilter(QOpenGLTexture.Nearest)
            tex.setWrapMode(QOpenGLTexture.ClampToEdge)
            tex.allocateStorage()
            if self._shadow_filter == "hardware" and (
                    tex.comparisonMode() != QOpenGLTexture.ComparisonMode.CompareRefToTexture
                    or tex.comparisonFunction() != QOpenGLTexture.ComparisonFunction.CompareLessEqual
                    or tex.minificationFilter() != QOpenGLTexture.Linear
                    or tex.magnificationFilter() != QOpenGLTexture.Linear):
                self._shadow_comparison_failed = True
                raise RuntimeError("depth comparison mode did not stick")
            if not tex.isCreated():
                raise RuntimeError("the depth texture did not allocate")
            fbo = QOpenGLFramebufferObject(
                QtCore.QSize(size, size),
                QOpenGLFramebufferObject.NoAttachment)
            if not fbo.isValid():
                raise RuntimeError("the shadow framebuffer did not create")
            gl.glBindFramebuffer(GL_FRAMEBUFFER, fbo.handle())
            gl.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                                      GL_TEXTURE_2D, tex.textureId(), 0)
            gl.glDrawBuffer(GL_NONE)
            gl.glReadBuffer(GL_NONE)
            status = gl.glCheckFramebufferStatus(GL_FRAMEBUFFER)
            gl.glBindFramebuffer(GL_FRAMEBUFFER,
                                 self.defaultFramebufferObject())
            if status != GL_FRAMEBUFFER_COMPLETE:
                raise RuntimeError(
                    f"the shadow framebuffer is incomplete "
                    f"(status {status:#x})")
            if gl.glGetError() != 0:
                raise RuntimeError("a graphics error building the map")
        except Exception as exc:  # noqa: BLE001 - degraded, not fatal
            self._shadow_fbo = None
            self._shadow_tex = None
            self._shadow_error = (
                "Shadows are off: the shadow map could not be built "
                f"({exc}). The scene still renders without them.")
            return
        self._shadow_fbo = fbo
        self._shadow_tex = tex
        self._shadow_error = None

    def _rebuild_shadow_map(self, size):
        """Rebuild the shadow map at a new size (UI11), or drop it
        when size is None (shadows off). Runs inside a paint, where
        the context is current. A rebuild that fails leaves the
        scene shadowless with _shadow_error set, the same degraded
        path as the first build."""
        if self._shadow_fbo is not None:
            try:
                self._shadow_fbo.destroy()
            except Exception:
                pass
            self._shadow_fbo = None
        if self._shadow_tex is not None:
            try:
                self._shadow_tex.destroy()
            except Exception:
                pass
            self._shadow_tex = None
        self._shadow_size = size
        self._shadow_cache_key = None
        if size is None:
            self._shadow_error = None
            return
        self._build_shadow_map(size)

    def _world_aabb(self, obj):
        """One object's world-space AABB at the current frame:
        its local bounds corners through its (animation-sampled)
        model matrix — the same construction _scene_aabb uses
        for the whole scene."""
        lo, hi = self._object_bounds(obj)
        model = self._model_matrix(obj)
        mn = [float("inf")] * 3
        mx = [float("-inf")] * 3
        for cx in (lo[0], hi[0]):
            for cy in (lo[1], hi[1]):
                for cz in (lo[2], hi[2]):
                    w = apply_matrix(model, (cx, cy, cz))
                    for i in range(3):
                        mn[i] = min(mn[i], w[i])
                        mx[i] = max(mx[i], w[i])
        return tuple(mn), tuple(mx)

    def contact_shadow_patches(self):
        """This frame's contact patches (AO), from the scene's
        visible geometry at the current frame. Hidden objects
        neither cast nor receive. See the module-level
        contact_shadow_patches() for the geometry rules."""
        if not self._scene or self._disable_contact_shadows:
            return []
        bounds = []
        for obj in self._geometry_objects():
            if obj.get("visible", True) is False:
                continue
            mn, mx = self._world_aabb(obj)
            bounds.append((obj.get("id"), obj.get("shape"),
                           bool(obj.get("cast_shadow", True)),
                           bool(obj.get("receive_shadow", True)),
                           mn, mx))
        return contact_shadow_patches(bounds)

    def _ensure_contact_vao(self):
        """The unit-quad VAO for contact patches: two triangles
        spanning (-0.5..0.5) in x/y at z 0, position only. Each
        patch's model matrix places, sizes, and lifts it."""
        if self._contact_vao is not None:
            return self._contact_vao, self._contact_vbo
        gl = self._gl
        verts = array("f", [
            -0.5, -0.5, 0.0, 0.5, -0.5, 0.0, 0.5, 0.5, 0.0,
            -0.5, -0.5, 0.0, 0.5, 0.5, 0.0, -0.5, 0.5, 0.0])
        vao = QOpenGLVertexArrayObject()
        vao.create()
        vao.bind()
        buf = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
        buf.create()
        buf.bind()
        buf.allocate(verts.tobytes(), len(verts.tobytes()))
        gl.glEnableVertexAttribArray(0)
        gl.glVertexAttribPointer(0, 3, GL_FLOAT, 0, 12,
                                 shiboken6.VoidPtr(0))
        buf.release()
        vao.release()
        self._contact_vao = vao
        self._contact_vbo = buf
        return vao, buf

    def _draw_contact_shadows(self, gl, proj, view):
        """Draw the contact patches (AO): one multiply-blended
        quad per patch, after the shaded objects and before the
        particles, so the grounding darkens the surface it sits
        on and nothing else — depth test on (a patch behind an
        object is hidden by it), depth write off (patches never
        occlude), and the blend state the particle pass expects
        is restored on the way out. Only the Shaded mode draws
        them: the modelling modes read no scene shading at all,
        and every clean render path (stills, frames, video,
        transparent captures) forces Shaded through
        full_quality(), so they all carry the grounding."""
        patches = self.contact_shadow_patches()
        self._contact_count = len(patches)
        if not patches:
            return
        vao, _buf = self._ensure_contact_vao()
        prog = self._programs["contact"]
        prog.bind()
        prog.setUniformValue("uProj", proj)
        prog.setUniformValue("uView", view)
        gl.glEnable(GL_BLEND)
        gl.glBlendFunc(GL_ZERO, GL_SRC_COLOR)
        gl.glDepthMask(False)
        vao.bind()
        for patch in patches:
            cx, cy = patch["center"]
            rx, ry = patch["radii"]
            model = compose_matrix(
                (cx, cy, patch["z"] + CONTACT_Z_LIFT_CM),
                (0.0, 0.0, 0.0), (rx * 2.0, ry * 2.0, 1.0))
            prog.setUniformValue(
                "uModel",
                QtGui.QMatrix4x4(*[v for row in model for v in row]))
            _set_scalar(gl, prog, "uStrength", patch["strength"])
            frx, fry = patch["footprint_radii"]
            fcx, fcy = patch["footprint_center"]
            prog.setUniformValue(
                "uInner", QtGui.QVector2D(frx / rx, fry / ry))
            prog.setUniformValue(
                "uOffset", QtGui.QVector2D((fcx - cx) / (2.0 * rx),
                                           (fcy - cy) / (2.0 * ry)))
            gl.glDrawArrays(GL_TRIANGLES, 0, 6)
        vao.release()
        gl.glDepthMask(True)
        gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        gl.glDisable(GL_BLEND)
        prog.release()

    def _scene_aabb(self):
        """World-space bounds of the geometry at the current frame:
        every geometry object's local bounds corners through its
        model matrix (which samples the animation). Lights never
        widen the shadow box (C3). Falls back to a 200 cm box when
        there is no geometry."""
        mn = [float("inf")] * 3
        mx = [float("-inf")] * 3
        for obj in self._geometry_objects():
            lo, hi = self._object_bounds(obj)
            model = self._model_matrix(obj)
            for cx in (lo[0], hi[0]):
                for cy in (lo[1], hi[1]):
                    for cz in (lo[2], hi[2]):
                        w = apply_matrix(model, (cx, cy, cz))
                        for i in range(3):
                            mn[i] = min(mn[i], w[i])
                            mx[i] = max(mx[i], w[i])
        if mn[0] == float("inf"):
            return (-100.0, -100.0, -100.0), (100.0, 100.0, 100.0)
        return tuple(mn), tuple(mx)

    def _light_space_matrix(self):
        """Ortho projection * view for the one shadow map, or None
        with no visible designated shadow light (C3).

        The box is computed from the geometry AABB in light space
        each paint, so it fits any scene. A point light keeps the
        old single-map behaviour exactly: from its sampled position
        toward the scene centre, which is what makes a migrated
        Key shadow land where it always did. A spot uses its sampled
        direction from its position; a sun has no position in the
        maths, so its eye sits back along its direction from the
        scene centre by the scene diagonal plus 100 cm. All three
        share the old ortho fitting and margin, then SH4 snaps the
        fitted box: each sideways extent steps to a fixed rung and
        its low edge to a whole texel of the active map in absolute
        light-basis coordinates, and the depth extent takes the same
        rungs so SH3's normalised bias does not breathe with the
        AABB either. A point light's one ortho map still aims at the
        scene centre (C3), so a centre that moves still turns that
        approximation; snapping removes the texel-grid shimmer, it
        does not invent a cube map. This is still one
        ortho map -- C5 chooses and caches this light, but no cube
        map or perspective spot map is smuggled in here. A spot pointed wholly away
        from the geometry has no positive depth range and returns
        None instead of an inside-out projection."""
        obj = self._shadow_light()
        if obj is None:
            return None
        mn, mx = self._scene_aabb()
        center = tuple((mn[i] + mx[i]) / 2.0 for i in range(3))
        sampled = self._sampled_light(obj)
        light_type = self._light_type(obj)
        if light_type == "sun":
            direction = self._light_direction_for(sampled)
            diagonal = math.sqrt(sum((mx[i] - mn[i]) ** 2
                                     for i in range(3)))
            light_pos = tuple(center[i] - direction[i]
                              * (diagonal + 100.0) for i in range(3))
            target = center
        elif light_type == "spot":
            light_pos = self._light_position(sampled)
            direction = self._light_direction_for(sampled)
            target = tuple(light_pos[i] + direction[i] for i in range(3))
        else:
            light_pos = self._light_position(sampled)
            direction = tuple(center[i] - light_pos[i] for i in range(3))
            length = math.sqrt(sum(v * v for v in direction))
            if length < 1e-12:
                # The one case the old lookAt could not describe: a
                # point exactly at the centre. Down is a real,
                # stable direction instead of a degenerate matrix.
                direction = (0.0, 0.0, -1.0)
                target = tuple(light_pos[i] + direction[i]
                               for i in range(3))
            else:
                direction = tuple(v / length for v in direction)
                target = center
        # lookAt breaks when the view direction is parallel to the up
        # vector (a light straight overhead); fall back to +Y then.
        up = (0.0, 0.0, 1.0) if abs(direction[2]) < 0.99 else (0.0, 1.0, 0.0)
        view = QtGui.QMatrix4x4()
        view.lookAt(QtGui.QVector3D(*light_pos),
                    QtGui.QVector3D(*target),
                    QtGui.QVector3D(*up))
        # The AABB corners in light space give the ortho box.
        xs, ys, zs = [], [], []
        for cx in (mn[0], mx[0]):
            for cy in (mn[1], mx[1]):
                for cz in (mn[2], mx[2]):
                    v = view.map(QtGui.QVector3D(cx, cy, cz))
                    xs.append(v.x())
                    ys.append(v.y())
                    zs.append(v.z())
        span = max(max(xs) - min(xs), max(ys) - min(ys),
                   max(zs) - min(zs))
        margin = max(10.0, span * 0.1)
        # In view space the light looks down -Z: the near plane is
        # the closest corner's distance, the far plane the farthest.
        near = max(1.0, -max(zs) - margin)
        far = -min(zs) + margin
        if far <= near:
            return None
        # SH4: snap against the map this paint really uses. The
        # shadows-off rungs never paint a map; the full size only
        # keeps a direct call describing the same box L0 would.
        # QMatrix4x4.data() is column-major, so 12 and 13 are the
        # view translation the absolute grid is measured against.
        map_size = self._effective_quality()[0] or SHADOW_MAP_SIZE
        translation = view.data()
        left, right = snap_shadow_axis(
            min(xs) - margin, max(xs) + margin, map_size,
            translation[12])
        bottom, top = snap_shadow_axis(
            min(ys) - margin, max(ys) + margin, map_size,
            translation[13])
        # Distances run against view Z, hence the negated
        # translation; the planes land on the same world grid.
        near, far = snap_shadow_axis(near, far, map_size,
                                     -translation[14])
        proj = QtGui.QMatrix4x4()
        proj.ortho(left, right, bottom, top, near, far)
        return proj * view

    def shadow_cache_info(self):
        """(real depth passes rendered, whether a map is cached)."""
        return self._shadow_render_count, self._shadow_cache_key is not None

    def _shadow_depth_key(self, light_space):
        """Every input the depth pass actually reads (C5), and no
        shading-only input.

        The snapped light matrix captures the designated light's
        type and sampled transform plus the whole geometry AABB
        (including hidden and non-casting bounds, exactly as
        _scene_aabb reads them). Each included caster contributes
        its id, mesh key, live VBO/VAO objects, draw count/mode,
        and sampled model matrix, so primitive parameters, inline
        mesh edits and buffer rebuilds, another mesh file,
        transforms, animation, visibility, Cast shadow, additions
        and deletions all dirty the map. Map size and filter are
        included although rebuilding also clears the key.

        Materials are deliberately absent: DEPTH_VERT/FRAG read
        position only, with no alpha test, so colour, maps, alpha
        cutoff and hover previews cannot change this texture.
        Receive shadow, light colour/intensity, camera, render
        scale and the C5 receiver bias are likewise shading-only.
        Frame number is absent too: sampled matrices say whether
        animation really moved anything."""
        light = self._shadow_light()
        casters = []
        for obj in self._geometry_objects():
            if not obj.get("cast_shadow", True) \
                    or obj.get("visible", True) is False:
                continue
            buf, vao, ibo, count, indexed, key = self._ensure_vbo(obj)
            casters.append((
                obj.get("id"), key, buf, vao, ibo, count, indexed,
                tuple(tuple(row) for row in self._model_matrix(obj))))
        return (self._shadow_size, self._shadow_filter,
                light.get("id") if light else None,
                self._light_type(light) if light else None,
                tuple(light_space.data()), tuple(casters))

    def _render_shadow_map_if_dirty(self, gl, light_space):
        key = self._shadow_depth_key(light_space)
        if key == self._shadow_cache_key:
            return False
        self._render_shadow_map(gl, light_space)
        self._shadow_cache_key = key
        self._shadow_render_count += 1
        return True

    def _render_shadow_map(self, gl, light_space):
        """Shadow pass: draw every casting geometry object from the light
        into the depth map. Slope-scale polygon offset (plus the
        fragment shader's bias) keeps surfaces from shadowing
        themselves. The default framebuffer is the widget's own FBO,
        restored by id — binding 0 here would draw to nowhere.
        """
        if self._shadow_fbo is None:
            return
        gl.glBindFramebuffer(GL_FRAMEBUFFER, self._shadow_fbo.handle())
        gl.glViewport(0, 0, self._shadow_size, self._shadow_size)
        gl.glClear(GL_DEPTH_BUFFER_BIT)
        gl.glEnable(GL_POLYGON_OFFSET_FILL)
        gl.glPolygonOffset(2.0, 2.0)
        prog = self._programs["depth"]
        prog.bind()
        prog.setUniformValue("uLightSpace", light_space)
        for obj in self._geometry_objects():
            if not obj.get("cast_shadow", True):
                continue
            # PKL: a hidden object casts no shadow either.
            if obj.get("visible", True) is False:
                continue
            _buf, vao, _ibo, count, indexed, _key = self._ensure_vbo(obj)
            model = self._model_matrix(obj)
            qm = QtGui.QMatrix4x4(*[v for row in model for v in row])
            prog.setUniformValue("uModel", qm)
            vao.bind()
            if indexed:
                gl.glDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_INT,
                                  shiboken6.VoidPtr(0))
            else:
                gl.glDrawArrays(GL_TRIANGLES, 0, count)
            vao.release()
        prog.release()
        gl.glDisable(GL_POLYGON_OFFSET_FILL)
        # Restore the paint's target (UI11): the widget's own FBO at
        # full scale, the scaled FBO below it. _paint_scene sets the
        # target before the shadow pass runs.
        gl.glBindFramebuffer(GL_FRAMEBUFFER, self._target_fbo)
        gl.glViewport(0, 0, *self._target_size)

    # -- render scale (UI11) ---------------------------------------------
    def _ensure_scale_fbo(self, scale):
        """The framebuffer the scene renders into at a lower render
        scale: (width*scale, height*scale), color + depth. Rebuilt
        when the widget size or the scale changes; None when it
        cannot be built (the paint falls back to full size)."""
        width = max(1, int(self.width() * scale))
        height = max(1, int(self.height() * scale))
        if (self._scale_fbo is not None
                and self._scale_fbo_size == (width, height)):
            return self._scale_fbo
        self._destroy_scale_fbo()
        try:
            fbo = QOpenGLFramebufferObject(
                QtCore.QSize(width, height),
                QOpenGLFramebufferObject.CombinedDepthStencil)
            if not fbo.isValid():
                return None
            # Linear filtering on the color texture, so the upscale
            # blit is smooth instead of blocky.
            gl = self._gl
            gl.glBindTexture(GL_TEXTURE_2D, fbo.texture())
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER,
                               GL_LINEAR)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER,
                               GL_LINEAR)
            gl.glBindTexture(GL_TEXTURE_2D, 0)
        except Exception:
            return None
        self._scale_fbo = fbo
        self._scale_fbo_size = (width, height)
        return fbo

    def _destroy_scale_fbo(self):
        # QOpenGLFramebufferObject has no destroy() in this PySide6
        # build — dropping the reference frees it, the same as the
        # shadow FBO's cleanup path.
        self._scale_fbo = None
        self._scale_fbo_size = None

    def _ensure_blit_program(self):
        """The render-scale blit program, compiled once from the
        inline GLSL above. None when it cannot compile — a compile
        failure is deterministic, so it is cached (as False) and
        not retried; the paint falls back to full size."""
        if self._blit_program is not None:
            return self._blit_program or None
        prog = QOpenGLShaderProgram()
        ok = prog.addShaderFromSourceCode(QOpenGLShader.Vertex,
                                          _BLIT_VERT)
        ok = prog.addShaderFromSourceCode(QOpenGLShader.Fragment,
                                          _BLIT_FRAG) and ok
        ok = prog.link() and ok
        if not ok:
            self._blit_program = False
            return None
        self._blit_program = prog
        return prog

    def _blit_to_widget(self, gl, fbo):
        """Upscale the scaled framebuffer onto the widget: bind the
        widget's FBO, draw the scaled color texture as a fullscreen
        triangle. Depth test off (the widget FBO's depth buffer is
        stale — it was never cleared this paint) and blending off
        (the blit replaces, never blends)."""
        prog = self._ensure_blit_program()
        if prog is None:
            return
        if self._blit_vao is None:
            vao = QOpenGLVertexArrayObject()
            if not vao.create():
                return
            self._blit_vao = vao
        gl.glBindFramebuffer(GL_FRAMEBUFFER,
                             self.defaultFramebufferObject())
        gl.glViewport(0, 0, max(1, self.width()),
                      max(1, self.height()))
        gl.glDisable(GL_DEPTH_TEST)
        gl.glDisable(GL_BLEND)
        try:
            gl.glActiveTexture(GL_TEXTURE0)
            gl.glBindTexture(GL_TEXTURE_2D, fbo.texture())
            prog.bind()
            _set_scalar(gl, prog, "uTex", 0)
            self._blit_vao.bind()
            gl.glDrawArrays(GL_TRIANGLES, 0, 3)
            self._blit_vao.release()
            prog.release()
            gl.glBindTexture(GL_TEXTURE_2D, 0)
        finally:
            gl.glEnable(GL_DEPTH_TEST)

    def _ensure_grid_vao(self, span):
        """Grid + axes VAO, rebuilt only when the scene span changes."""
        if self._grid is not None and self._grid[3] == span:
            return self._grid
        if self._grid is not None:
            try:
                self._grid[0].destroy()
            except Exception:
                pass
            try:
                self._grid[1].destroy()
            except Exception:
                pass
        vao, buf, count = _line_vao(self._gl, _grid_verts(span))
        self._grid = (vao, buf, count, span)
        return self._grid

    def _draw_grid(self, gl, proj, view):
        vao, _buf, count, _span = self._ensure_grid_vao(self.span())
        prog = self._programs["lines"]
        prog.bind()
        prog.setUniformValue("uProj", proj)
        prog.setUniformValue("uView", view)
        prog.setUniformValue("uModel", QtGui.QMatrix4x4())
        _set_scalar(gl, prog, "uAlpha", 1.0)
        _set_scalar(gl, prog, "uPointSize", 1.0)
        vao.bind()
        gl.glDrawArrays(GL_LINES, 0, count)
        vao.release()
        prog.release()

    def _build_selection_vao(self):
        """One static VAO: unit-cube edges (side 1, centred on origin),
        yellow per-vertex color. The selection draw scales it to the
        object's local bounds via the model matrix."""
        yellow = (1.0, 0.85, 0.2)
        corners = [(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5),
                   (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
                   (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5),
                   (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)]
        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7),
                 (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        verts = []
        for a, b in edges:
            verts += [*corners[a], *yellow, *corners[b], *yellow]
        self._sel_vao, self._sel_vbo, self._sel_count = _line_vao(
            self._gl, verts)

    def _model_matrix(self, obj):
        sampled = anim_mod.sample_object(self._scene, obj, self._frame)
        return compose_matrix(sampled["position"], sampled["rotation"],
                              sampled["scale"])

    def _draw_objects(self, gl, proj, view, light_space):
        """Draw the scene's geometry in the effective shading mode
        (SHD; light objects are never geometry, C3). Shaded is the
        full material pass; Wireframe
        draws the cached edge buffers; Solid and Matcap share the
        cheap shader. Hidden objects draw in no mode, and the
        grid, particles, selection, edit overlay, and gizmo around
        this call are the same in every mode."""
        self._prune_vbos()
        mode = self._effective_shading_mode()
        if mode == "wireframe":
            self._draw_objects_wireframe(gl, proj, view)
        elif mode in ("solid", "matcap"):
            self._draw_objects_simple(gl, proj, view, mode)
        else:
            self._draw_objects_shaded(gl, proj, view, light_space)

    def _draw_objects_wireframe(self, gl, proj, view):
        """Every visible mesh's real unique edges (SHD), through
        the lines program over the cached per-object buffers.
        Depth test stays on, but no faces are written, so the far
        side's edges show through the near side — the modelling
        view, not a hidden-line render. An emitter draws its small
        marker box like any other mesh; a mesh with no edges draws
        nothing."""
        prog = self._programs["lines"]
        prog.bind()
        prog.setUniformValue("uProj", proj)
        prog.setUniformValue("uView", view)
        _set_scalar(gl, prog, "uAlpha", 1.0)
        _set_scalar(gl, prog, "uPointSize", 1.0)
        for obj in self._geometry_objects():
            if obj.get("visible", True) is False:
                continue
            entry = self._ensure_wireframe(obj)
            if entry is None:
                continue
            model = self._model_matrix(obj)
            prog.setUniformValue(
                "uModel",
                QtGui.QMatrix4x4(*[v for row in model for v in row]))
            vao, _buf, count = entry
            vao.bind()
            gl.glDrawArrays(GL_LINES, 0, count)
            vao.release()
        prog.release()

    def _draw_objects_simple(self, gl, proj, view, mode):
        """Solid or Matcap (SHD): one cheap program over the same
        object VAOs the shaded pass built, so switching modes
        rebuilds no geometry. No texture is bound, no scene light
        or shadow map is read. Solid keeps the base colour (the
        hover preview's override included, so a colour preview
        still answers in Solid); Matcap ignores it in the shader.
        """
        prog = self._programs["solid_matcap"]
        prog.bind()
        prog.setUniformValue("uProj", proj)
        prog.setUniformValue("uView", view)
        _set_scalar(gl, prog, "uMode", 1 if mode == "matcap" else 0)
        for obj in self._geometry_objects():
            if obj.get("visible", True) is False:
                continue
            _buf, vao, _ibo, count, indexed, _key = self._ensure_vbo(obj)
            mat = obj.get("material", {})
            if (self._material_preview is not None
                    and obj.get("id") == self._material_preview[0]):
                mat = {**mat, **self._material_preview[1]}
            r, g, b = hex_to_rgb(mat.get("base_color", "#b0b0b0"))
            model = self._model_matrix(obj)
            qm = QtGui.QMatrix4x4(*[v for row in model for v in row])
            prog.setUniformValue("uModel", qm)
            prog.setUniformValue("uNormalMatrix", qm.normalMatrix())
            prog.setUniformValue("uBaseColor", QtGui.QVector3D(r, g, b))
            vao.bind()
            if indexed:
                gl.glDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_INT,
                                  shiboken6.VoidPtr(0))
            else:
                gl.glDrawArrays(GL_TRIANGLES, 0, count)
            vao.release()
        prog.release()

    def _draw_objects_shaded(self, gl, proj, view, light_space):
        lights = self._visible_light_objects()
        prog = self._ensure_pbr_program(len(lights))
        if prog is None:
            # The card could not build this exact light count. The
            # plain shader error is already set and queued; drawing
            # with another count would silently drop or invent a
            # light, so the shaded geometry does not draw.
            self._map_warnings = []
            return
        prog.bind()
        prog.setUniformValue("uProj", proj)
        prog.setUniformValue("uView", view)
        _set_scalar(gl, prog, "uTex", 0)
        # Film (C4), read from the scene every shaded pass: the
        # look is a uniform branch and exposure is 2**stops before
        # it, so a change needs no recompile and dirties no shadow
        # map (the depth pass reads positions only).
        film = scene_mod.film_settings(self._scene)
        _set_scalar(gl, prog, "uExposure",
                    scene_mod.exposure_multiplier(film["exposure_stops"]))
        _set_scalar(gl, prog, "uLook",
                    scene_mod.FILM_LOOK_KEYS.index(film["look"]))
        # Image maps (TX): each sampler on its own unit, set once for
        # the pass; the per-object flags decide what actually samples.
        # Warnings collect across the draw and land in map_warnings()
        # at the end, so the list always describes the last shaded
        # frame, not every frame since launch.
        for role, unit in MAP_TEXTURE_UNITS.items():
            _set_scalar(gl, prog, MAP_SAMPLER_UNIFORMS[role], unit)
        # Generated procedural detail (TX2) on units 9-10, the same
        # once-a-pass sampler spelling; the per-object flags decide
        # whether anything samples them.
        _set_scalar(gl, prog, "uProcNormal", PROCEDURAL_NORMAL_UNIT)
        _set_scalar(gl, prog, "uProcRoughness",
                    PROCEDURAL_ROUGHNESS_UNIT)
        map_warnings = []
        self._light_uniforms(prog, lights)
        # Shadow map on texture unit 1 (T5); material textures stay
        # on unit 0. With no shadow map (build failed), the light
        # space is the identity and every object renders unshadowed.
        _set_scalar(gl, prog, "uShadowMap", 1)
        if light_space is not None and self._shadow_tex is not None:
            prog.setUniformValue("uLightSpace", light_space)
            gl.glActiveTexture(GL_TEXTURE1)
            self._shadow_tex.bind()
            gl.glActiveTexture(GL_TEXTURE0)
        else:
            prog.setUniformValue("uLightSpace", QtGui.QMatrix4x4())
        for obj in self._geometry_objects():
            # PKL: an object a pack (or a future eye toggle) hid
            # does not draw. The key is additive — old scenes
            # without it draw everything, as before.
            if obj.get("visible", True) is False:
                continue
            _buf, vao, _ibo, count, indexed, _key = self._ensure_vbo(obj)
            mat = obj.get("material", {})
            # Hover-preview (UI12): the previewed object renders
            # with the overrides instead of its stored values.
            # The copy keeps the scene's dict untouched, and the
            # VBO is keyed on geometry, not material, so a preview
            # costs no rebuild — it is instant by construction.
            if (self._material_preview is not None
                    and obj.get("id") == self._material_preview[0]):
                mat = {**mat, **self._material_preview[1]}
            r, g, b = hex_to_rgb(mat.get("base_color", "#b0b0b0"))
            roughness = float(mat.get("roughness", 0.6))
            metalness = float(mat.get("metalness", 0.0))
            texture = mat.get("texture", "none")
            # Layout (PO4): the shader mode + piece sizes for this
            # object, from the (possibly preview-merged) material.
            # Set on every draw — uniforms persist across draws,
            # so a textured object after an untextured one must not
            # inherit the previous object's mode. Untextured
            # objects resolve to mode 0, which the shader ignores.
            style = resolve_style(texture)
            layout = resolve_layout(style, mat.get("layout"))
            _set_scalar(gl, prog, "uLayoutMode",
                        layout_shader_mode(style, layout))
            width, length = merged_layout_size(
                layout, mat.get("layout_size"))
            prog.setUniformValue("uLayoutSize",
                                 QtGui.QVector2D(width, length))
            # Wear (PO5): the weather/age overlay, from the
            # (possibly preview-merged) material. Set on every
            # draw — uniforms persist across draws, so a worn
            # object after a clean one must not inherit its wear.
            # The packing lives in textures.wear_uniforms, so the
            # viewport never packs by hand.
            wear_a, wear_b = wear_uniforms(style, mat.get("wear"))
            prog.setUniformValue("uWearA", QtGui.QVector4D(*wear_a))
            prog.setUniformValue("uWearB", QtGui.QVector3D(*wear_b))
            model = self._model_matrix(obj)
            qm = QtGui.QMatrix4x4(*[v for row in model for v in row])
            prog.setUniformValue("uModel", qm)
            prog.setUniformValue("uNormalMatrix", qm.normalMatrix())
            prog.setUniformValue("uBaseColor", QtGui.QVector3D(r, g, b))
            _set_scalar(gl, prog, "uRoughness", roughness)
            _set_scalar(gl, prog, "uMetalness", metalness)
            # Objects with receive_shadow off skip the shadow test
            # entirely; with no shadow map every object is unshadowed.
            receive = bool(obj.get("receive_shadow", True)) \
                and light_space is not None \
                and self._shadow_tex is not None
            _set_scalar(gl, prog, "uUseShadow", 1 if receive else 0)
            # Image maps (TX), from the same possibly preview-merged
            # material. A base colour map replaces the albedo in the
            # shader, so the procedural style is not even baked while
            # one is present; every other role rides over the style.
            maps = self._bind_material_maps(gl, prog, mat, map_warnings)
            if texture and texture != "none" and "base_color" not in maps:
                baked = self._ensure_procedural(
                    texture, mat.get("base_color", "#b0b0b0"),
                    mat.get("params"), mat.get("layout"))
                baked["texture"].bind()
                _set_scalar(gl, prog, "uUseTexture", 1)
                # The style's generated detail (TX2), role by role: a
                # user's normal or roughness map — even a missing one
                # standing in as the checker, which must stay visible
                # — overrides that role, and the shader gates say the
                # same. Set on every draw, like every other flag, so
                # no object inherits the last one's relief.
                gl.glActiveTexture(GL_TEXTURE0 + PROCEDURAL_NORMAL_UNIT)
                baked["normal_texture"].bind()
                gl.glActiveTexture(
                    GL_TEXTURE0 + PROCEDURAL_ROUGHNESS_UNIT)
                baked["roughness_texture"].bind()
                gl.glActiveTexture(GL_TEXTURE0)
                _set_scalar(
                    gl, prog, "uUseProceduralNormal",
                    1 if self._procedural_detail_enabled
                    and "normal" not in maps else 0)
                _set_scalar(
                    gl, prog, "uUseProceduralRoughness",
                    1 if self._procedural_detail_enabled
                    and "roughness" not in maps else 0)
            else:
                _set_scalar(gl, prog, "uUseTexture", 0)
                _set_scalar(gl, prog, "uUseProceduralNormal", 0)
                _set_scalar(gl, prog, "uUseProceduralRoughness", 0)
            vao.bind()
            if indexed:
                # The IBO binding rides with the VAO; the offset is 0.
                gl.glDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_INT,
                                  shiboken6.VoidPtr(0))
            else:
                gl.glDrawArrays(GL_TRIANGLES, 0, count)
            vao.release()
        self._map_warnings = map_warnings
        prog.release()

    # -- particles (T17) ---------------------------------------------------
    def _ensure_particle_vao(self):
        """The particle VAO + VBO, created once and reused: attribute
        locations match the points program (0 position, 1 color,
        2 size, 3 alpha) over the 32-byte interleaved stride. The
        VBO's storage is re-uploaded every frame by _draw_particles;
        the VAO's bindings reference the buffer object, not its
        storage, so they survive the re-upload. See _line_vao for
        the PySide6 attribute-pointer arg quirks."""
        if self._particle_vao is not None:
            return self._particle_vao, self._particle_vbo
        gl = self._gl
        vao = QOpenGLVertexArrayObject()
        vao.create()
        vao.bind()
        buf = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
        buf.create()
        buf.setUsagePattern(QOpenGLBuffer.DynamicDraw)
        buf.bind()
        for loc, size, offset in ((0, 3, 0), (1, 3, 12), (2, 1, 24),
                                  (3, 1, 28)):
            gl.glEnableVertexAttribArray(loc)
            gl.glVertexAttribPointer(loc, size, GL_FLOAT, 0,
                                     PARTICLE_STRIDE,
                                     shiboken6.VoidPtr(offset))
        buf.release()
        vao.release()
        self._particle_vao = vao
        self._particle_vbo = buf
        return vao, buf

    def _draw_particles(self, gl, proj, view):
        """Draw every live particle of every emitter (T17): one merged
        VBO upload per frame, two draw calls by blend mode. Alpha
        particles (smoke, dust, snow, rain, water) blend normally;
        additive particles (fire, sparks) add their light. Depth
        test stays on (particles hide behind solid objects) and
        depth write is off (they never occlude each other). With no
        live particles this returns before any GL call — a scene
        without emitters renders exactly as it did in T16."""
        data = particles_mod.build_render_data(self._scene, self._frame)
        self._particle_count = data["total"]
        if data["total"] == 0:
            return
        vao, buf = self._ensure_particle_vao()
        raw = data["data"].tobytes()
        buf.bind()
        buf.allocate(raw, len(raw))
        buf.release()
        prog = self._programs["points"]
        prog.bind()
        prog.setUniformValue("uProj", proj)
        prog.setUniformValue("uView", view)
        # Point size in cm becomes pixels by distance attenuation:
        # the vertex shader multiplies size by uPointScale / distance,
        # where uPointScale is viewport_height / (2 * tan(fov / 2)).
        # The height is the paint target's (UI11): at full scale it
        # is the widget height, as before; at a lower render scale
        # the points are sized for the scaled buffer, then upscaled
        # to the same on-screen size.
        point_scale = max(1, self._target_size[1]) / (
            2.0 * math.tan(math.radians(POINTS_FOV_DEGREES / 2.0)))
        _set_scalar(gl, prog, "uPointScale", point_scale)
        gl.glDepthMask(False)
        gl.glEnable(GL_BLEND)
        vao.bind()
        transparent = self._transparent_capture_fbo is not None
        if data["alpha_count"] > 0:
            if transparent:
                # Premultiplied colour with real coverage in alpha;
                # the capture unpremultiplies once at the end. The
                # ordinary blend would square a sprite's alpha
                # against an empty background.
                gl.glBlendFuncSeparate(
                    GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA,
                    GL_ONE, GL_ONE_MINUS_SRC_ALPHA)
            else:
                gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            gl.glDrawArrays(GL_POINTS, 0, data["alpha_count"])
        if data["additive_count"] > 0:
            if transparent:
                # Glow adds colour and coverage. Straight alpha
                # cannot carry light brighter than its coverage,
                # so stacked additive sprites saturate in the PNG
                # instead of compositing like an HDR frame.
                gl.glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE,
                                       GL_ONE, GL_ONE)
            else:
                gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE)
            gl.glDrawArrays(GL_POINTS, data["alpha_count"],
                            data["additive_count"])
        vao.release()
        # The blend function is sticky state too: restore it with
        # the enable and the depth mask, so the additive func never
        # leaks into the next frame (F-FIRE).
        gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        gl.glDisable(GL_BLEND)
        gl.glDepthMask(True)
        prog.release()

    def _light_icon_vertices(self):
        """Interleaved line vertices for every visible light icon.

        Icons are sized from each light's camera distance, so they
        stay about the same size on screen wherever the light is,
        and object scale never enters. The centre circle always
        faces the camera. A point has short rays and no direction;
        a sun has long rays plus a world-space direction arrow; a
        spot has its real cone angle (the cone edge is a fixed
        screen-size length, so even a 180 degree cone is drawn
        truthfully without becoming enormous). A C6 disc is its
        real oriented face plus a short front arrow, and a sphere
        is three rings; both stay screen-sized like every icon,
        while Radius in centimetres controls the shading. The
        selected light
        turns white and gains a yellow outer ring instead of a
        mesh selection box it does not have."""
        verts = []

        def cross(a, b):
            return (a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0])

        def unit(v, fallback):
            length = math.sqrt(sum(x * x for x in v))
            return (tuple(x / length for x in v) if length > 1e-12
                    else fallback)

        def offset(center, first, first_scale,
                   second=(0.0, 0.0, 0.0), second_scale=0.0):
            return tuple(center[i] + first[i] * first_scale
                         + second[i] * second_scale for i in range(3))

        def line(a, b, color):
            verts.extend([*a, *color, *b, *color])

        def circle(center, u, v, radius, color, segments=24):
            points = []
            for i in range(segments):
                angle = 2.0 * math.pi * i / segments
                points.append(offset(center, u, math.cos(angle) * radius,
                                     v, math.sin(angle) * radius))
            for i in range(segments):
                line(points[i], points[(i + 1) % segments], color)
            return points

        def basis(direction):
            reference = ((0.0, 0.0, 1.0) if abs(direction[2]) < 0.9
                         else (0.0, 1.0, 0.0))
            u = unit(cross(reference, direction), (1.0, 0.0, 0.0))
            return u, cross(direction, u)

        eye = self.camera_position()
        forward = unit(tuple(self.target[i] - eye[i] for i in range(3)),
                       (0.0, 1.0, 0.0))
        right = unit(cross(forward, (0.0, 0.0, 1.0)), (1.0, 0.0, 0.0))
        up = cross(right, forward)
        for obj in self._visible_light_objects():
            sampled = self._sampled_light(obj)
            center = self._light_position(sampled)
            light_type = self._light_type(obj)
            selected = obj.get("id") == self.selected_id
            color = (LIGHT_ICON_SELECTED_COLOR if selected
                     else LIGHT_ICON_COLORS[light_type])
            distance = math.sqrt(sum((center[i] - eye[i]) ** 2
                                     for i in range(3)))
            size = max(distance, 1.0) * 0.025
            circle(center, right, up, size, color)
            circle(center, right, up, size * 0.22, color, segments=12)
            if selected:
                circle(center, right, up, size * 1.5,
                       LIGHT_ICON_HIGHLIGHT_COLOR)
            if light_type in ("point", "sun"):
                outer = size * (2.1 if light_type == "sun" else 1.75)
                for i in range(8):
                    angle = math.pi * i / 4.0
                    ray = tuple(right[j] * math.cos(angle)
                                + up[j] * math.sin(angle)
                                for j in range(3))
                    line(offset(center, ray, size * 1.25),
                         offset(center, ray, outer), color)
            if light_type == "sun":
                direction = self._light_direction_for(sampled)
                end = offset(center, direction, size * 3.6)
                line(center, end, color)
                u, v = basis(direction)
                back = offset(end, direction, -size * 0.55)
                for axis in (u, v):
                    line(end, offset(back, axis, size * 0.28), color)
                    line(end, offset(back, axis, -size * 0.28), color)
            elif light_type == "spot":
                direction = self._light_direction_for(sampled)
                angle = self._light_number(
                    self._light_data(obj).get("spot_angle", 45.0),
                    45.0, 0.0, 180.0)
                half = math.radians(angle / 2.0)
                length = size * 3.6
                end = offset(center, direction, length * math.cos(half))
                radius = length * math.sin(half)
                line(center, end, color)
                if radius > 1e-9:
                    u, v = basis(direction)
                    points = circle(end, u, v, radius, color)
                    for point in points[::3]:
                        line(center, point, color)
            elif light_type == "disc":
                direction = self._light_direction_for(sampled)
                u, v = basis(direction)
                points = circle(center, u, v, size * 1.9, color,
                                segments=32)
                for point in points[::4]:
                    line(center, point, color)
                end = offset(center, direction, size * 2.6)
                line(center, end, color)
                back = offset(end, direction, -size * 0.5)
                for axis in (u, v):
                    line(end, offset(back, axis, size * 0.25), color)
                    line(end, offset(back, axis, -size * 0.25), color)
            elif light_type == "sphere":
                circle(center, right, forward, size * 1.7, color,
                       segments=32)
                circle(center, up, forward, size * 1.7, color,
                       segments=32)
                circle(center, right, up, size * 1.7, color,
                       segments=32)
        return verts

    def _draw_light_icons(self, gl, proj, view):
        """Draw the light icons through the lines program, depth
        test off so a light inside or behind geometry can still be
        found. One dynamic buffer is re-uploaded each interactive
        paint; suppressed and full-quality renders return before
        any GL call."""
        if not self._scene or not self._light_icons_visible():
            return
        verts = self._light_icon_vertices()
        if not verts:
            return
        if self._light_icon_vao is None:
            self._light_icon_vao, self._light_icon_vbo, count = \
                _line_vao(gl, verts)
        else:
            flat = array("f", verts)
            self._light_icon_vbo.bind()
            self._light_icon_vbo.allocate(flat.tobytes(),
                                          len(flat.tobytes()))
            self._light_icon_vbo.release()
            count = len(flat) // 6
        prog = self._programs["lines"]
        gl.glDisable(GL_DEPTH_TEST)
        prog.bind()
        prog.setUniformValue("uProj", proj)
        prog.setUniformValue("uView", view)
        prog.setUniformValue("uModel", QtGui.QMatrix4x4())
        _set_scalar(gl, prog, "uAlpha", 1.0)
        _set_scalar(gl, prog, "uPointSize", 1.0)
        self._light_icon_vao.bind()
        gl.glDrawArrays(GL_LINES, 0, count)
        self._light_icon_vao.release()
        prog.release()
        gl.glEnable(GL_DEPTH_TEST)

    def _pick_light_icon(self, x, y):
        """The visible light whose icon centre is nearest pixel
        (x, y), within the icon's pixel radius, or None. Screen
        distance is the test because the icon is screen-sized; a
        light has no mesh box to ray-test. Hidden icons (a render
        or full quality) pick nothing."""
        if not self._light_icons_visible():
            return None
        lights = self._visible_light_objects()
        if not lights:
            return None
        identity = [[1.0 if i == j else 0.0 for j in range(4)]
                    for i in range(4)]
        projected = self._project_local_points(
            [self._light_position(self._sampled_light(obj))
             for obj in lights], identity)
        best, best_key = None, None
        for obj, point in zip(lights, projected):
            if point is None or not -1.0 <= point[2] <= 1.0:
                continue
            distance = math.hypot(point[0] - x, point[1] - y)
            key = (distance, point[2])
            if distance <= LIGHT_ICON_PICK_RADIUS_PX \
                    and (best_key is None or key < best_key):
                best, best_key = obj.get("id"), key
        return best

    def _draw_selection(self, gl, proj, view):
        obj = next((o for o in self._scene["objects"]
                    if o["id"] == self.selected_id), None)
        if obj is None or self._is_light(obj) or self._sel_vao is None:
            # A selected light is the white icon with its yellow
            # ring (C3), never a box around bounds it does not have.
            return
        mn, mx = self._object_bounds(obj)
        model = self._model_matrix(obj)
        qm = QtGui.QMatrix4x4(*[v for row in model for v in row])
        cx = (mn[0] + mx[0]) / 2.0
        cy = (mn[1] + mx[1]) / 2.0
        cz = (mn[2] + mx[2]) / 2.0
        qm.translate(cx, cy, cz)
        qm.scale(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2])
        prog = self._programs["lines"]
        prog.bind()
        prog.setUniformValue("uProj", proj)
        prog.setUniformValue("uView", view)
        prog.setUniformValue("uModel", qm)
        _set_scalar(gl, prog, "uAlpha", 1.0)
        _set_scalar(gl, prog, "uPointSize", 1.0)
        self._sel_vao.bind()
        gl.glDrawArrays(GL_LINES, 0, self._sel_count)
        self._sel_vao.release()
        prog.release()

    def _destroy_edit_overlay(self):
        if self._edit_overlay_cache is None:
            return
        for entry in self._edit_overlay_cache[1].values():
            if entry is None:
                continue
            for gl_obj in entry[:2]:
                try:
                    gl_obj.destroy()
                except Exception:
                    pass
        self._edit_overlay_cache = None

    def _ensure_edit_overlay(self, obj):
        topology = self._edit_topology
        key = (obj["id"], obj.get("mesh_revision", 0),
               self._mesh_buffer_versions.get(obj["id"], 0),
               self._edit_element_mode)  # selection changes clear cache
        if self._edit_overlay_cache is not None \
                and self._edit_overlay_cache[0] == key:
            return self._edit_overlay_cache[1]
        self._destroy_edit_overlay()
        selected_vertices = topology.selected_vertices(
            self._edit_element_mode, self._edit_selection)
        edge_color = (0.25, 0.75, 0.85)
        vertex_color = (0.85, 0.92, 1.0)
        selected_color = (1.0, 0.55, 0.08)
        edges = []
        for i, (a, b) in enumerate(topology.edges):
            chosen = (i in self._edit_selection
                      if self._edit_element_mode == "edge"
                      else a in selected_vertices
                      and b in selected_vertices)
            color = selected_color if chosen else edge_color
            edges += [*topology.vertex_positions[a], *color,
                      *topology.vertex_positions[b], *color]
        points = []
        for i, point in enumerate(topology.vertex_positions):
            color = selected_color if i in selected_vertices else vertex_color
            points += [*point, *color]
        if self._edit_element_mode == "face":
            for i, face in enumerate(topology.faces):
                if len(set(face)) < 3:
                    continue
                center = tuple(
                    sum(topology.vertex_positions[v][axis] for v in face)
                    / 3.0 for axis in range(3))
                color = (selected_color if i in self._edit_selection
                         else (0.35, 0.85, 0.65))
                points += [*center, *color]
        faces = []
        if self._edit_element_mode == "face":
            for i in self._edit_selection:
                for vertex in topology.faces[i]:
                    faces += [*topology.vertex_positions[vertex],
                              *selected_color]
        entries = {}
        for name, vertices in (("edges", edges), ("points", points),
                               ("faces", faces)):
            entries[name] = (_line_vao(self._gl, vertices)
                             if vertices else None)
        self._edit_overlay_cache = (key, entries)
        return entries

    def _draw_edit_overlay(self, gl, proj, view):
        obj = self._object_by_id(self._edit_object_id)
        if obj is None or self._edit_topology is None \
                or self._gizmo_suppressed:
            return
        entries = self._ensure_edit_overlay(obj)
        model = self._model_matrix(obj)
        qmodel = QtGui.QMatrix4x4(*[v for row in model for v in row])
        prog = self._programs["lines"]
        gl.glDisable(GL_DEPTH_TEST)
        prog.bind()
        prog.setUniformValue("uProj", proj)
        prog.setUniformValue("uView", view)
        prog.setUniformValue("uModel", qmodel)
        _set_scalar(gl, prog, "uPointSize", 7.0)
        if entries["faces"] is not None:
            gl.glEnable(GL_BLEND)
            gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            _set_scalar(gl, prog, "uAlpha", 0.45)
            vao, _buf, count = entries["faces"]
            vao.bind()
            gl.glDrawArrays(GL_TRIANGLES, 0, count)
            vao.release()
            gl.glDisable(GL_BLEND)
        _set_scalar(gl, prog, "uAlpha", 1.0)
        if entries["edges"] is not None:
            vao, _buf, count = entries["edges"]
            vao.bind()
            gl.glDrawArrays(GL_LINES, 0, count)
            vao.release()
        if entries["points"] is not None:
            vao, _buf, count = entries["points"]
            vao.bind()
            gl.glDrawArrays(GL_POINTS, 0, count)
            vao.release()
        if self._knife_start is not None:
            _set_scalar(gl, prog, "uPointSize", 13.0)
            vao, buf, count = _line_vao(
                gl, [*self._knife_start, 1.0, 0.55, 0.08])
            vao.bind()
            gl.glDrawArrays(GL_POINTS, 0, count)
            vao.release()
            vao.destroy()
            buf.destroy()
            _set_scalar(gl, prog, "uPointSize", 7.0)
        if self._box_drag_start is not None \
                and self._box_drag_current is not None:
            width, height = max(1, self.width()), max(1, self.height())
            def ndc(point):
                return (2.0 * point[0] / width - 1.0,
                        1.0 - 2.0 * point[1] / height, 0.0)
            a = ndc(self._box_drag_start)
            b = ndc(self._box_drag_current)
            corners = [a, (b[0], a[1], 0.0), b, (a[0], b[1], 0.0)]
            verts = []
            for i in range(4):
                verts += [*corners[i], 1.0, 0.75, 0.15,
                          *corners[(i + 1) % 4], 1.0, 0.75, 0.15]
            vao, buf, count = _line_vao(gl, verts)
            identity = QtGui.QMatrix4x4()
            prog.setUniformValue("uProj", identity)
            prog.setUniformValue("uView", identity)
            prog.setUniformValue("uModel", identity)
            vao.bind()
            gl.glDrawArrays(GL_LINES, 0, count)
            vao.release()
            vao.destroy()
            buf.destroy()
        prog.release()
        gl.glEnable(GL_DEPTH_TEST)

    def _ensure_gizmo_vao(self, mode, highlight=None):
        """One cached VAO per (mode, highlight) pair (T12/T13), built
        lazily from the unit-space geometry. The draw scales it via
        the model matrix, so the VAO never needs rebuilding; the
        highlight only changes the axis colors, so the plain VAO
        (highlight None) is byte-identical to T12's."""
        key = (mode, highlight)
        entry = self._gizmo_vaos.get(key)
        if entry is None:
            entry = _line_vao(self._gl, gizmo_lines(mode, highlight))
            self._gizmo_vaos[key] = entry
        return entry

    def _draw_gizmo(self, gl, proj, view):
        """The transform gizmo (T12) on the selected object: unit
        geometry scaled by gizmo_size(distance) — constant screen
        size — translated to the object's sampled world position
        (the translation column of its model matrix, so the gizmo
        follows the animation). Axes are world-aligned, except
        an edit session set to Local (M4), whose axes turn with
        the object. Depth test off for the gizmo only, so it is never
        hidden inside the object; the test is back on before this
        returns. The hovered handle (T13) draws from the brightened
        VAO; with no hover the draw is exactly T12's."""
        center = self._gizmo_center()
        if center is None:
            return
        cx, cy, cz = center
        size = gizmo_size(self.distance)
        # M4: the unit geometry is laid on the gizmo's own axes,
        # so a Local edit gizmo is drawn turned with the object.
        # World axes make this the old translate-and-scale exactly.
        axes = self._gizmo_axes()
        qm = QtGui.QMatrix4x4(
            axes["x"][0] * size, axes["y"][0] * size,
            axes["z"][0] * size, cx,
            axes["x"][1] * size, axes["y"][1] * size,
            axes["z"][1] * size, cy,
            axes["x"][2] * size, axes["y"][2] * size,
            axes["z"][2] * size, cz,
            0.0, 0.0, 0.0, 1.0)
        vao, _buf, count = self._ensure_gizmo_vao(self.gizmo_mode,
                                                  self._gizmo_hover)
        prog = self._programs["lines"]
        gl.glDisable(GL_DEPTH_TEST)
        prog.bind()
        prog.setUniformValue("uProj", proj)
        prog.setUniformValue("uView", view)
        prog.setUniformValue("uModel", qm)
        _set_scalar(gl, prog, "uAlpha", 1.0)
        _set_scalar(gl, prog, "uPointSize", 1.0)
        vao.bind()
        gl.glDrawArrays(GL_LINES, 0, count)
        vao.release()
        prog.release()
        gl.glEnable(GL_DEPTH_TEST)

    # -- picking ---------------------------------------------------------
    def _pick_ray(self, x, y):
        """(origin, unit direction) of the ray through pixel (x, y),
        or None when the projection cannot be inverted. Factored out
        of pick() in T13 so object picking, gizmo picking, and the
        drag math all shoot the same ray."""
        proj, view = self._matrices()
        combined = proj * view
        inv, ok = combined.inverted()
        if not ok:
            return None
        ndc_x = 2.0 * x / max(1, self.width()) - 1.0
        ndc_y = 1.0 - 2.0 * y / max(1, self.height())
        near = inv.map(QtGui.QVector3D(ndc_x, ndc_y, -1.0))
        far = inv.map(QtGui.QVector3D(ndc_x, ndc_y, 1.0))
        origin = (near.x(), near.y(), near.z())
        direction = (far.x() - near.x(), far.y() - near.y(),
                     far.z() - near.z())
        length = math.sqrt(sum(v * v for v in direction)) or 1.0
        return origin, tuple(v / length for v in direction)

    def pick(self, x, y):
        """Object id under pixel (x, y), or None. A light icon
        within its pixel radius wins first (C3: it draws over the
        scene, so it picks over it too); otherwise a ray against
        geometry boxes only."""
        if not self._scene or not self._scene.get("objects"):
            return None
        light_id = self._pick_light_icon(x, y)
        if light_id is not None:
            return light_id
        ray = self._pick_ray(x, y)
        if ray is None:
            return None
        origin, direction = ray
        eye = self.camera_position()
        best, best_dist = None, float("inf")
        for obj in self._geometry_objects():
            model = self._model_matrix(obj)
            inv_model = mat_inverse(model)
            local_o = apply_matrix(inv_model, origin)
            local_d_end = apply_matrix(
                inv_model,
                (origin[0] + direction[0], origin[1] + direction[1],
                 origin[2] + direction[2]))
            local_d = tuple(local_d_end[i] - local_o[i] for i in range(3))
            mn, mx = self._object_bounds(obj)
            t = ray_hits_aabb(local_o, local_d, mn, mx)
            if t is None:
                continue
            hit_local = tuple(local_o[i] + local_d[i] * t for i in range(3))
            hit_world = apply_matrix(model, hit_local)
            dist = math.sqrt(sum((hit_world[i] - eye[i]) ** 2
                                 for i in range(3)))
            if dist < best_dist:
                best, best_dist = obj["id"], dist
        return best

    def pick_gizmo(self, x, y):
        """(axis, mode) of the gizmo handle under pixel (x, y), or
        None. The handle geometry comes from the same constants the
        draw uses — GIZMO_MOVE_TIP for the arrow cylinder, GIZMO_RING_
        RADIUS for the rotate ring, GIZMO_SCALE_CUBE_CENTER/HALF for
        the scale cube — so the pick can never drift from what is
        drawn; GIZMO_PICK_TOLERANCE fattens the zero-width lines into
        grabbable handles. The closest hit wins, which is the handle
        facing the camera when two overlap. Nothing is pickable with
        no selection, or while the gizmo is suppressed for a render."""
        if not self._scene or not self.selected_id \
                or self._gizmo_suppressed:
            return None
        center = self._gizmo_center()
        if center is None:
            return None
        ray = self._pick_ray(x, y)
        if ray is None:
            return None
        origin, direction = ray
        size = gizmo_size(self.distance)
        tol = GIZMO_PICK_TOLERANCE * size
        best, best_t = None, float("inf")
        axes = self._gizmo_axes()
        for axis in ("x", "y", "z"):
            u = axes[axis]
            if self.gizmo_mode == "move":
                # One cylinder per arrow, centre to tip: it covers
                # the shaft and the cone (base radius 0.09 < 0.12).
                end = tuple(center[i] + u[i] * GIZMO_MOVE_TIP * size
                            for i in range(3))
                t = ray_vs_cylinder_segment(origin, direction, center,
                                            end, tol)
            elif self.gizmo_mode == "rotate":
                t = ray_vs_ring(origin, direction, center, u,
                                GIZMO_RING_RADIUS * size, tol)
            else:  # scale: the cube only, fattened by the tolerance.
                # Read in the gizmo's own axes, so a turned Local
                # cube is picked where it is drawn; world axes make
                # this the old world box.
                half = (GIZMO_SCALE_CUBE_HALF
                        + GIZMO_PICK_TOLERANCE) * size
                rel = tuple(origin[i] - center[i] for i in range(3))
                own_origin = tuple(
                    sum(rel[i] * axes[name][i] for i in range(3))
                    for name in ("x", "y", "z"))
                own_direction = tuple(
                    sum(direction[i] * axes[name][i] for i in range(3))
                    for name in ("x", "y", "z"))
                c = tuple(GIZMO_SCALE_CUBE_CENTER * size
                          if name == axis else 0.0
                          for name in ("x", "y", "z"))
                t = ray_hits_aabb(
                    own_origin, own_direction,
                    tuple(c[i] - half for i in range(3)),
                    tuple(c[i] + half for i in range(3)))
            if t is not None and t < best_t:
                best, best_t = axis, t
        if best is None:
            return None
        return best, self.gizmo_mode

    # -- gizmo dragging (T13) ------------------------------------------
    def _start_gizmo_drag(self, axis, x, y):
        """Arm a drag of `axis` in the current mode from pixel (x, y).
        Returns False when the drag plane cannot be built (the press
        ray runs parallel to it) — the caller then falls through to
        the orbit path. The drag plane is the ring's own plane for
        Rotate, and the plane through the gizmo centre perpendicular
        to the camera for Move and Scale. The start transform is the
        SAMPLED one at the current frame: that is what the user sees
        and what the gizmo sits on."""
        ray = self._pick_ray(x, y)
        center = self._gizmo_center()
        if ray is None or center is None:
            return False
        obj = next((o for o in self._scene["objects"]
                    if o["id"] == self.selected_id), None)
        if obj is None:
            return False
        origin, direction = ray
        axes = self._gizmo_axes()
        u = axes[axis]
        if self.gizmo_mode == "rotate":
            plane_point, plane_normal = center, u
        else:
            plane_point, plane_normal = center, self._view_dir()
        t = ray_vs_plane(origin, direction, plane_point, plane_normal)
        if t is None:
            return False
        grab = tuple(origin[i] + direction[i] * t for i in range(3))
        state = {"mode": self.gizmo_mode, "axis": axis,
                 "object_id": obj["id"],
                 "start": anim_mod.sample_object(self._scene, obj,
                                                 self._frame),
                 "center": center,
                 "plane_point": plane_point,
                 "plane_normal": plane_normal,
                 "axes": axes,
                 "grab_point": grab}
        if self.gizmo_mode == "rotate":
            _u, p, q = self._axis_frame(axes, axis)
            rel = tuple(grab[i] - center[i] for i in range(3))
            # Rotation accumulates wrapped per-step increments (not a
            # single wrapped total), so a drag past 180 degrees keeps
            # turning instead of snapping back.
            state["last_angle"] = math.atan2(
                sum(rel[i] * q[i] for i in range(3)),
                sum(rel[i] * p[i] for i in range(3)))
            state["total_deg"] = 0.0
        elif self.gizmo_mode == "scale":
            state["grab_distance"] = sum(
                (grab[i] - center[i]) * u[i] for i in range(3))
        if self._edit_object_id == obj["id"] \
                and self._edit_topology is not None:
            vertices = self._edit_topology.selected_vertices(
                self._edit_element_mode, self._edit_selection)
            if not vertices:
                return False
            model = self._model_matrix(obj)
            # M4 proportional: the shares are worked out once, from
            # the geometry as the drag found it, so a vertex never
            # changes its share by moving. Off, or a radius with
            # nothing in it, is the M1 selection alone.
            weights = {v: 1.0 for v in vertices}
            if self._proportional and self._proportional_radius > 0.0:
                weights = meshedit_mod.proportional_weights(
                    self._edit_topology, vertices,
                    self._proportional_radius)
            state.update({
                "edit": True,
                "edit_model": model,
                "edit_inverse": mat_inverse(model),
                "edit_start_mesh": copy.deepcopy(obj["mesh_data"]),
                "edit_start_revision": int(obj.get("mesh_revision", 0)),
                "edit_weights": weights,
                "edit_start_positions": {
                    v: self._edit_topology.vertex_positions[v]
                    for v in weights},
            })
        self._gizmo_drag = state
        # The dragged handle stays bright for the whole drag.
        self._gizmo_hover = axis
        # T14: the window snapshots the pre-drag scene now, so the
        # whole drag commits as one undo step on release.
        self.gizmo_drag_started.emit()
        self.update()
        return True

    def _apply_drag_value(self, group, idx, value):
        """Write one drag result into the object's base transform —
        and into the key on this frame when the track has one there.
        Keys override the base at their frames, so without the key
        write a drag on a keyed object would move the inspector
        numbers but not the object on screen. A drag never CREATES a
        key: at an interpolated frame it edits the base only, the
        same as the inspector does today."""
        state = self._gizmo_drag
        obj = next((o for o in self._scene["objects"]
                    if o["id"] == state["object_id"]), None)
        if obj is None:
            return
        obj[group][idx] = float(value)
        keys = anim_mod.get_keys(self._scene, obj["id"], group)
        if any(k[0] == self._frame for k in keys):
            anim_mod.set_key(self._scene, obj["id"], group, self._frame,
                             obj[group])

    def _apply_edit_drag(self, mode, axis, amount):
        """Apply one edit gizmo step from the drag's start geometry.

        The axes are the ones the drag started with, world or the
        object's own (M4), and the centre is the session pivot.
        Vertices go through the sampled model matrix, move, rotate,
        or scale around that world centre, then go back through the
        inverse model matrix. That keeps the result correct under
        object position, rotation, and non-uniform scale instead of
        pretending local and world axes are one. A proportional
        vertex takes its share of the whole movement, read from the
        start geometry, so the falloff is the same at every step.
        """
        state = self._gizmo_drag
        obj = self._object_by_id(state["object_id"])
        if obj is None or self._edit_topology is None:
            return
        u = state["axes"][axis]
        center = state["center"]
        identity = ((mode in ("move", "rotate") and abs(amount) < 1e-12)
                    or (mode == "scale" and abs(amount - 1.0) < 1e-12))
        changed = {}
        for vertex, local in state["edit_start_positions"].items():
            if identity:
                changed[vertex] = local
                continue
            start = apply_matrix(state["edit_model"], local)
            world = start
            if mode == "move":
                world = tuple(world[i] + u[i] * amount for i in range(3))
            elif mode == "rotate":
                rel = tuple(world[i] - center[i] for i in range(3))
                angle = math.radians(amount)
                cos_a, sin_a = math.cos(angle), math.sin(angle)
                cross = (u[1] * rel[2] - u[2] * rel[1],
                         u[2] * rel[0] - u[0] * rel[2],
                         u[0] * rel[1] - u[1] * rel[0])
                dot = sum(u[i] * rel[i] for i in range(3))
                world = tuple(
                    center[i] + rel[i] * cos_a + cross[i] * sin_a
                    + u[i] * dot * (1.0 - cos_a) for i in range(3))
            else:
                rel = tuple(world[i] - center[i] for i in range(3))
                along = sum(rel[i] * u[i] for i in range(3))
                world = tuple(world[i] + u[i] * (amount - 1.0) * along
                              for i in range(3))
            share = state.get("edit_weights", {}).get(vertex, 1.0)
            if share != 1.0:
                world = tuple(start[i] + (world[i] - start[i]) * share
                              for i in range(3))
            changed[vertex] = apply_matrix(state["edit_inverse"], world)

        # Every step starts from the exact pre-drag arrays. A drag
        # that returns to its start therefore restores the stored
        # normals and revision too, so the window's no-op check sees
        # a truly unchanged scene and pushes no undo step.
        obj["mesh_data"] = copy.deepcopy(state["edit_start_mesh"])
        obj["mesh_revision"] = state["edit_start_revision"]
        self._edit_topology.refresh_positions(obj["mesh_data"])
        if any(changed[v] != state["edit_start_positions"][v]
               for v in changed):
            self._edit_topology.set_vertex_positions(
                obj["mesh_data"], changed)
            obj["mesh_revision"] = state["edit_start_revision"] + 1
        self._mesh_buffer_versions[obj["id"]] = (
            self._mesh_buffer_versions.get(obj["id"], 0) + 1)
        self._inline_meshes.pop(obj["id"], None)
        self._edit_overlay_cache = None

    def _apply_gizmo_drag(self, x, y, shift=False):
        """One drag step for the pointer at pixel (x, y). Move: the
        ray meets the drag plane, the movement from the grab point
        projects onto the axis. Rotate: the angle around the axis
        from the grab point's position on the ring plane. Scale: the
        pointer's distance from the centre along the axis, as a ratio
        of the grab distance. Shift snaps the result (10 cm / 15
        degrees / 0.1). A ray parallel to the drag plane skips the
        step, keeping the last good value. Every step fires
        transform_changed, so the inspector follows live."""
        state = self._gizmo_drag
        if state is None:
            return
        ray = self._pick_ray(x, y)
        if ray is None:
            return
        origin, direction = ray
        t = ray_vs_plane(origin, direction, state["plane_point"],
                         state["plane_normal"])
        if t is None:
            return
        point = tuple(origin[i] + direction[i] * t for i in range(3))
        mode, axis = state["mode"], state["axis"]
        idx = ("x", "y", "z").index(axis)
        u = state["axes"][axis]
        if mode == "move":
            delta = sum((point[i] - state["grab_point"][i]) * u[i]
                        for i in range(3))
            if shift:
                delta = round(delta / GIZMO_SNAP_MOVE) * GIZMO_SNAP_MOVE
            if state.get("edit"):
                self._apply_edit_drag(mode, axis, delta)
            else:
                self._apply_drag_value(
                    "position", idx,
                    state["start"]["position"][idx] + delta)
        elif mode == "rotate":
            _u, p, q = self._axis_frame(state["axes"], axis)
            rel = tuple(point[i] - state["center"][i] for i in range(3))
            angle = math.atan2(sum(rel[i] * q[i] for i in range(3)),
                               sum(rel[i] * p[i] for i in range(3)))
            inc = angle - state["last_angle"]
            inc = (inc + math.pi) % (2.0 * math.pi) - math.pi
            state["last_angle"] = angle
            state["total_deg"] += math.degrees(inc)
            delta_deg = state["total_deg"]
            if shift:
                delta_deg = (round(delta_deg / GIZMO_SNAP_ROTATE)
                             * GIZMO_SNAP_ROTATE)
            if state.get("edit"):
                self._apply_edit_drag(mode, axis, delta_deg)
            else:
                self._apply_drag_value(
                    "rotation", idx,
                    state["start"]["rotation"][idx] + delta_deg)
        else:  # scale
            dist = sum((point[i] - state["center"][i]) * u[i]
                       for i in range(3))
            grab_dist = state["grab_distance"]
            ratio = (dist / grab_dist if abs(grab_dist) > 1e-6 else 1.0)
            if state.get("edit"):
                if shift:
                    ratio = round(ratio / GIZMO_SNAP_SCALE) \
                        * GIZMO_SNAP_SCALE
                self._apply_edit_drag(
                    mode, axis, max(ratio, GIZMO_MIN_SCALE))
            else:
                value = state["start"]["scale"][idx] * ratio
                if shift:
                    value = round(value / GIZMO_SNAP_SCALE) \
                        * GIZMO_SNAP_SCALE
                value = max(value, GIZMO_MIN_SCALE)
                self._apply_drag_value("scale", idx, value)
        if not state.get("edit"):
            self.transform_changed.emit()
        self.update()

    # -- mouse ------------------------------------------------------------
    def mousePressEvent(self, event):
        # A left press on a gizmo handle (T13) starts a drag — the
        # handle wins over object picking and over orbit, and no
        # press state is recorded, so the release cannot re-pick.
        if event.button() == QtCore.Qt.LeftButton:
            pos = event.position().toPoint()
            if self._knife_active:
                self._knife_click(pos.x(), pos.y())
                super().mousePressEvent(event)
                return
            hit = self.pick_gizmo(pos.x(), pos.y())
            if hit is not None and self._start_gizmo_drag(hit[0], pos.x(),
                                                          pos.y()):
                super().mousePressEvent(event)
                return
            if self._edit_object_id is not None and (
                    self._box_select_enabled
                    or event.modifiers() & QtCore.Qt.ControlModifier):
                self._box_drag_start = (pos.x(), pos.y())
                self._box_drag_current = (pos.x(), pos.y())
                self._box_drag_add = bool(
                    event.modifiers() & QtCore.Qt.ShiftModifier)
                self.update()
                super().mousePressEvent(event)
                return
        self._drag_button = event.button()
        self._drag_pos = event.position().toPoint()
        self._press_pos = event.position().toPoint()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        pos = event.position().toPoint()
        if self._gizmo_drag is not None:
            shift = bool(event.modifiers() & QtCore.Qt.ShiftModifier)
            self._apply_gizmo_drag(pos.x(), pos.y(), shift)
            super().mouseMoveEvent(event)
            return
        if self._box_drag_start is not None:
            self._box_drag_current = (pos.x(), pos.y())
            self.update()
            super().mouseMoveEvent(event)
            return
        if self._drag_pos is None:
            # No button held: hover-pick the gizmo (T13) so the
            # handle under the pointer brightens.
            hit = self.pick_gizmo(pos.x(), pos.y())
            hover = hit[0] if hit is not None else None
            if hover != self._gizmo_hover:
                self._gizmo_hover = hover
                self.update()
            super().mouseMoveEvent(event)
            return
        dx, dy = pos.x() - self._drag_pos.x(), pos.y() - self._drag_pos.y()
        self._drag_pos = pos
        if self._drag_button == QtCore.Qt.LeftButton:
            self.azimuth = (self.azimuth - dx * 0.5) % 360.0
            self.elevation = max(-89.0, min(89.0, self.elevation + dy * 0.5))
            self.update()
        elif self._drag_button in (QtCore.Qt.RightButton,
                                   QtCore.Qt.MiddleButton):
            self._pan(dx, dy)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._gizmo_drag is not None \
                and event.button() == QtCore.Qt.LeftButton:
            # End of a gizmo drag (T13): no re-pick — the press never
            # selected anything, and the object under the handle is
            # not the user's target. T14: the window commits the
            # live-edit snapshot as one undo step (skipped when the
            # drag changed nothing — a press with no movement).
            self._gizmo_drag = None
            self._gizmo_hover = None
            self.gizmo_drag_finished.emit()
            self.update()
            super().mouseReleaseEvent(event)
            return
        if self._box_drag_start is not None \
                and event.button() == QtCore.Qt.LeftButton:
            pos = event.position().toPoint()
            self.box_select_edit(
                self._box_drag_start[0], self._box_drag_start[1],
                pos.x(), pos.y(), add=self._box_drag_add)
            self._box_drag_start = None
            self._box_drag_current = None
            self.update()
            super().mouseReleaseEvent(event)
            return
        if (self._press_pos is not None
                and event.button() == QtCore.Qt.LeftButton):
            moved = (event.position().toPoint() - self._press_pos).manhattanLength()
            if moved < 5:
                pos = event.position().toPoint()
                if self._edit_object_id is not None:
                    self.select_edit_element_at(
                        pos.x(), pos.y(),
                        add=bool(event.modifiers()
                                 & QtCore.Qt.ShiftModifier))
                else:
                    picked = self.pick(pos.x(), pos.y())
                    self.selected_id = picked
                    self.object_selected.emit(picked or "")
                self.update()
        self._drag_button = None
        self._drag_pos = None
        self._press_pos = None
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event):
        # The pointer left the viewport: drop the hover highlight.
        if self._gizmo_hover is not None:
            self._gizmo_hover = None
            self.update()
        super().leaveEvent(event)

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120.0
        if steps:
            self.distance *= 1.1 ** (-steps)
            self.distance = max(self.span() * 0.15,
                                min(self.span() * 30.0, self.distance))
            self.update()
        super().wheelEvent(event)


