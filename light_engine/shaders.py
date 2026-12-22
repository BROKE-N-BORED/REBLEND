"""GLSL shader sources for the OpenGL 3.3 Core renderer (T1).

Six programs, all GLSL 330:

- ``pbr_lite``: the object program. Per-fragment Cook-Torrance PBR
  (GGX distribution, Schlick Fresnel, Smith geometry) with every
  visible sun, point, spot, disc, and sphere light + ambient (C3/C6; the
  fragment source is generated for the exact visible-light count,
  so Reblend imposes no light cap and never drops one silently),
  roughness/metalness response, procedural texture sampling,
  analytic film looks and exposure (T4/C4), one shadow map from the
  designated shadow light (T5; SH2 filtering, SH3 slope-scaled
  and normal-offset bias), and the seven image PBR maps
  (TX — base colour, normal, roughness, metalness, AO, alpha cutout,
  emissive), every one gated on its own flag uniform so a material
  with no maps runs the original math in the original order and
  renders pixel-identical. TX2 adds the procedural styles' generated
  surface detail (a normal and a roughness image baked from the same
  pattern grid as the colour) on units 9-10, behind its own flags
  the same way: it samples wherever the style's colour sampled, a
  user's image map overrides it role by role, and a material with
  no style changes no pixel.
- ``depth``: vertex-only program for the shadow pass (T5). Renders
  the scene from the shadow light's viewpoint into the depth map; the
  FBO has no color attachment, so the fragment shader is empty.
  Its position attribute is at location 0, the same index the
  object VAOs were built with — a different location would draw
  garbage in the shadow pass.
- ``lines``: color-only program for the grid, axes, and selection box
  (and the gizmo, in a later task).
- ``points``: point sprites with size attenuation and a per-particle
  alpha attribute (T17, location 3) for opacity over life. The
  viewport draws live particles with it: one merged VBO, two draw
  calls by blend mode (alpha for smoke/dust/snow, additive for
  fire/sparks).
- ``contact``: the AO contact-shadow quad (a radial multiply
  falloff; the viewport draws one per resting object, after the
  shaded objects and before the particles).
- ``solid_matcap``: the two cheap viewport modes (SHD) in one
  program, picked by a mode uniform. Solid is flat-lit from the
  face normal the fragment derivatives give, in the object's base
  colour, with no texture, shadow, or scene light read at all.
  Matcap maps the view-space normal into a procedural studio
  gradient computed in the shader — no image asset ships or loads.
  Wireframe needs no new program: the lines program draws it.

The sources are plain strings (``pbr_lite_frag(count)`` generates the
one count-sized source; ``PBR_LITE_FRAG`` remains its 3-light form)
so they can be inspected and tested without Qt. Compiling needs a
current GL context; the compile helpers import Qt locally and raise
ShaderError with the driver's log
on failure — the viewport shows that message plainly and refuses to
guess.
"""
from __future__ import annotations

# -- pbr_lite -------------------------------------------------------------
# Attributes match the viewport's interleaved VBO layout: position (0),
# normal (1), uv (2). Units are cm, z-up, lights in world space.

PBR_LITE_VERT = """#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUV;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;
uniform mat3 uNormalMatrix;
uniform mat4 uLightSpace;

out vec3 vWorldPos;
out vec3 vNormal;
out vec2 vUV;
out vec4 vLightSpacePos;
out vec3 vLocalPos;

void main() {
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vWorldPos = worldPos.xyz;
    vNormal = uNormalMatrix * aNormal;
    vUV = aUV;
    // Position in the shadow light's clip space, for the shadow test.
    vLightSpacePos = uLightSpace * worldPos;
    // Object-local position in cm (PO4): the layout transform
    // samples the pattern from the surface itself, in real size,
    // so it needs the position before the model matrix (and before
    // the object's scale — sizes are exact on unscaled objects).
    vLocalPos = aPos;
    gl_Position = uProj * uView * worldPos;
}
"""

# The fragment source is a template only at its two light seams
# (C3): pbr_lite_frag() below fills the uniform declarations and
# the light loop for an exact visible-light count. Everything else
# -- materials, maps, layouts, wear, ambient, environment, and the
# tone curve -- is this one shared text, so a recompiled light
# count can never drift into a second material renderer.
_PBR_LITE_FRAG_TEMPLATE = """#version 330 core
in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vUV;
in vec4 vLightSpacePos;
in vec3 vLocalPos;

uniform vec3 uBaseColor;
uniform float uRoughness;
uniform float uMetalness;
uniform sampler2D uTex;
uniform int uUseTexture;
uniform vec3 uAmbient;
__LIGHT_UNIFORMS__
uniform vec3 uViewPos;
uniform float uExposure;
uniform int uLook;
__SHADOW_SAMPLER__
uniform mat4 uLightSpace;
uniform int uUseShadow;
uniform float uShadowBias;
uniform int uLayoutMode;
uniform vec2 uLayoutSize;
uniform vec4 uWearA;
uniform vec3 uWearB;
// Image maps (TX): one sampler + one flag per role, on texture units
// 2-8 (the procedural texture keeps 0, the shadow map keeps 1). The
// flags are what keep a map-less material pixel-identical: every map
// change below sits behind its flag, the flags are uniforms, and the
// variables the maps feed start at exactly the values the original
// math used. One UV transform is shared by every map, so a painted
// set stays in register; uMapRotation arrives in radians.
uniform sampler2D uMapBaseColor;
uniform sampler2D uMapNormal;
uniform sampler2D uMapRoughness;
uniform sampler2D uMapMetalness;
uniform sampler2D uMapAO;
uniform sampler2D uMapAlpha;
uniform sampler2D uMapEmissive;
uniform int uHasBaseColorMap;
uniform int uHasNormalMap;
uniform int uHasRoughnessMap;
uniform int uHasMetalnessMap;
uniform int uHasAOMap;
uniform int uHasAlphaMap;
uniform int uHasEmissiveMap;
uniform vec2 uMapOffset;
uniform vec2 uMapScale;
uniform float uMapRotation;
uniform float uAlphaCutoff;
uniform float uEmissiveStrength;
// Generated procedural detail (TX2): the style's own normal and
// roughness images, baked from the pattern grid that coloured it
// (textures.py), on units 9 and 10. One flag a role, and the flags
// are only ever raised while the style itself is the albedo — a
// base colour map replaces the style whole, and a user's normal or
// roughness map overrides that role's generated detail. The gates
// below say all of that again in the shader, so no caller can raise
// a flag into a material the detail does not belong on.
uniform sampler2D uProcNormal;
uniform sampler2D uProcRoughness;
uniform int uUseProceduralNormal;
uniform int uUseProceduralRoughness;

out vec4 FragColor;

const float PI = 3.14159265359;

// Cook-Torrance BRDF, T4. GGX normal distribution, Schlick Fresnel,
// Smith geometry (Schlick-GGX both ways). Diffuse is energy-
// conserving: what the Fresnel term reflects cannot also diffuse,
// and metals get no diffuse at all. The output runs through the
// fitted ACES curve, so highlights roll off instead of clipping.
float distributionGGX(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float NdotH2 = NdotH * NdotH;
    float denom = NdotH2 * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom);
}

float geometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / (NdotV * (1.0 - k) + k);
}

float geometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
    float NdotV = max(dot(N, V), 0.0);
    float NdotL = max(dot(N, L), 0.0);
    return geometrySchlickGGX(NdotV, roughness)
         * geometrySchlickGGX(NdotL, roughness);
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// Fitted ACES tone-mapping curve (Narkowicz). Maps HDR light to
// [0, 1] with a filmic shoulder: midtones lift slightly, bright
// highlights compress instead of clipping to white.
vec3 aces(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

// Film looks (C4), all analytic and all fed the same exposed
// scene colour. No LUT or image asset is loaded. The renderer
// has never had a full linear-to-display pipeline (see the image
// map note below), so these are honest look operators over the
// colour Reblend already shades, not a claim of another app's
// whole colour management. ACES above is untouched: at exposure
// 1.0 the default branch is the old expression and old pixels.
//
// AgX-like: an inset matrix pulls the primaries in, a log2
// encoding holds about 16.5 stops, one sigmoid polynomial makes
// the film shoulder, and the outset matrix restores ordinary
// colour. A hot saturated colour therefore travels toward white
// instead of keeping one clipped channel and two dark ones.
vec3 agxLike(vec3 x) {
    x = max(x, vec3(0.0));
    x = vec3(
        dot(x, vec3(0.842479, 0.078434, 0.079224)),
        dot(x, vec3(0.042328, 0.878469, 0.079166)),
        dot(x, vec3(0.042376, 0.078434, 0.879143)));
    x = clamp((log2(max(x, vec3(1e-10))) + 12.47393) / 16.499999,
              0.0, 1.0);
    vec3 x2 = x * x;
    vec3 x4 = x2 * x2;
    x = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4
      - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
    x = vec3(
        dot(x, vec3(1.196879, -0.098021, -0.099030)),
        dot(x, vec3(-0.052897, 1.151903, -0.098961)),
        dot(x, vec3(-0.052972, -0.098043, 1.151074)));
    return clamp(x, 0.0, 1.0);
}

// PBR Neutral: colour at or below the 0.8 knee is returned
// exactly, hue and saturation included. Past it only the peak
// takes a smooth shoulder whose slope is still 1 at the knee;
// every channel scales with that peak, then the brightest colour
// eases toward white in proportion to what the shoulder removed.
vec3 pbrNeutral(vec3 x) {
    x = max(x, vec3(0.0));
    float peak = max(x.r, max(x.g, x.b));
    if (peak <= 0.8) {
        return x;
    }
    float shoulder = 1.0 - 0.04 / (peak - 0.6);
    x *= shoulder / peak;
    float towardWhite = 1.0
        - 1.0 / (0.15 * (peak - shoulder) + 1.0);
    return clamp(mix(x, vec3(shoulder), towardWhite), 0.0, 1.0);
}

// False Color is a light meter, not a look: luminance in stops
// around 0.18 middle grey. Black is no light, purple and blue
// are deep shadow, cyan is dark, green is the middle, yellow and
// orange are bright, red and magenta are near clipping, and
// white is five stops or more over middle grey.
vec3 falseColor(vec3 x) {
    float luminance = dot(max(x, vec3(0.0)),
                          vec3(0.2126, 0.7152, 0.0722));
    if (luminance <= 0.0) {
        return vec3(0.0);
    }
    float stops = log2(luminance / 0.18);
    if (stops < -5.0) { return vec3(0.25, 0.0, 0.5); }
    if (stops < -3.0) { return vec3(0.0, 0.0, 1.0); }
    if (stops < -1.0) { return vec3(0.0, 1.0, 1.0); }
    if (stops < 1.0) { return vec3(0.0, 0.8, 0.0); }
    if (stops < 2.0) { return vec3(1.0, 1.0, 0.0); }
    if (stops < 3.0) { return vec3(1.0, 0.5, 0.0); }
    if (stops < 4.0) { return vec3(1.0, 0.0, 0.0); }
    if (stops < 5.0) { return vec3(1.0, 0.0, 1.0); }
    return vec3(1.0);
}

// scene.py's FILM_LOOKS order. A uniform branch, so changing the
// look recompiles nothing and rebuilds no buffer or shadow map.
vec3 applyLook(vec3 x) {
    // Stored stops have no Reblend ends. This only keeps a wild
    // typed exposure inside finite shader arithmetic, far past
    // where every look has already reached white.
    x = clamp(x, 0.0, 1000000.0);
    if (uLook == 0) {
        return clamp(x, 0.0, 1.0);
    }
    if (uLook == 2) {
        return agxLike(x);
    }
    if (uLook == 3) {
        return pbrNeutral(x);
    }
    if (uLook == 4) {
        return falseColor(x);
    }
    return aces(x);
}

__SHADOW_FACTOR__

// Layouts (PO4): when a layout is active, the pattern is sampled
// from the object's own surface in real centimetres instead of the
// mesh UVs, so a 12 cm board is 12 cm on any object. The face
// plane comes from the derivative face normal (cross of the
// position derivatives), which is robust for smooth-shaded objects
// where the interpolated normal varies across the face. Solid
// (mode 0) never reaches this code — the vUV path runs exactly as
// before, so existing renders are pixel-identical. Modes are the
// LAYOUT_SHADER_MODES values in textures.py. The branch on
// uLayoutMode is uniform (the mode is a uniform), so the
// derivatives inside are well-defined. Sizes are guarded against
// zero — a stored zero must never divide. The gap between pieces
// is 0.5 cm darkened on each piece's edge (LAYOUT_GAP_CM), so a
// joint reads about 1 cm wide; the joint darkens the albedo to
// 45% at the seam.

float layoutHash(vec2 p) {
    // A stable per-piece id hash in [0, 1): adjacent pieces sample
    // the pattern at different offsets, so the grain varies.
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

float layoutEdge(float f, float w) {
    // 0 at the piece edge, 1 a distance w inside: the joint line.
    return smoothstep(0.0, w, f) * smoothstep(1.0, 1.0 - w, f);
}

// The herringbone staircase lattice: pieces L long, w wide, at 90
// degrees in a zigzag chain. Motif H [0,L]x[0,w], V [L,L+w]x[0,L],
// lattice b1=(L,L), b2=(w,-w). The indices are derived, not looped:
// for H the row is pinned by the y-range, for V the column by the
// x-range, and i comes from s=(x+y)/2L — only floor(s)-1 and
// floor(s) can match. Returns (sample u, sample v, gap factor,
// piece id hash). The sample runs along the grain, so H pieces
// sample (ly, lx) and V pieces (lx, ly) — the pattern's v axis is
// the grain direction. The Python version in textures.py
// (_staircase_piece) is the same math, proven by a dense-grid
// coverage check.
vec4 layoutStaircase(vec2 p, float L, float w) {
    float s = (p.x + p.y) / (2.0 * L);
    float base = floor(s);
    for (int k = 0; k < 2; k++) {
        float i = base - 1.0 + float(k);
        // H candidate: cy in (y-w, y] congruent to iL mod w.
        float cy = p.y - mod(p.y - i * L, w);
        float j = round((i * L - cy) / w);
        cy = i * L - j * w;
        float cx = i * L + j * w;
        if (cx <= p.x && p.x < cx + L && cy <= p.y && p.y < cy + w) {
            float lx = p.x - cx;
            float ly = p.y - cy;
            float edge = layoutEdge(lx / L, 0.5 / L)
                       * layoutEdge(ly / w, 0.5 / w);
            float id = layoutHash(vec2(i, j));
            return vec4(ly / 100.0 + id, lx / 100.0 + id * 0.37,
                        mix(0.45, 1.0, edge), id);
        }
        // V candidate: cx in (x-w, x] congruent to iL+L mod w.
        cx = p.x - mod(p.x - (i * L + L), w);
        j = round((cx - i * L - L) / w);
        cx = i * L + j * w + L;
        cy = i * L - j * w;
        if (cx <= p.x && p.x < cx + w && cy <= p.y && p.y < cy + L) {
            float lx = p.x - cx;
            float ly = p.y - cy;
            float edge = layoutEdge(lx / w, 0.5 / w)
                       * layoutEdge(ly / L, 0.5 / L);
            float id = layoutHash(vec2(i, j) + vec2(0.5, 0.0));
            return vec4(lx / 100.0 + id, ly / 100.0 + id * 0.37,
                        mix(0.45, 1.0, edge), id);
        }
    }
    // Unreachable: the lattice tiles the plane. Fall back to the
    // plain position so a driver rounding quirk still renders.
    return vec4(p.x / 100.0, p.y / 100.0, 1.0, 0.0);
}

// Layout sample: maps a surface point (in object-local cm) to the
// texture sample coordinate and a gap factor, as (u, v, gap).
vec3 layoutSample(vec3 localPos, int mode, vec2 size) {
    float w = max(size.x, 1.0);
    float L = max(size.y, 1.0);
    vec3 fn = normalize(cross(dFdx(localPos), dFdy(localPos)));
    vec3 a = abs(fn);
    vec2 p;
    if (a.x >= a.y && a.x >= a.z) {
        p = vec2(localPos.y, localPos.z);
    } else if (a.y >= a.z) {
        p = vec2(localPos.x, localPos.z);
    } else {
        p = vec2(localPos.x, localPos.y);
    }
    if (mode == 6) {
        // Tile: no cell transform — the baked tile (brick bonds)
        // repeats at real-world size, one tile per metre.
        return vec3(p / 100.0, 1.0);
    }
    if (mode == 3) {
        // Chevron: the staircase in 45-degree-rotated coordinates,
        // so the rectangles become mitred parallelograms.
        float c = 0.7071067811865476;
        vec2 r = vec2((p.x - p.y) * c, (p.x + p.y) * c);
        vec4 st = layoutStaircase(r, L, w);
        return vec3(st.xy, st.z);
    }
    if (mode == 4) {
        vec4 st = layoutStaircase(p, L, w);
        return vec3(st.xy, st.z);
    }
    if (mode == 5) {
        // Slabs: a plain grid, w by L.
        vec2 cell = vec2(mod(p.x, w), mod(p.y, L));
        vec2 id = vec2(floor(p.x / w), floor(p.y / L));
        float h = layoutHash(id);
        float h2 = layoutHash(id + vec2(13.7, 7.1));
        float edge = layoutEdge(cell.x / w, 0.5 / w)
                   * layoutEdge(cell.y / L, 0.5 / L);
        return vec3(cell.x / 100.0 + h, cell.y / 100.0 + h2,
                    mix(0.45, 1.0, edge));
    }
    if (mode == 2) {
        // Blocks: squares of side L, each holding parallel pieces
        // w wide; the pieces run along x in even blocks and along y
        // in odd blocks (a checkerboard of orientations). Parquet
        // and basket weave share this mode with different sizes.
        vec2 b = vec2(floor(p.x / L), floor(p.y / L));
        vec2 local = vec2(mod(p.x, L), mod(p.y, L));
        float orient = mod(b.x + b.y, 2.0);
        float edge;
        vec2 q;
        if (orient < 0.5) {
            float strip = floor(local.y / w);
            float ly = local.y - strip * w;
            float h = layoutHash(b * 7.0 + vec2(strip, 0.0));
            float h2 = layoutHash(b * 7.0 + vec2(strip, 3.0));
            edge = layoutEdge(local.x / L, 0.5 / L)
                 * layoutEdge(ly / w, 0.5 / w);
            q = vec2(ly / 100.0 + h, local.x / 100.0 + h2);
        } else {
            float strip = floor(local.x / w);
            float lx = local.x - strip * w;
            float h = layoutHash(b * 7.0 + vec2(strip, 1.0));
            float h2 = layoutHash(b * 7.0 + vec2(strip, 4.0));
            edge = layoutEdge(lx / w, 0.5 / w)
                 * layoutEdge(local.y / L, 0.5 / L);
            q = vec2(lx / 100.0 + h, local.y / 100.0 + h2);
        }
        return vec3(q, mix(0.45, 1.0, edge));
    }
    // Mode 1 (boards, and strip as narrow boards): rows w tall,
    // each row offset by half a board length on alternate rows, so
    // the joints stagger. Grain runs along the board: the sample's
    // v axis is the position along the length.
    float row = floor(p.y / w);
    float shift = (mod(row, 2.0) == 0.0) ? 0.0 : 0.5 * L;
    float x = p.x + shift;
    float col = floor(x / L);
    float lx = x - col * L;
    float ly = p.y - row * w;
    vec2 id = vec2(col, row);
    float h = layoutHash(id);
    float h2 = layoutHash(id + vec2(13.7, 7.1));
    float edge = layoutEdge(lx / L, 0.5 / L)
               * layoutEdge(ly / w, 0.5 / w);
    return vec3(ly / 100.0 + h, lx / 100.0 + h2,
                mix(0.45, 1.0, edge));
}

// Wear (PO5): weather and age overlays — dirt, grime, edge wear,
// rust, moss, wetness, cracks. Procedural masks in the fragment
// shader, noise-based, placed where they gather as far as the
// shader can tell: dirt settles on up-facing surfaces, grime in
// shaded low spots, moss on damp up-facing patches, rust in
// clustered patches, edge wear as a bright speckle on exposed
// faces, wetness darkening and smoothing the surface, cracks as
// a Voronoi edge field at the stored spacing in cm (polygonal
// fissures, the way stone and concrete actually crack). HONEST
// SCOPE: true edge/cavity placement needs curvature data Reblend
// does not carry, so the v1 masks are noise + height/angle based
// — they read as weathering, not as measured wear. The uniforms
// are packed by textures.wear_uniforms: uWearA is (dirt, grime,
// edge wear, rust) as 0-1 fractions, uWearB is (moss, wetness,
// crack spacing in cm). All wear is gated on the uniforms in
// main(): when every wear value is 0 the block never runs, so
// wear at 0% costs nothing and changes no pixel. The gate is
// uniform (uniforms only), so the derivatives inside are
// well-defined, the same as the layout branch.

float wearHash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

float wearNoise(vec2 p) {
    // Smooth value noise in [0, 1]: bilinear over a hashed grid.
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = wearHash(i);
    float b = wearHash(i + vec2(1.0, 0.0));
    float c = wearHash(i + vec2(0.0, 1.0));
    float d = wearHash(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

vec2 wearFacePlane(vec3 localPos) {
    // The surface point in object-local cm on its dominant face
    // plane — the same projection layoutSample uses, so the wear
    // masks line up with the laid pattern.
    vec3 fn = normalize(cross(dFdx(localPos), dFdy(localPos)));
    vec3 a = abs(fn);
    if (a.x >= a.y && a.x >= a.z) {
        return vec2(localPos.y, localPos.z);
    } else if (a.y >= a.z) {
        return vec2(localPos.x, localPos.z);
    }
    return vec2(localPos.x, localPos.y);
}

float wearCrack(vec2 p, float spacing) {
    // Voronoi edge field at the crack spacing: the fragment is
    // on a fissure when the two nearest cell points are almost
    // equidistant. Returns 1 on a crack line, 0 away from one,
    // over a ~0.6 cm wide line. Cell points are jittered by
    // their cell hash, so the fissures wander instead of
    // gridding. Only called with spacing > 0.
    vec2 g = p / spacing;
    vec2 cell = floor(g);
    vec2 f = fract(g);
    float f1 = 8.0;
    float f2 = 8.0;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            vec2 n = vec2(float(i), float(j));
            vec2 off = vec2(wearHash(cell + n),
                            wearHash(cell + n + vec2(11.1, 5.7)));
            float d = length(n + off - f);
            if (d < f1) {
                f2 = f1;
                f1 = d;
            } else if (d < f2) {
                f2 = d;
            }
        }
    }
    return 1.0 - smoothstep(0.0, 0.6 / spacing, f2 - f1);
}

void applyWear(inout vec3 albedo, inout float roughness, vec3 N) {
    // The wear overlay itself. Dirt darkens toward brown, grime
    // darkens toward grey, edge wear lightens toward pale,
    // rust tints orange-brown and roughens, moss tints green,
    // wetness darkens and smooths, cracks darken along the
    // fissure lines. Each mask is a noise field shaped by the
    // face angle (up is N.z — the world is z-up) and, for the
    // low-gathering kinds, by the local height. The albedo
    // changes land before the Fresnel term is computed in main,
    // so a worn metal reflects its worn colour.
    vec2 p = wearFacePlane(vLocalPos);
    float up = N.z;
    float blotch = wearNoise(p / 30.0);
    float fine = wearNoise(p / 8.0 + vec2(13.7, 7.1));
    float dirtMask = blotch * (0.4 + 0.6 * smoothstep(-0.2, 0.8, up));
    albedo = mix(albedo, albedo * vec3(0.45, 0.33, 0.20),
                 uWearA.x * dirtMask * 0.8);
    float grimeMask = fine * (0.35 + 0.65 * smoothstep(0.3, -0.9, up));
    albedo *= 1.0 - 0.45 * uWearA.y * grimeMask;
    float edgeMask = fine * smoothstep(0.2, 0.9, up);
    albedo = mix(albedo, vec3(0.85), uWearA.z * edgeMask * 0.35);
    float rustMask = smoothstep(0.45, 0.75, blotch)
                   * smoothstep(0.35, 0.7, fine);
    albedo = mix(albedo, vec3(0.48, 0.22, 0.08),
                 uWearA.w * rustMask * 0.85);
    roughness = mix(roughness, 1.0, uWearA.w * rustMask * 0.5);
    float mossMask = blotch * smoothstep(0.0, 0.7, up)
                   * (0.5 + 0.5 * fine);
    albedo = mix(albedo, vec3(0.24, 0.48, 0.16),
                 uWearB.x * mossMask * 0.9);
    float wetMask = 0.35 + 0.65 * blotch;
    albedo *= 1.0 - 0.3 * uWearB.y * wetMask;
    roughness *= 1.0 - 0.65 * uWearB.y * wetMask;
    if (uWearB.z > 0.0) {
        albedo *= 1.0 - 0.55 * wearCrack(p, uWearB.z);
    }
}

// Image maps (TX). Colour maps (base colour, emissive) are sRGB
// pictures and decode to linear light; data maps (normal, roughness,
// metalness, AO, alpha) are measurements whose stored numbers are
// the values, read raw. HONEST SCOPE: the rest of this renderer is
// not a full linear pipeline — the flat base colour and the
// procedural textures are used as stored, and the ACES output is not
// re-encoded to sRGB — so a decoded map reads darker than the same
// colour picked flat. Decoding is still the right call for a painted
// set (its midtones light the way the painter lit them), and the
// flat colours keep their exact old pixels.

vec3 srgbToLinear(vec3 c) {
    // The sRGB electro-optical transfer function itself, not a
    // 2.2-gamma stand-in: a straight line near black, the 2.4 power
    // curve above it.
    return mix(c / 12.92,
               pow((c + 0.055) / 1.055, vec3(2.4)),
               step(vec3(0.04045), c));
}

vec2 mapUV() {
    // The shared transform: centre on (0.5, 0.5), scale (the tile
    // count), rotate about that centre, then offset. The sample
    // coordinates turn by the negative angle so a positive stored
    // rotation turns the image itself anticlockwise in UV space,
    // the way the number reads. Repeat wrapping on every map makes
    // a scale past 1 tile and an offset past 1 wrap, with no edge.
    vec2 uv = (vUV - 0.5) * uMapScale;
    float c = cos(uMapRotation);
    float s = sin(uMapRotation);
    uv = vec2(uv.x * c + uv.y * s, -uv.x * s + uv.y * c);
    return uv + 0.5 + uMapOffset;
}

vec3 perturbNormal(vec3 N, vec2 uv, vec3 tangentNormal) {
    // Normal mapping with no stored tangents: the tangent frame is
    // solved per fragment from how the world position and the UVs
    // both move across the screen (the cotangent-frame method), so
    // the tangents are the mesh's real UV directions on this very
    // triangle — imported meshes, primitives, and edited meshes all
    // work with no tangent data to build, store, or go stale. The
    // flag gating the call is a uniform, so the derivatives are
    // well-defined. Degenerate cases keep the geometric normal: a
    // triangle whose UVs collapse to a line or a point (a zero
    // determinant), a tangent that vanishes against the normal, or
    // a texel that decodes to no direction at all.
    if (dot(tangentNormal, tangentNormal) < 1e-12) {
        return N;
    }
    vec3 dPdx = dFdx(vWorldPos);
    vec3 dPdy = dFdy(vWorldPos);
    vec2 dUVdx = dFdx(uv);
    vec2 dUVdy = dFdy(uv);
    float det = dUVdx.x * dUVdy.y - dUVdy.x * dUVdx.y;
    if (abs(det) < 1e-12) {
        return N;
    }
    vec3 T = (dPdx * dUVdy.y - dPdy * dUVdx.y) / det;
    vec3 B = (dPdy * dUVdx.x - dPdx * dUVdy.x) / det;
    // Square the frame up against the (possibly smooth) shading
    // normal: T perpendicular to N, B perpendicular to both. B
    // keeps its own solved direction rather than coming from a
    // cross product, so a mirrored UV island lights mirrored,
    // the way its painted normal map expects.
    T -= N * dot(N, T);
    if (dot(T, T) < 1e-12) {
        return N;
    }
    T = normalize(T);
    B -= N * dot(N, B) + T * dot(T, B);
    B = dot(B, B) < 1e-12 ? cross(N, T) : normalize(B);
    return normalize(T * tangentNormal.x + B * tangentNormal.y
                     + N * tangentNormal.z);
}

void main() {
    vec3 N = normalize(vNormal);
    // Two-sided lighting, as the fixed-function renderer had: back
    // faces (the inside of an open shape) light with a flipped normal.
    if (!gl_FrontFacing) {
        N = -N;
    }
    // The surface's own normal, before any map bends N (SH3): the
    // shadow bias and normal offset belong to the real geometry,
    // so a painted bump never wobbles a shadow edge.
    vec3 geometricNormal = N;
    vec3 albedo = uBaseColor;
    // Image maps (TX). Every value a map can feed starts at exactly
    // what the original math used — metalness the uniform, AO 1,
    // emissive black, no cutout — and only a raised flag changes
    // one, so a material with no maps renders pixel-identical. All
    // the maps sample before the cutout discard: the normal frame
    // needs screen-space derivatives, and derivatives after a
    // discard in the same quad are not the driver's to promise.
    float metalness = uMetalness;
    float ao = 1.0;
    vec3 emissive = vec3(0.0);
    float cutout = 1.0;
    int hasMaps = uHasBaseColorMap + uHasNormalMap + uHasRoughnessMap
                + uHasMetalnessMap + uHasAOMap + uHasAlphaMap
                + uHasEmissiveMap;
    vec2 mUV = hasMaps > 0 ? mapUV() : vUV;
    // Where the procedural style sampled (TX2), so its generated
    // detail lands in register with its colour: the mesh UVs for
    // solid, the layout's own coordinates for boards, slabs, and
    // bonds. Only the style branch below writes it, and only the
    // detail gates read it.
    vec2 procUV = vUV;
    float baseAlpha = 1.0;
    if (uHasBaseColorMap == 1) {
        // A base colour map replaces the albedo outright — it is not
        // tinted by uBaseColor (the stored grey would wash every
        // painted set towards grey) and the procedural style is
        // ignored while it is present. Its alpha rides along for the
        // cutout below.
        vec4 baseTex = texture(uMapBaseColor, mUV);
        albedo = srgbToLinear(baseTex.rgb);
        baseAlpha = baseTex.a;
    } else if (uUseTexture == 1) {
        // The procedural textures already carry the base color.
        // A layout (mode != 0) resamples from the surface in real
        // centimetres and darkens the joints; solid (mode 0) uses
        // the mesh UVs exactly as before.
        if (uLayoutMode == 0) {
            albedo = texture(uTex, vUV).rgb;
        } else {
            vec3 lay = layoutSample(vLocalPos, uLayoutMode, uLayoutSize);
            procUV = lay.xy;
            albedo = texture(uTex, lay.xy).rgb * lay.z;
        }
    }
    if (uHasNormalMap == 1) {
        // Tangent-space, OpenGL convention (green up), the way PBR
        // sets ship for this API; raw numbers, never sRGB-decoded.
        N = perturbNormal(N, mUV,
                          texture(uMapNormal, mUV).rgb * 2.0 - 1.0);
    } else if (uUseProceduralNormal == 1 && uUseTexture == 1
               && uHasBaseColorMap == 0) {
        // The style's generated relief (TX2), through the same
        // derivative tangent frame a painted normal map uses, at
        // the coordinates the colour sampled. The gate is uniforms
        // only, so the derivatives are well-defined; at a layout
        // joint the coordinates jump, the frame there is the
        // joint's own, and perturbNormal keeps the geometric
        // normal wherever the frame degenerates. A user's normal
        // map took the branch above, so generated detail never
        // bends a surface the user already described.
        N = perturbNormal(N, procUV,
                          texture(uProcNormal, procUV).rgb * 2.0 - 1.0);
    }
    // A roughness floor keeps the GGX denominator sane; a perfectly
    // smooth surface would be a mirror with an infinitely tight lobe.
    float roughness = clamp(uRoughness, 0.05, 1.0);
    if (uHasRoughnessMap == 1) {
        // Factor times map, the standard metallic/roughness model:
        // the stored roughness scales the painted one, so a white
        // map at 0.6 is 0.6 and the slider still means something
        // with a map on. The same floor as above.
        roughness = clamp(uRoughness * texture(uMapRoughness, mUV).r,
                          0.05, 1.0);
    } else if (uUseProceduralRoughness == 1 && uUseTexture == 1
               && uHasBaseColorMap == 0) {
        // The style's generated roughness detail (TX2) varies the
        // slider, never replaces it: the image stores 0.5 for the
        // slider exactly, and 0.6 is textures.py's
        // PROCEDURAL_ROUGHNESS_SWING, so the stored 0..1 can reach
        // 0.7x to 1.3x of what the user set — mortar rougher than
        // brick, rust rougher than metal, the number still theirs.
        float detail = texture(uProcRoughness, procUV).r;
        roughness = clamp(roughness * (1.0 + (detail - 0.5) * 0.6),
                          0.05, 1.0);
    }
    if (uHasMetalnessMap == 1) {
        metalness = clamp(uMetalness * texture(uMapMetalness, mUV).r,
                          0.0, 1.0);
    }
    if (uHasAOMap == 1) {
        ao = texture(uMapAO, mUV).r;
    }
    if (uHasEmissiveMap == 1) {
        emissive = srgbToLinear(texture(uMapEmissive, mUV).rgb)
                 * uEmissiveStrength;
    }
    if (uHasAlphaMap == 1) {
        // Cutout, not blending: the alpha map's red channel times
        // the base map's own alpha when one is present, tested
        // against the stored cutoff. A base map's transparency on
        // its own cuts nothing — the alpha role is the switch, so a
        // PNG with a stray transparent background never eats holes
        // in a model unasked. The shadow pass is depth-only with no
        // UVs, so a cutout still casts its full silhouette; that is
        // a known TX limitation, not a silent promise.
        cutout = texture(uMapAlpha, mUV).r * baseAlpha;
        if (cutout < uAlphaCutoff) {
            discard;
        }
    }
    // Wear (PO5): the weather/age overlay, gated on the wear
    // uniforms — the gate is their sum, and when every wear value
    // is 0 the sum is exactly 0 and the block never runs, so wear
    // at 0% costs nothing and changes no pixel. (Cracks are
    // centimetres, not a fraction, so they enter the sum clamped
    // to 1.) The overlay runs before the Fresnel term, so a worn
    // metal reflects its worn colour.
    float wearAmount = dot(uWearA, vec4(1.0)) + uWearB.x + uWearB.y
                     + min(uWearB.z, 1.0);
    if (wearAmount > 0.0) {
        applyWear(albedo, roughness, N);
    }
    vec3 V = normalize(uViewPos - vWorldPos);
    // Reflectance at normal incidence: dielectrics 0.04, metals the
    // albedo color. Same mix the PBR metallic/roughness model uses.
    vec3 F0 = mix(vec3(0.04), albedo, metalness);
    vec3 color = albedo * uAmbient * (1.0 - metalness);
    if (uHasAOMap == 1) {
        // AO is baked ambient shadowing, so it dims the ambient and
        // environment terms only — a direct light still hits a
        // crease it can actually see.
        color *= ao;
    }
__LIGHT_LOOP__
    // Environment reflection: this engine has no environment map, so
    // a bare metal would reflect nothing and render black. A cheap
    // vertical gradient — warm ground below, cool sky above —
    // sampled in the reflection direction gives metals something to
    // reflect. Scaled by the Fresnel term (metals reflect their
    // albedo color, dielectrics only ~4%) and faded with roughness,
    // which stands in for the blur a rough surface would apply.
    vec3 R = reflect(-V, N);
    float skyMix = clamp(R.z * 0.5 + 0.5, 0.0, 1.0);
    vec3 envColor = mix(vec3(0.32, 0.26, 0.19),
                        vec3(0.52, 0.62, 0.76), skyMix);
    vec3 Fenv = fresnelSchlick(max(dot(N, V), 0.0), F0);
    vec3 env = envColor * Fenv * mix(1.0, 0.25, roughness);
    if (uHasAOMap == 1) {
        env *= ao;
    }
    color += env;
    if (uHasEmissiveMap == 1) {
        // Emitted light joins before the tone curve, so a strong
        // glow takes the scene look like any other bright thing
        // instead of clipping flat.
        color += emissive;
    }
    FragColor = vec4(applyLook(color * uExposure), 1.0);
}
"""

# Light type codes shared by the generated fragment shader and the
# viewport's uniform upload (C3). Point is 0 because it is the old
# renderer's one direct-light behaviour; sun and spot are the new
# branches around it.
LIGHT_TYPE_CODES = {"point": 0, "sun": 1, "spot": 2,
                    "disc": 3, "sphere": 4}



SHADOW_FILTERS = ("hardware", "poisson")

_SHADOW_SAMPLERS = {
    "hardware": "uniform sampler2DShadow uShadowMap;",
    "poisson": "uniform sampler2D uShadowMap;",
}

# SH3 bias constants, one source for both filter paths. The depth
# bias is in the shadow map's own 0..1 depth, whose ortho box fits
# the scene each paint, so it already grows with the scene instead
# of meaning a fixed number of centimetres. The normal offset is
# in shadow texels (the shader turns a texel back into centimetres
# from the light matrix), so it follows the map size and the scene
# the same way: a draft 512 map offsets more than the full 2048,
# because its texels really are bigger. Tuned from the measured
# proofs in the SH3 tests, not by eye: the old fixed 0.001 left
# terminator acne on a curved surface, and more than this starts
# eating the contact under a leg.
SHADOW_BIAS_SLOPE = 0.004
SHADOW_BIAS_MIN = 0.0004
SHADOW_NORMAL_OFFSET_TEXELS = 2.0
SHADOW_NORMAL_OFFSET_START = 0.45


def _shadow_head():
    return """// Shadow test (T5, SH2, SH3): 1.0 lit, 0.0 fully in shadow.
// Bias (SH3) is slope-scaled, max(k * (1 - NdotL), min), on the
// geometric normal -- a surface square to the light needs almost
// none, a grazing one needs the most, which is exactly where the
// old fixed 0.001 both acned curved terminators and spent contact
// it did not need to spend on flat floors. On top of that the
// sample point steps off the surface along its own normal
// (normal-offset bias), but only once the surface is really
// grazing: the depth pass polygon offset already carries shallow
// slopes (measured: flat and tilted planes had no acne at all),
// and moving an ordinary floor's sample point only shifts its
// shadow edges and eats contact. Past the start the offset grows
// with the square of how grazing the surface is, up to the full
// texels at a terminator, so the taps read the map beside the
// surface instead of across its
// own faceted depth. A texel in centimetres comes from the light
// matrix itself: each of its first two rows maps centimetres to
// clip space, so 2 / (map size * row length) is one texel on that
// axis, and the bigger axis wins. That keeps the offset right at
// every scene size and every ladder rung with no second uniform
// to go stale. The depth pass keeps its polygon offset; this is
// the receiver half. C5's uShadowBias is the designated
// light's multiplier on both receiver halves; 1.0 is SH3 exactly.
// SH4 snaps the box this reads to whole texels. Fragments
// outside the light frustum are lit.
float shadowFactor(vec4 lightSpacePos, vec3 geometricNormal,
                   vec3 L) {
    if (uUseShadow == 0) {
        return 1.0;
    }
    vec2 mapSize = vec2(textureSize(uShadowMap, 0));
    vec2 texel = 1.0 / mapSize;
    float NdotL = clamp(dot(geometricNormal, L), 0.0, 1.0);
    vec3 lightRowX = vec3(uLightSpace[0][0], uLightSpace[1][0],
                          uLightSpace[2][0]);
    vec3 lightRowY = vec3(uLightSpace[0][1], uLightSpace[1][1],
                          uLightSpace[2][1]);
    float texelWorld = max(
        2.0 / (mapSize.x * max(length(lightRowX), 1e-9)),
        2.0 / (mapSize.y * max(length(lightRowY), 1e-9)));
    float grazing = clamp(
        ((1.0 - NdotL) - __OFFSET_START__)
        / (1.0 - __OFFSET_START__), 0.0, 1.0);
    vec4 samplePos = lightSpacePos + uLightSpace * vec4(
        geometricNormal * (texelWorld * __OFFSET_TEXELS__
                           * uShadowBias * grazing * grazing), 0.0);
    vec3 proj = samplePos.xyz / samplePos.w * 0.5 + 0.5;
    if (proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0
        || proj.z > 1.0) {
        return 1.0;
    }
    float bias = max(__BIAS_SLOPE__ * (1.0 - NdotL), __BIAS_MIN__)
        * uShadowBias;
    float shadow = 0.0;
""".replace("__OFFSET_TEXELS__", f"{SHADOW_NORMAL_OFFSET_TEXELS:.6f}") \
        .replace("__BIAS_SLOPE__", f"{SHADOW_BIAS_SLOPE:.6f}") \
        .replace("__BIAS_MIN__", f"{SHADOW_BIAS_MIN:.6f}") \
        .replace("__OFFSET_START__",
                 f"{SHADOW_NORMAL_OFFSET_START:.6f}")


_SHADOW_TAILS = {
    # Hardware PCF: depth texture is CompareRefToTexture /
    # CompareLessEqual with Linear filtering, so every one of the
    # 2x2 half-texel taps is a bilinear 2x2 depth comparison, so
    # the ramp keeps roughly the old 3x3 width instead of widening.
    "hardware": """    for (int x = 0; x <= 1; ++x) {
        for (int y = 0; y <= 1; ++y) {
            shadow += texture(uShadowMap, vec3(
                proj.xy + (vec2(x, y) - 0.5) * texel,
                proj.z - bias));
        }
    }
    return shadow / 4.0;
}""",
    # Only for a PySide6 build without texture comparison: 16
    # precomputed Poisson-disk taps, rotated per pixel so error is
    # stable noise rather than bands. Radius matches old extent.
    "poisson": """    vec2 disk[16] = vec2[](
        vec2(-0.94201624, -0.39906216), vec2(0.94558609, -0.76890725),
        vec2(-0.09418410, -0.92938870), vec2(0.34495938, 0.29387760),
        vec2(-0.91588581, 0.45771432), vec2(-0.81544232, -0.87912464),
        vec2(-0.38277543, 0.27676845), vec2(0.97484398, 0.75648379),
        vec2(0.44323325, -0.97511554), vec2(0.53742981, -0.47373420),
        vec2(-0.26496911, -0.41893023), vec2(0.79197514, 0.19090188),
        vec2(-0.24188840, 0.99706507), vec2(-0.81409955, 0.91437590),
        vec2(0.19984126, 0.78641367), vec2(0.14383161, -0.14100790));
    float angle = fract(sin(dot(gl_FragCoord.xy,
        vec2(12.9898, 78.233))) * 43758.5453) * 6.28318530718;
    mat2 rotation = mat2(cos(angle), -sin(angle),
                         sin(angle), cos(angle));
    for (int i = 0; i < 16; ++i) {
        float depth = texture(uShadowMap, proj.xy
            + (rotation * disk[i]) * texel * 1.5).r;
        shadow += (proj.z - bias > depth) ? 0.0 : 1.0;
    }
    return shadow / 16.0;
}""",
}


def _shadow_factor(shadow_filter):
    """The one shadowFactor() for a filter: the shared SH3 bias
    head plus that filter's taps, so the hardware and Poisson
    paths can never drift into two different biases."""
    return _shadow_head() + _SHADOW_TAILS[shadow_filter]


def pbr_lite_frag(light_count, shadow_filter="hardware"):
    """The PBR fragment source for exactly ``light_count`` lights.

    There is deliberately no maximum here: the arrays and loop are
    sized to every visible light the caller counted. A graphics
    card that cannot compile or link that many uniforms fails in
    ``compile_pbr_lite`` with its own log, where the viewport can
    show the problem plainly; this function never trims the scene
    to a number Reblend chose. Zero is a real source too, with no
    light arrays or loop, so ambient and the environment term still
    render a scene whose lights were all deleted or hidden.

    Per light the viewport supplies a world position, colour times
    intensity, the unit direction the light travels (its rotated
    local -Z), a type code, and ``uLightParams`` as (falloff,
    radius in cm, cosine of the spot outer half-angle, cosine of
    the spot inner half-angle). The stored spot angle is the full
    cone in degrees; blend 0 makes the inner and outer cones one
    hard edge, blend 1 fades from the centre line to the edge.

    A sun is directional and has no distance falloff. Point and
    spot falloff 0 is exactly 1; otherwise it is
    ``1 / (1 + (effective_distance / 100) ** falloff)``, so 100 cm
    is the reference distance. Radius 0 keeps the real distance
    and the material roughness untouched. A positive point/spot
    radius uses ``sqrt(distance^2 + radius^2)`` as the effective
    distance (softening the near peak) and widens only that light's
    GGX roughness by its apparent source size; a sun's radius
    widens its highlight against the same 100 cm reference. That
    is why migrated point lights (falloff 0, radius 0), uploaded
    in their scene order, run the old diffuse/specular maths and
    addition order with an attenuation of exactly 1.

    C6 area-lite: a disc (3) or sphere (4) keeps the centre for
    diffuse and falloff, but its specular representative point is
    the point on the disc or sphere closest to the surface
    reflection ray, with the GGX roughness widened by apparent
    source size. Positive Radius on a point or spot gets that
    same sphere closest point. A disc is one-sided: its front
    cosine fades it to nothing edge-on and behind. Area lights
    are unshadowed by scene eligibility, never by dropping them
    from this loop. This is an approximation, not LTC: diffuse
    is centre-based, and a source whose centre is behind a
    surface does not wrap light around that surface.
    """
    if isinstance(light_count, bool) \
            or not isinstance(light_count, int) or light_count < 0:
        raise ValueError(
            f"light_count must be a non-negative int: {light_count!r}")
    if shadow_filter not in SHADOW_FILTERS:
        raise ValueError(
            f"shadow_filter must be one of {SHADOW_FILTERS}: "
            f"{shadow_filter!r}")
    if light_count == 0:
        uniforms = """// Lights (C3): none visible. The shadow index stays
// (-1) so the viewport has one uniform contract at every count.
uniform int uShadowLightIndex;"""
        loop = "    // No visible direct lights: ambient only, above."
    else:
        uniforms = """// Lights (C3): one array element per visible light, in
// scene order. uLightDirection is the unit direction the light
// travels (rotated local -Z). uLightType is 0 point, 1 sun,
// 2 spot, 3 area disc, or 4 area sphere. uLightParams is
// (falloff, radius cm, cos spot outer
// half-angle, cos spot inner half-angle). uShadowLightIndex is
// the one designated shadow light's element, or -1 for none.
uniform int uShadowLightIndex;
uniform vec3 uLightPos[__LIGHT_COUNT__];
uniform vec3 uLightColor[__LIGHT_COUNT__];
uniform vec3 uLightDirection[__LIGHT_COUNT__];
uniform int uLightType[__LIGHT_COUNT__];
uniform vec4 uLightParams[__LIGHT_COUNT__];

// C6 closest-point area-lite. The reflection ray starts at the
// shaded point; these return its nearest representative point
// on a sphere or on an oriented disc, in world centimetres.
vec3 closestPointOnSphere(vec3 center, float radius,
                          vec3 origin, vec3 direction) {
    float along = max(dot(center - origin, direction), 0.0);
    vec3 closest = origin + direction * along;
    vec3 delta = closest - center;
    float distanceToCenter = length(delta);
    return distanceToCenter <= radius ? closest
        : center + delta / max(distanceToCenter, 0.001) * radius;
}

vec3 closestPointOnDisc(vec3 center, float radius, vec3 normal,
                        vec3 origin, vec3 direction) {
    float denominator = dot(direction, normal);
    vec3 candidate = center;
    if (abs(denominator) > 0.00001) {
        float along = dot(center - origin, normal) / denominator;
        if (along > 0.0) {
            candidate = origin + direction * along;
        }
    } else {
        float along = max(dot(center - origin, direction), 0.0);
        vec3 onRay = origin + direction * along;
        candidate = onRay - normal * dot(onRay - center, normal);
    }
    vec3 delta = candidate - center;
    delta -= normal * dot(delta, normal);
    float distanceToCenter = length(delta);
    return center + (distanceToCenter > radius
        ? delta / max(distanceToCenter, 0.001) * radius : delta);
}""".replace(
            "__LIGHT_COUNT__", str(light_count))
        loop = """    for (int i = 0; i < __LIGHT_COUNT__; i++) {
        int lightType = uLightType[i];
        float falloff = uLightParams[i].x;
        float radius = uLightParams[i].y;
        vec3 L;
        vec3 Lspec;
        float attenuation = 1.0;
        float lightRoughness = roughness;
        if (lightType == 1) {
            // Sun: one direction everywhere, no position and no
            // distance falloff. Radius only widens the highlight,
            // against the 100 cm reference the other lights use.
            L = -uLightDirection[i];
            Lspec = L;
            if (radius > 0.0) {
                float source = radius / (radius + 100.0);
                lightRoughness = clamp(
                    sqrt(roughness * roughness
                         + 0.25 * source * source), 0.05, 1.0);
            }
        } else {
            vec3 toLight = uLightPos[i] - vWorldPos;
            L = normalize(toLight);
            Lspec = L;
            float distanceToLight = length(toLight);
            float effectiveDistance = distanceToLight;
            if (radius > 0.0) {
                // A source with size, not a point: the effective
                // distance softens the near falloff peak, and the
                // apparent source size widens this light's GGX
                // lobe. Radius 0 never enters here, so the old
                // point-light maths stays exact.
                effectiveDistance = sqrt(
                    distanceToLight * distanceToLight
                    + radius * radius);
                float source = radius
                    / max(effectiveDistance, 0.001);
                lightRoughness = clamp(
                    sqrt(roughness * roughness
                         + 0.25 * source * source), 0.05, 1.0);
                // C6: specular comes from the source point the
                // reflection ray passes nearest, not always the
                // centre. Point and spot Radius is a sphere; a
                // disc keeps its real oriented face.
                vec3 reflection = reflect(-V, N);
                vec3 representative = lightType == 3
                    ? closestPointOnDisc(
                        uLightPos[i], radius, uLightDirection[i],
                        vWorldPos, reflection)
                    : closestPointOnSphere(
                        uLightPos[i], radius, vWorldPos, reflection);
                vec3 toRepresentative = representative - vWorldPos;
                if (length(toRepresentative) > 0.001) {
                    Lspec = normalize(toRepresentative);
                }
            }
            if (lightType == 3) {
                // One-sided disc: full in front of its face,
                // fading with the front cosine to nothing
                // edge-on or behind it.
                attenuation *= max(dot(uLightDirection[i], -L), 0.0);
            }
            if (falloff != 0.0) {
                attenuation = 1.0 / (1.0 + pow(
                    effectiveDistance / 100.0, falloff));
            }
            if (lightType == 2) {
                // Spot cone around the direction the light travels.
                // Equal cosines are blend 0, one hard edge (and the
                // case smoothstep must not be asked to divide by);
                // otherwise the stored blend is the fade between
                // the inner and outer cones.
                float cosTheta = dot(-L, uLightDirection[i]);
                if (uLightParams[i].w <= uLightParams[i].z) {
                    attenuation *= cosTheta >= uLightParams[i].z
                        ? 1.0 : 0.0;
                } else {
                    attenuation *= smoothstep(
                        uLightParams[i].z, uLightParams[i].w, cosTheta);
                }
            }
        }
        if (attenuation <= 0.0) {
            continue;
        }
        float NdotL = max(dot(N, L), 0.0);
        if (NdotL <= 0.0) {
            continue;
        }
        float NdotLspec = max(dot(N, Lspec), 0.0);
        vec3 H = normalize(Lspec + V);
        float NdotV = max(dot(N, V), 0.0);
        float VdotH = max(dot(V, H), 0.0);
        float D = distributionGGX(N, H, lightRoughness);
        float G = geometrySmith(N, V, Lspec, lightRoughness);
        vec3 F = fresnelSchlick(VdotH, F0);
        vec3 specular = NdotLspec <= 0.0 ? vec3(0.0)
            : D * F * G / max(4.0 * NdotV * NdotLspec, 0.001);
        vec3 kS = F;
        vec3 kD = (vec3(1.0) - kS) * (1.0 - metalness);
        vec3 diffuse = kD * albedo / PI;
        // Only the designated shadow light reads the one shadow
        // map. Every other light, and ambient above, stays
        // unshadowed; -1 matches no element.
        float shadow = (i == uShadowLightIndex)
            ? shadowFactor(vLightSpacePos, geometricNormal, L) : 1.0;
        color += shadow * attenuation * uLightColor[i]
               * (diffuse + specular) * NdotL;
    }""".replace("__LIGHT_COUNT__", str(light_count))
    return (_PBR_LITE_FRAG_TEMPLATE
            .replace("__LIGHT_UNIFORMS__", uniforms)
            .replace("__LIGHT_LOOP__", loop)
            .replace("__SHADOW_SAMPLER__",
                     _SHADOW_SAMPLERS[shadow_filter])
            .replace("__SHADOW_FACTOR__",
                     _shadow_factor(shadow_filter)))


# The launch/default program and the source existing tests inspect:
# three lights, exactly the migrated Key/Fill/Rim count. The
# viewport recompiles through pbr_lite_frag() only when the visible
# count is another number.
PBR_LITE_FRAG = pbr_lite_frag(3)

# -- depth ----------------------------------------------------------------
# The shadow pass program (T5). Position at location 0 — the same
# index the object VAOs bind position to, so the shadow pass draws
# through the very same VAOs as the main pass. The FBO has no color
# attachment, so the fragment shader is an empty main.

DEPTH_VERT = """#version 330 core
layout(location = 0) in vec3 aPos;

uniform mat4 uModel;
uniform mat4 uLightSpace;

void main() {
    gl_Position = uLightSpace * uModel * vec4(aPos, 1.0);
}
"""

DEPTH_FRAG = """#version 330 core
// Depth only: nothing is written but the depth buffer.
void main() {
}
"""

# -- lines ----------------------------------------------------------------
# Per-vertex colors, one model matrix. The grid passes identity; the
# selection box passes its world transform.

LINES_VERT = """#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;
uniform float uPointSize;

out vec3 vColor;

void main() {
    vColor = aColor;
    gl_PointSize = uPointSize;
    gl_Position = uProj * uView * uModel * vec4(aPos, 1.0);
}
"""

LINES_FRAG = """#version 330 core
in vec3 vColor;
uniform float uAlpha;

out vec4 FragColor;

void main() {
    FragColor = vec4(vColor, uAlpha);
}
"""

# -- points ---------------------------------------------------------------
# Point sprites with size attenuation: aSize is the world-space size,
# uPointScale is viewport_height / (2 * tan(fov / 2)) at draw time.
# aAlpha (location 3, T17) is the per-particle opacity from the sim's
# fade in/out over life; the fragment shader multiplies it by the
# soft-circle falloff, so a particle fades both at its edge and over
# its life. The viewport draws the two blend modes (alpha, additive)
# as two draw calls from the one merged VBO.

POINTS_VERT = """#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;
layout(location = 2) in float aSize;
layout(location = 3) in float aAlpha;

uniform mat4 uView;
uniform mat4 uProj;
uniform float uPointScale;

out vec3 vColor;
out float vAlpha;

void main() {
    vec4 eyePos = uView * vec4(aPos, 1.0);
    gl_Position = uProj * eyePos;
    float dist = max(1.0, -eyePos.z);
    gl_PointSize = aSize * uPointScale / dist;
    vColor = aColor;
    vAlpha = aAlpha;
}
"""

POINTS_FRAG = """#version 330 core
in vec3 vColor;
in float vAlpha;

out vec4 FragColor;

void main() {
    vec2 d = gl_PointCoord - vec2(0.5);
    float r = length(d);
    if (r > 0.5) {
        discard;
    }
    float alpha = smoothstep(0.5, 0.2, r) * vAlpha;
    FragColor = vec4(vColor, alpha);
}
"""

# -- contact (AO) ---------------------------------------------------------
# Contact shadows: one unit quad per patch, drawn by the viewport
# over the surface an object rests on, with multiply blending
# (blend func ZERO / SRC_COLOR), so the fragment colour here is
# the factor the surface colour is multiplied by: 1.0 at the
# patch edge (no change), 1.0 - uStrength at the centre. The
# falloff is the inscribed ellipse of the quad, so a patch is an
# ellipse whatever the quad's aspect. uStrength already carries
# the height fade the viewport computed from the real gap, so
# this program stays a pure radial falloff.

CONTACT_VERT = """#version 330 core
layout(location = 0) in vec3 aPos;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;

out vec2 vLocal;

void main() {
    vLocal = aPos.xy;
    gl_Position = uProj * uView * uModel * vec4(aPos, 1.0);
}
"""

CONTACT_FRAG = """#version 330 core
in vec2 vLocal;

uniform float uStrength;
uniform vec2 uInner;
uniform vec2 uOffset;

out vec4 FragColor;

void main() {
    // Distance in footprint units: 1.0 at the caster's own edge,
    // where the darkening is full — the grounding reads at the
    // contact line, not only under the hidden middle — fading
    // to nothing at 1.35, inside the quad's spread margin, so
    // the quad's own edge never shows. uOffset carries the
    // footprint centre's shift when a receiver's edge clipped
    // the quad asymmetrically.
    vec2 q = (vLocal - uOffset) * 2.0 / uInner;
    float r = length(q);
    float fall = pow(smoothstep(1.35, 1.0, r), 1.5);
    FragColor = vec4(vec3(1.0 - uStrength * fall), 1.0);
}
"""

# -- solid_matcap (SHD) ---------------------------------------------------
# The cheap viewport modes over the same object VAOs the shaded pass
# uses (position 0, normal 1; the uv attribute rides along unused).
# uMode 0 is Solid, 1 is Matcap.
#
# Solid lights each triangle flat: the face normal comes from the
# screen-space derivatives of the world position, so a smooth-shaded
# sphere still shows its real facets and no per-face data has to be
# stored or rebuilt. Two fixed directions (a key from above, a weak
# fill from the other side) plus a hemisphere term — the scene's
# lights, textures, wear, and shadow map are never read, which is
# what makes the mode fast and what makes a texture change leave its
# pixels alone. The object's base colour stays, so objects keep
# their identity while modelling.
#
# Matcap is the classic material-capture lookup with the capture
# computed instead of loaded: the view-space normal's x/y pick a
# point in a procedural studio (dark floor, pale backdrop, one soft
# key highlight, a cool rim where the surface turns away). Because
# the normal is in view space, the studio stays put and the shading
# answers to both the surface direction and the camera, exactly the
# way a captured matcap image would. Material colour is ignored on
# purpose: matcap is for reading form.

SOLID_MATCAP_VERT = """#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;
uniform mat3 uNormalMatrix;

out vec3 vWorldPos;
out vec3 vViewNormal;

void main() {
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vWorldPos = worldPos.xyz;
    // The normal matrix already undoes the model matrix's scale;
    // the view matrix is a rigid camera move, so its upper 3x3
    // carries the world normal into view space as-is.
    vViewNormal = mat3(uView) * (uNormalMatrix * aNormal);
    gl_Position = uProj * uView * worldPos;
}
"""

SOLID_MATCAP_FRAG = """#version 330 core
in vec3 vWorldPos;
in vec3 vViewNormal;

uniform int uMode;
uniform vec3 uBaseColor;

out vec4 FragColor;

vec3 solidColor() {
    // One normal for the whole triangle, from the derivatives of
    // the interpolated world position. cross(right, up) points
    // back at the camera for a front face; a back face (seen
    // through an open mesh) flips so it still lights instead of
    // going black.
    vec3 n = cross(dFdx(vWorldPos), dFdy(vWorldPos));
    float len = length(n);
    n = len > 0.0 ? n / len : vec3(0.0, 0.0, 1.0);
    if (!gl_FrontFacing) {
        n = -n;
    }
    vec3 key = normalize(vec3(-0.45, -0.35, 0.82));
    vec3 fill = normalize(vec3(0.65, 0.45, 0.20));
    float light = 0.30
        + 0.62 * max(dot(n, key), 0.0)
        + 0.16 * max(dot(n, fill), 0.0)
        + 0.08 * (n.z * 0.5 + 0.5);
    return uBaseColor * light;
}

vec3 matcapColor() {
    vec3 n = normalize(vViewNormal);
    if (!gl_FrontFacing) {
        n = -n;
    }
    // The capture lookup: normal x/y into the studio picture.
    vec2 m = n.xy * 0.5 + 0.5;
    vec3 color = mix(vec3(0.10, 0.11, 0.14), vec3(0.46, 0.45, 0.43),
                     smoothstep(0.05, 0.95, m.y));
    // A brighter backdrop band behind the subject, the way a
    // studio sweep catches the light.
    color += vec3(0.06, 0.06, 0.05)
        * smoothstep(0.35, 0.0, abs(m.y - 0.62));
    // The soft key highlight, upper left.
    float spot = max(0.0, 1.0 - distance(m, vec2(0.33, 0.80)) * 2.4);
    color += vec3(0.55, 0.51, 0.44) * pow(spot, 3.0);
    // A smaller cool fill from the right.
    float fillSpot = max(0.0, 1.0 - distance(m, vec2(0.82, 0.45)) * 2.8);
    color += vec3(0.20, 0.26, 0.34) * pow(fillSpot, 2.0);
    // Rim where the surface turns away from the camera, so the
    // silhouette separates from the dark viewport.
    color += vec3(0.22, 0.30, 0.40) * pow(1.0 - abs(n.z), 3.0);
    return color;
}

void main() {
    FragColor = vec4(uMode == 1 ? matcapColor() : solidColor(), 1.0);
}
"""

PROGRAMS = {
    "pbr_lite": (PBR_LITE_VERT, PBR_LITE_FRAG),
    "depth": (DEPTH_VERT, DEPTH_FRAG),
    "lines": (LINES_VERT, LINES_FRAG),
    "points": (POINTS_VERT, POINTS_FRAG),
    "contact": (CONTACT_VERT, CONTACT_FRAG),
    "solid_matcap": (SOLID_MATCAP_VERT, SOLID_MATCAP_FRAG),
}


class ShaderError(Exception):
    """A shader failed to compile or link. The message carries the
    driver's log, in plain words the user can report."""


def _compile_sources(name, vert_src, frag_src):
    """Compile and link one vertex/fragment pair. Needs a current
    GL context. Raises ShaderError, carrying the driver's log, on
    any failure -- including a card whose uniform limit cannot
    hold a scene's lights."""
    from PySide6.QtOpenGL import (QOpenGLShader, QOpenGLShaderProgram)

    prog = QOpenGLShaderProgram()
    if not prog.addShaderFromSourceCode(QOpenGLShader.Vertex, vert_src):
        raise ShaderError(
            f"Vertex shader failed to compile ({name}): {prog.log()}")
    if not prog.addShaderFromSourceCode(QOpenGLShader.Fragment, frag_src):
        raise ShaderError(
            f"Fragment shader failed to compile ({name}): {prog.log()}")
    if not prog.link():
        raise ShaderError(
            f"Shader program failed to link ({name}): {prog.log()}")
    return prog


def compile_program(name, shadow_filter="hardware"):
    """Compile and link one program by name. Needs a current GL
    context. Raises ShaderError on any failure. ``pbr_lite`` here
    is the default 3-light form; the viewport asks
    ``compile_pbr_lite`` for any other visible count."""
    try:
        vert_src, frag_src = PROGRAMS[name]
    except KeyError:
        raise ShaderError(f"Unknown shader program: {name}") from None
    if name == "pbr_lite":
        frag_src = pbr_lite_frag(3, shadow_filter)
    return _compile_sources(name, vert_src, frag_src)


def compile_pbr_lite(light_count, shadow_filter="hardware"):
    """Compile the PBR program for exactly ``light_count`` visible
    lights (C3). No count is refused here: if this card cannot
    compile or link the uniforms, ShaderError carries its log and
    the viewport shows that instead of dropping lights."""
    return _compile_sources(
        f"pbr_lite, {light_count} lights",
        PBR_LITE_VERT, pbr_lite_frag(light_count, shadow_filter))


def compile_all(shadow_filter="hardware"):
    """Compile and link every program. Returns {name: program}."""
    return {name: compile_program(name, shadow_filter)
            for name in PROGRAMS}
