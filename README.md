# Reblend

A lightweight 3D app for Linux: still scenes, modeling, and animation in
one native desktop window. Built for low-spec machines: geometry is
tessellated once and kept in GPU vertex buffers, rendering is a
fixed-function rasterizer with PBR-lite materials, and there is no path
tracing.

## Requirements

- Linux, Python 3.10 or newer
- PySide6_Essentials (installed by `install.sh` into a local virtualenv)
- No other dependencies. No network use at runtime.
- Video export needs ffmpeg installed (`sudo apt install ffmpeg`);
  everything else works without it.

## Install and run

```
bash install.sh
bash run.sh
```

`bash run.sh --scene path/to/scene.json` opens a scene file. With no scene
given, the example tabletop scene opens.

## Controls

- Left-drag: orbit. Right-drag: pan. Scroll: zoom.
- Click an object: select it. Frame button: fit the view to the scene.
- Gizmo toolbar above the viewport: Move (W), Rotate (E), Scale (R)
  switch the gizmo drawn on the selected object. Drag a handle to
  move, rotate, or scale the selected object along that axis; the
  hovered handle brightens, Shift snaps (10 cm / 15 degrees / 0.1),
  and the inspector follows the drag live. Each drag is a single
  undo step, however far it moves. Exported frames never
  include the gizmo.
- Object / Edit buttons above the viewport switch between whole
  objects and mesh elements; Tab toggles them. Edit mode shows
  Vertex (1), Edge (2), and Face (3), Box select (B), Clear, and
  Delete selected. Nothing is selected when Edit mode opens. Click
  an element to select it, Shift-click to add or remove one, or drag
  a box around elements; Ctrl-drag also starts a box. The same
  Move, Rotate, and Scale gizmo transforms the selection, and X or
  Delete removes it. Each completed drag or delete is one undo step.
  Entering Edit mode converts a primitive to an editable triangle
  mesh without changing its identity, transform, material, UVs, or
  stored normals; Undo restores the primitive. An imported mesh is
  copied into the scene for editing, so the imported file is not
  rewritten. Edited geometry saves in the scene and is used by
  reload and export.
- Mesh construction (M3), in the Build row that appears under the
  edit row in Edit mode only: an Amount slider and centimetre box,
  Extrude and Inset buttons, a Build menu holding Extrude, Inset,
  Merge, Subdivide, Duplicate, Separate, and Make face, and a Join
  menu listing the other objects. Changing the Amount alone changes
  nothing in the scene. Face tools accept faces, or the vertices or
  edges covering whole faces; half a face is never treated as the
  whole face. Extrude moves each edge-connected region along its
  area-weighted normal, with walls only on its border, and a negative
  Amount pushes it in. Inset shrinks a region inside a new border
  ring; its Amount is how far each border corner travels toward the
  region centre, not the perpendicular width of the ring, and it
  suits convex or near-convex regions. A result that would fold or
  collapse is refused in plain words. Merge welds the selected
  vertices at their centre and drops only the faces that merge
  collapses. Subdivide splits each selected triangle into four and
  retriangulates neighbours around the same midpoints, so no cracks
  or T-junctions are left. Duplicate copies the selected faces inside
  the object, moved by the Amount along X and left selected for the
  gizmo. Separate moves the selected faces into a new object with the
  same transform and material, standing where the faces were. Make
  face builds a triangle from three corners, or a fan of triangles
  from more; the corners need to make one fairly flat, convex face.
  Join brings another object into the edited one exactly where it
  stands, through both transforms; both objects need the same
  material and no animation keys, and emitters cannot be joined.
  Geometry stays honest triangles, with no vertex, face, or selection
  cap. Surviving faces keep their UVs and seams, subdivided midpoints
  interpolate UVs, and new walls, rings, and faces get deliberate
  0..1 UVs. Custom stored normals do not survive a construction
  tool: normals are recomputed from the resulting faces. Every
  finished tool is one undo step, and an invalid selection or amount
  says why in plain words and changes no scene data, undo step, or
  unsaved mark.
- Mesh precision (M4), in the Precision menu in the same Build
  row. Geometry is still honest triangles, and the tools say so:
  there is no hidden quad ring for a loop to follow. Loop cut is a
  plane square to the one selected edge, cut through that edge's
  connected shape; the Amount is centimetres from the edge's
  middle, zero cuts the middle, and a box or cylinder gains a loop
  all the way around, with a vertex where the plane crosses a
  diagonal as well as a border. A shape the plane crosses twice is
  cut in both places, and a separate shape is not touched. Knife
  waits for two clicks on the selected faces and cuts them along
  the straight line between the clicks, edge to edge, and nothing
  behind them; neighbours sharing a cut edge are retriangulated
  around the same point, and Escape stops it. Bevel chamfers the
  selected edges by the Amount, measured square to the edge into
  each face beside it, with a flat strip and capped corners; a
  diagonal beside the edge is a real edge, so a chamfer end can
  kink along one instead of running as it would on a quad, and
  bevelling the border around a corner together caps it cleanly.
  An edge on an opening, faces facing opposite ways, and a width
  the faces cannot take are refused in plain words. Proportional
  editing makes a gizmo drag carry vertices within the Amount, in
  centimetres straight through space, less the farther away they
  are, with no crease at the selection or the rim. Pivot picks the
  selection centre, the bounds centre, or the object origin, and
  Axes picks the scene axes or the object's own, turned with it;
  Object mode is unchanged. Snap selection moves the whole
  selection so its centre lands on the nearest vertex, edge, or
  face it does not touch, keeping its shape. Recalculate normals
  makes each connected surface face one way, outward when closed;
  an open surface keeps its first face. Flip faces turns the
  selected faces round. Shade smooth gives the selected faces one
  shared normal per vertex while keeping texture seams, and Shade
  flat splits them so each face carries its own. A smooth normal
  across a seam is a stored value: saving, reloading, and
  exporting keep it exactly, and a later geometry tool rebuilds
  normals from the render vertices, so the seam goes crisp again
  and Shade smooth is worth pressing again at the end. Cut UVs are
  interpolated from the face being cut, trimmed faces keep their
  own UVs, and bevel strips and caps get deliberate 0..1 UVs.
  Every finished tool and drag is one undo step.
- Shading picker under the viewport, next to Frame: Wireframe,
  Solid, Shaded, and Matcap. Shaded is the full materials and the
  view every launch opens in. Wireframe shows each mesh's real
  edges, far side included, so the geometry can be read while
  modelling. Solid is fast flat colour with no textures, scene
  lights, or shadows. Matcap puts the form under plain studio
  light, with no material colour, so shape is easy to judge. Press
  Z in the viewport to step through the four. The grid, selection,
  edit overlay, gizmo, and particles stay in every view, in Object
  and Edit mode alike. The view is never saved into the scene, and
  renders and exports always use full Shaded quality.
- Add panel: add a primitive, an emitter (fire preset by default),
  or a light (Sun, Point, Spot, Area disc, or Area sphere).
  Inspector: collapsible sections (Object, Transform, Light for a light,
  Emitter for an emitter, Physics) with
  a plain-words line under every field, plus a one-line material
  summary (style swatch + name) and an Edit material button; the
  Transform rows carry X/Y/Z axis labels. Materials live on the
  wheel (Q): a large panel docked bottom-centre over the viewport,
  with 10 category pages on the inner ring (Material, Style,
  Layout, Detail, Form, Surface, Life, Colour, Depth, Saved) and
  the page's content on the outer ring — the Style page holds all
  20 procedural styles at once (wood, stone and marble, brick and
  concrete, metal, fabric and leather, ground), each named in
  plain words. Every style and layout slice shows a real picture
  of itself — the style's own pattern in its own colours, baked
  from the same numbers the object renders with, layouts drawn
  the way the shader arranges them — and hovering or focusing a
  slice shows a larger named preview beside the wheel while the
  object itself previews as before. The pictures bake lazily in
  the background into the shared texture cache (its size is
  measured in the Image maps dialog and clears from there), so
  the wheel opens at once and a warm cache shows every picture
  immediately. Each style shows its own knobs on the Detail page
  — ring spacing and grain strength for wood, brick length and
  mortar width for brick, vein spacing for marble — and a knob
  change re-renders live (the texture re-bakes once, a short
  pause after the last change, so a drag stays responsive). The
  centre dial shows the last-touched parameter and keeps it
  across page switches. By default only the knobs that change
  the look most show; "Show all settings" on the Material page
  reveals every knob for the style, and switching back never
  loses a value. The Depth page carries the same Draft /
  Balanced / Final / Auto pick as the info row under the
  viewport — one setting, both surfaces in step. Emitter
  objects get an Emitter section
  with the preset and key facts, plus an Edit emitter button that
  opens the dedicated editor window (double-clicking an emitter in
  the object list opens it too): preset picker plus every emitter
  setting, grouped and explained — shape, emission, appearance over
  life, forces, seed. Picking a preset fills the settings; editing
  one by hand marks the picker custom. The object list keeps its
  scroll position and selection across edits. Duplicate / Delete act
  on the selection.
- Image maps (TX), from the Image maps button at the bottom of the
  material wheel: pick a PNG or JPG picture for any of seven rows on
  the selected object — base colour, normal (surface detail),
  roughness, metalness, ambient occlusion (crease shading), alpha
  cutout, and emissive (glow) — and it shows in the viewport right
  away, with the dialog left open so the object can be orbited while
  the maps are checked. Nothing is picked by default, a row left
  empty keeps the material as it was, and a material with no image
  maps renders exactly as before. Each row shows a small picture
  of the file picked; a file that has gone missing shows a
  magenta-and-black checker — the same stand-in the viewport
  uses — never a made-up picture. A base colour map replaces the
  flat colour and the procedural style while it is present.
  Roughness and metalness maps multiply their numbers, so picking
  one of those two sets its number to 1.0 in the same undo step,
  or the usual metalness of 0 would hide the picture just picked;
  the number can be dialled down after. Base colour and emissive
  pictures are read as sRGB colour; normal, roughness, metalness,
  ambient occlusion, and alpha are read as raw measurements.
  Normal maps use the OpenGL green-up convention, and their surface
  directions are worked out from the mesh's own texture coordinates,
  so primitives, edited meshes, and imports need no extra tangent
  data. Ambient occlusion dims the ambient and environment light
  only. Alpha is a cutout, not see-through blending: spots under
  the alpha cutoff are cut away entirely, and the base picture's
  own transparency counts only when an alpha map is present. The
  emissive strength says how hard the glow map glows. One placement
  — offset, scale, and rotation — is shared by every map on the
  material on purpose, so a painted set stays lined up; there is
  no separate placement per map. Scale past 1 tiles the maps and a
  negative scale flips them. Every pick, clear, and finished number
  edit is one undo step. A saved scene keeps byte-for-byte copies
  in an assets/textures folder next to the scene file, never
  overwriting a different picture that happens to share a name, so
  the scene travels whole and the originals stay untouched; a map
  picked before the first save is copied in when the scene is
  saved. A missing or unreadable picture shows as a magenta checker
  and is named in plain words in the dialog, never dropped quietly.
  The dialog also says how much graphics memory the loaded maps
  take. When the viewport steps its quality down it uploads smaller
  copies only — the files on disk never change, and exports always
  use the full pictures. A picture past the graphics card's own
  largest texture is uploaded smaller, with a warning, and a very
  large map warns about its memory without being refused. Honest
  Textured .glb and .obj files now arrive textured: embedded,
  data-URI, and nearby .glb images, packed roughness/metalness and
  occlusion channels, and .mtl colour, normal, roughness,
  metalness, occlusion, alpha, and glow maps become portable scene
  copies, with identical pictures shared instead of duplicated.
  Exports write them back — embedded in .glb, or in a textures
  folder beside the .obj — with factors and shared placement where
  the format can carry them. Missing or damaged pictures are named
  in plain warnings and never stop the geometry. Maps and built-in
  styles use mipmaps and anisotropic filtering when the graphics
  card offers it, plus a measured disk cache shown in the Image
  maps dialog, where it can also be cleared; originals are never
  changed, and a changed picture reloads instead of showing stale
  pixels. Built-in styles bake larger at full quality and gain
  generated surface relief and roughness variation; a picture map
  you pick overrides that generated detail. Honest limits: a cutout
  still casts its full silhouette; see-through blending, separate
  placement per map, clamp or mirror wrapping, and some older .mtl
  shininess or reflection maps cannot be represented exactly and
  are warned about; .obj rotation, alpha cutoff, and glow strength
  above 1 ride in comments Reblend reads back but other tools may
  ignore; procedural styles themselves do not export as pictures.
- Lights (C3/C6), from the Light button in the Add panel: Sun,
  Point, Spot, Area disc, or Area sphere. A light is a real object in the object list. Click its
  icon in the viewport or its row in the list, then move, rotate,
  duplicate, delete, rename, or animate it with the same gizmo,
  inspector, and timeline as anything else. A sun shines one way
  everywhere and has no distance, a point shines every way from one
  spot, and a spot shines in a cone. An area disc shines softly
  from one round face and an area sphere shines softly every way.
  Rotation aims a sun, spot, or disc: at zero rotation it shines
  or faces straight down. The Light section
  in the inspector carries the type, colour, intensity, falloff,
  radius, and, for a spot, the cone angle and edge blend, each with
  a plain-words line under it. Switching type keeps every stored
  number. Falloff 0 never fades with distance, 2 fades the way real
  light does, and more fades faster; the reference distance is
  100 cm. Radius is how big the light itself is: 0 is a hard point,
  and bigger softens the near falloff and makes a wider highlight.
  A new disc or sphere starts at 50 cm. Their highlight comes from
  the source point nearest the surface reflection, with roughness
  widened by the source size; positive Radius on a point or spot
  gets the same sphere treatment. A disc lights only in front of
  its face and fades edge-on. Intensity,
  falloff, and radius have no top end in Reblend, and there is no
  limit on how many lights a scene may carry. Every visible light
  is sent to the graphics card. If the card itself cannot build a
  renderer for that many lights, Reblend says so in plain words and
  drops or changes no light; delete a light to try another
  count, or keep working in a modelling view. The Light section
  shows what the last shaded frame really measured on this machine,
  and warns only when that measured frame was heavy. Nothing is
  blocked for it. Light icons are viewport furniture only: renders,
  frame exports, and video never include them. An older scene's Key,
  Fill, and Rim become point light objects with their exact places,
  colours, and strengths and no distance falloff, so the scene looks
  the same as it did; ambient light stays a scene setting, because
  it has no place to select or move. Deleting every light sticks,
  and a scene with no visible lights still renders its ambient and
  environment light. Each sun, point, and spot has Cast shadow and
  Shadow bias, and the Light section's Scene shadow light picker
  chooses the one that makes shadows, or none. Area lights stay in
  the picker labelled as making no shadows; designating one makes
  no shadow map and no other light silently takes over. Older scenes keep the light
  that was already making them. A hidden or unchecked designated
  light makes no shadow and no other light silently takes over;
  every light still lights the scene. Honest limits: area-lite is
  a closest-point approximation, not rectangle LTC; diffuse uses
  the source centre, a centre behind a surface does not wrap light
  around it, and there is no shadow map per light. The
  shadow is still the existing single shadow map, so a spot does not
  get a cone-shaped shadow map of its own. Lights do not export to
  .obj or .glb: those exports carry geometry, and every skipped
  light is named in a warning instead of dropped in silence.
  Imported .glb lights are still skipped with a warning too.
  Shadow edges use hardware depth-comparison filtering when
  available, with a rotated 16-tap fallback, and the shadow bias
  follows the surface angle: almost none square to the light, the
  most at a grazing terminator, where the sample point also steps
  off the surface along its own normal. That kills the striped
  self-shadow acne on curved and sloped surfaces without lifting
  shadows off the floor they touch. The shadow box is snapped to
  whole shadow texels on a grid nailed to the world, so a moving or
  edited object changing the scene bounds does not make still
  shadow edges shimmer; growing the scene past a size rung rescales
  the map once instead of every frame. A static scene reuses its
  shadow map with zero shadow rerenders per frame; the map is redrawn
  only when a real depth input changes, such as the picker, light or
  caster transform or geometry, visibility, bounds, animation, or
  quality rung. Material and alpha changes do not redraw it because
  the depth pass reads positions only, so cutouts still cast their
  full silhouette. Bias 1 is the normal setting; higher can remove
  stripes but may lift contact, lower keeps contact tighter.
- Look and export (C4), at the top of the inspector until Render
  gets its own workspace: Standard, ACES Filmic, AgX-like, PBR
  Neutral, or False Color, saved with the scene. Standard clips
  bright colour flat; ACES Filmic is the picture older scenes
  already had; AgX-like is softer and takes hot colours toward
  white; PBR Neutral leaves ordinary colour exact below its knee
  and only shoulders the brightest values; False Color is a light
  meter in stops around middle grey. These are analytic shader
  looks, with no LUT file. Exposure is in stops before the look:
  1 doubles the light and -1 halves it. The slider drags from -3
  to 3, and the box beside it takes any finite typed number, so
  the slider travel is not a limit. Look and exposure apply to the
  shaded viewport, PNG stills and frames, and video. Modelling
  modes keep their own flat picture. Transparent PNG background
  makes stills and frame folders scene-only RGBA pictures with a
  real clear background: no grid, selection, gizmo, light icon, or
  pack overlay, alpha cutout holes stay holes, and particles keep
  partial coverage. The editor keeps its background so picking
  never changes, and video keeps it too because the video pipe
  carries RGB with no alpha. Honest limits: particles keep their
  authored display colours and are not film graded, because there
  is no HDR framebuffer or post pass yet; stacked additive glow
  saturates in straight-alpha PNGs; and the looks work over
  Reblend's existing colour, not a full colour-management pipeline.
- Timeline: Play / Pause, scrub the slider, Add key / Delete key store
  the selected object's transform at the current frame.
- File menu: New, Open, Save, Import mesh (.obj / .glb), Export mesh,
  Export scene as .obj, Export mesh as .glb, Export scene as .glb,
  Render still to PNG, Export frames to a folder (one PNG per
  frame, with a progress bar and Cancel; cancelling keeps the
  frames already written), Export video (MP4 / WebM via ffmpeg,
  with a progress bar and Cancel; a cancelled export leaves no
  file).
- Everything in the interface is written in plain words: the Import,
  Export, and Video dialogs explain each field under it, and a file
  that cannot be read says so in plain words before the technical
  detail.
- Unsaved work is protected: the title shows a * while the scene
  has unsaved changes, and New, Open, and Quit ask Save / Discard /
  Cancel (Cancel is the default). Opening a scene keeps the old one
  on the undo stack, so an accidental Open is recoverable with undo.
- The status bar shows what the app is doing: a busy dot plus plain
  words while a mesh is being read or frames or a video are being
  exported, and a brief green done moment when a video finishes.
- One look across the whole app: dark surfaces with a warm cream
  accent, buttons that dip when pressed, and a visible focus ring
  on every control. The spin and combo arrows are cream chevrons
  (generated into the user's cache dir at startup, so no image
  files ship with the app). Reduced motion is respected: with the
  desktop's animation setting off, panels and windows jump to
  their final state instead of animating.
- The info row under the viewport shows the measured frame rate
  (frames per second and milliseconds per frame, a rolling average
  over the last 30 paints) next to the object and triangle counts,
  once enough paints have been measured, and the shadow level the
  viewport is using right now in plain words (SH5): Shadows: Full,
  High, Half, Off, Off with a smaller picture, or Off with a
  half-size picture. Behind it, the viewport tunes its own cost:
  if frames run slow it steps down (smaller shadow map, then
  shadows off, then a lower render scale) and steps back up when
  frames are fast again, so a heavy scene stays interactive, and
  the label moves in the same frame as the step instead of the
  change being silent. Beside the label, one tap picks the
  speed (UI15): Draft is fastest (shadows off, a smaller
  picture), Balanced is a full-size picture with high shadows,
  Final is sharpest (full shadows), and Auto lets Reblend step
  down and back up on its own. Auto is the fresh-install
  default. A Draft, Balanced, or Final pick holds until you
  pick again — Reblend never overrides it — Auto resumes from
  the rung it stands on, and the pick is remembered for the
  next launch. The wheel's Depth page picks the same one
  setting, so the two always agree. A pick changes no scene
  and pushes no undo step. Counts wrap whole in a narrow
  window, the four buttons wrap whole to the line under the
  row when the whole row would not fit, and the soft-budget
  warning has its own line, so nothing is clipped and the
  window is never forced wider. Exported frames
  and video always render at full quality, whatever level the
  viewport sits at; the label keeps naming the viewport's own
  rung through an export, so it neither flickers nor goes stale.
- Edit menu: Undo / Redo (up to 50 steps each).

## Scene format

Scenes are JSON files: objects (shape, size, position, rotation, scale,
material), cameras (name, position, look at), ambient light, and
animation (frames per second, end frame, keyframes). Top-level
`film` holds the C4 look, exposure stops, and transparent PNG
background flag; old scenes take ACES at 0 stops, opaque. Real lights (C3)
are objects of kind `light`, with the ordinary name, position, rotation,
scale, and visibility plus a `light` entry: type (sun / point / spot / disc / sphere),
colour, intensity, falloff, radius, spot angle, spot blend, and the
Cast shadow flag, and shadow bias; top-level `shadow_light_id`
names the one designated light or is null. Every field is always stored, so
switching type loses no number. Ambient is the sole entry in the
top-level `lights` list, because it has no place to select or move. An
older scene's key / fill / rim entries migrate once into point light
objects with their exact places, colours, and strengths, no distance
falloff, and the Key designated for the one shadow; a missing slot stays
missing, ambient alone means deleted lights stay deleted, and stale
legacy entries beside real light objects are never migrated again.
Shapes: box, sphere, cylinder, cone, torus, plane. Materials carry a
base color, roughness, metalness, and one procedural texture style
(none, or a style from the material library: 20 styles in 6 families —
wood, stone and marble, brick and concrete, metal, fabric and leather,
ground). Procedural textures are generated in code. A material may also
carry image maps (TX): a "maps" entry naming a picture for any of
the seven roles above, one shared "map_transform" (offset, scale,
rotation in degrees), an "alpha_cutoff", and an
"emissive_strength". Old scenes have none of those keys and load
with no maps, rendering exactly as before. Scenes written before the library still load: the three old
texture names (wood_grain, brushed_metal, worn_leather) map to their
matching new styles.

Emitters (T16/T17/T18) are objects of kind `emitter`: a particle source
with a shape (point / box / sphere / cone), rate, lifetime, speed,
size, colors, opacity fade, gravity factor, drag, wind response,
seed, and preset (fire / smoke / sparks / rain / snow / dust /
water). The particle motion is an analytic closed-form sim —
scrubbing to any frame gives identical particles — and the scene's
top-level `world` section holds the gravity and wind it runs under.
An emitter that bounces off the floor or pulls toward another object
runs in stepped mode instead (T18): a fixed-timestep deterministic
re-simulation from frame 0, memoized per frame, so scrubbing stays
exact in both directions. Stepped mode adds true curl turbulence
(a divergence-free noise field, so smoke swirls instead of just
wobbling), floor bounce with restitution (a slow bounce settles
into a rest on the floor instead of micro-bouncing), and attraction
or repulsion toward a target object (a spring pull, so sparks can
orbit it). The mode is automatic from the parameters — nothing to
pick. Particles render in the viewport (T17): one merged draw per
frame, alpha blending for smoke / dust / snow / rain / water,
additive blending for fire / sparks, so fire glows and smoke fades
in and out over its life. An emitter still shows its small marker
box — that is the selection handle. Open
`examples/particles-demo.json` for a fire and a smoke emitter over
a plain ground.

Materials carry physics too (T19): every material has a density
(g/cm^3), friction, and restitution alongside its color, roughness,
metalness, and texture, so a steel ball and a wooden ball will fall
and bounce differently once the rigid-body sim lands (T20). The
Material section has a preset picker (balsa / pine / oak wood,
cork, steel, aluminium, copper, gold, stone, glass, rubber,
plastic, ice, cloth, water) that fills the three numbers in one
tap; editing any number by hand flips the picker to custom, and the
preset name is never stored — only the numbers are, so a scene file
stays self-describing. Ticking "also set look" before picking a
preset also sets the roughness and metalness from the preset's
visual hint; unticked, the look is never touched. Old scenes load
with the defaults (1.0 / 0.5 / 0.3).

Hovering a preset in that picker — or a texture in the texture
dropdown — previews it on the selected object in the viewport
(UI12): see the material before committing to it. Click applies;
moving away restores the previous material. A preview pushes no
undo step and never touches the scene — it lives only in the
viewport until the dropdown closes or a pick applies.

## Budgets

The status line shows the object, light, and triangle counts. Past a
soft 100,000-triangle budget a warning appears. Nothing is ever blocked
for size: the warning is information only. There is no limit on lights
in Reblend either. The Light section shows the last shaded frame's real
measured time on this machine and warns only when that measured frame
ran over the 24 fps budget; every visible light is still drawn. If the
graphics card itself cannot build a renderer for a light count, Reblend
says so in plain words, drops or changes no light, and modelling views
keep working.

## Tests

```
bash test.sh
```

Core tests run headless. The viewport tests need a display and run when
`LIGHT_ENGINE_QT_TESTS=1` is set (under Xvfb: `xvfb-run -a bash test.sh`).
The headless suite needs no PySide6: on a bare system the Qt tests skip
and the rest run.

`test.sh` runs the suite in groups, not one process: a single run grows
too big under load (a Qt test process grows about 50 MB per test and
gets killed), so each group runs in its own process and the script
fails if any group fails. The groups are A2/B2 (headless) and A1/C1/C2/
C3/D1/D2/C6/C7/C8/C9/C10/C11/C12/C13/C14/C15/C16/C17/C18/C19/C20/C21/C22/C23/C24/C26/C27/C28/C29/C30/C31/C32a/C32b/C33a/C33b/C34a/C34b/C35a/C35b/C36a/C36b/C37a/C37b/C38a/C38b/C39a/C39b/C40a/C40b/C41a/C41b/C42a/C42b/C43a/C43b/C44a/C44b/C45a/C45b/C46a/C46b/C47a/C47b (Qt, only with `LIGHT_ENGINE_QT_TESTS=1`); PackTests, MeshEditTests, ShadingModeTests, MeshConstructionTests, MeshPrecisionTests, ImageMapTests, LightObjectTests, shadow tests, AreaLightTests, and FilmLookTests ride in A2. The suite holds 874 tests. The drag
tests run as two method lists (D1/D2) for the same reason. C25
(QtPieMenu) was retired in R2 — the wheel replaces the pie menu.
CI runs the
headless suite on every push (`.github/workflows/ci.yml`).

## What v0.1 does not do yet

- No sculpting, no physics, no particles.
- No video export (PNG frame sequences only).
- No gizmo dragging in the viewport (transforms are numeric).
- No shader-based rendering (fixed-function OpenGL 2.1).
