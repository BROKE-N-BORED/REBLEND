"""Editable mesh topology (M1) and construction tools (M3). No Qt here.

Reblend's stored meshes are indexed triangles. Their render vertices
may be split at UV or normal seams: a box corner, for example, is
several render vertices at one position so each face keeps its own
UV and crisp normal. Editing those render vertices independently
would tear the corner apart.

This module therefore derives the editable topology without throwing
the stored arrays away:

* an editable vertex is one exact stored position, plus every render
  vertex at that position;
* a face is one stored triangle, mapped to editable vertex ids;
* an edge is one undirected pair of editable vertices used by a face;
* UVs stay on the render vertices, so seams survive every M1 edit;
* normals stay on the render vertices and are rebuilt after a
  geometry change from the faces incident to each render vertex,
  which preserves split seams and smooth shared vertices.

Imported triangles remain triangles. No n-gons are invented, and no
vertex or face cap is imposed. Exact-position grouping is deliberate:
nearby but distinct imported vertices are never merged by a hidden
tolerance.
"""
from __future__ import annotations

import math

ELEMENT_MODES = ("vertex", "edge", "face")


def _cross(a, b, c):
    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    return (uy * vz - uz * vy,
            uz * vx - ux * vz,
            ux * vy - uy * vx)


class MeshTopology:
    """Derived editable topology for one indexed triangle mesh."""

    def __init__(self, mesh):
        positions = mesh["positions"]
        indices = mesh["indices"]
        self.vertex_positions = []
        self.render_to_vertex = []
        self.vertex_render_indices = []
        by_position = {}
        for render_index in range(len(positions) // 3):
            base = render_index * 3
            point = (float(positions[base]), float(positions[base + 1]),
                     float(positions[base + 2]))
            vertex = by_position.get(point)
            if vertex is None:
                vertex = len(self.vertex_positions)
                by_position[point] = vertex
                self.vertex_positions.append(point)
                self.vertex_render_indices.append([])
            self.render_to_vertex.append(vertex)
            self.vertex_render_indices[vertex].append(render_index)

        self.faces = []
        self.edges = []
        self.edge_index = {}
        for base in range(0, len(indices), 3):
            face = tuple(self.render_to_vertex[int(indices[base + i])]
                         for i in range(3))
            self.faces.append(face)
            for i in range(3):
                a, b = face[i], face[(i + 1) % 3]
                if a == b:
                    continue
                edge = (a, b) if a < b else (b, a)
                if edge not in self.edge_index:
                    self.edge_index[edge] = len(self.edges)
                    self.edges.append(edge)

    @property
    def vertex_count(self):
        return len(self.vertex_positions)

    @property
    def edge_count(self):
        return len(self.edges)

    @property
    def face_count(self):
        return len(self.faces)

    def count(self, mode):
        if mode == "vertex":
            return self.vertex_count
        if mode == "edge":
            return self.edge_count
        if mode == "face":
            return self.face_count
        raise ValueError(f"unknown element mode: {mode!r}")

    def valid_selection(self, mode, selection):
        limit = self.count(mode)
        return {int(i) for i in selection if 0 <= int(i) < limit}

    def element_vertices(self, mode, element):
        if mode == "vertex":
            return (int(element),)
        if mode == "edge":
            return self.edges[int(element)]
        if mode == "face":
            return self.faces[int(element)]
        raise ValueError(f"unknown element mode: {mode!r}")

    def selected_vertices(self, mode, selection):
        vertices = set()
        for element in self.valid_selection(mode, selection):
            vertices.update(self.element_vertices(mode, element))
        return vertices

    def selection_center(self, mode, selection):
        vertices = self.selected_vertices(mode, selection)
        if not vertices:
            return None
        return tuple(sum(self.vertex_positions[v][i] for v in vertices)
                     / len(vertices) for i in range(3))

    def refresh_positions(self, mesh):
        """Re-read editable positions after an in-place transform.

        The structure does not change during a transform, so this is
        deliberately cheaper than rebuilding every face and edge on
        each drag step.
        """
        positions = mesh["positions"]
        for vertex, render_indices in enumerate(
                self.vertex_render_indices):
            if not render_indices:
                continue
            base = render_indices[0] * 3
            self.vertex_positions[vertex] = (
                float(positions[base]), float(positions[base + 1]),
                float(positions[base + 2]))

    def set_vertex_positions(self, mesh, changed):
        """Write editable vertex positions to every split render copy."""
        positions = mesh["positions"]
        for vertex, point in changed.items():
            if not 0 <= int(vertex) < self.vertex_count:
                continue
            point = tuple(float(v) for v in point)
            self.vertex_positions[int(vertex)] = point
            for render_index in self.vertex_render_indices[int(vertex)]:
                base = render_index * 3
                positions[base:base + 3] = point
        recompute_normals(mesh)

    def delete_selection(self, mesh, mode, selection):
        """Return a compacted mesh with the selection deleted, or None.

        Vertex deletion removes incident faces. Edge deletion removes
        faces using a selected edge. Face deletion removes exactly the
        selected triangles. Render vertices no longer referenced are
        compacted away; remaining UVs are copied unchanged.
        """
        selection = self.valid_selection(mode, selection)
        if not selection:
            return None
        if mode == "face":
            removed = set(selection)
        elif mode == "vertex":
            removed = {i for i, face in enumerate(self.faces)
                       if selection.intersection(face)}
        elif mode == "edge":
            edges = {self.edges[i] for i in selection}
            removed = set()
            for i, face in enumerate(self.faces):
                for j in range(3):
                    a, b = face[j], face[(j + 1) % 3]
                    edge = (a, b) if a < b else (b, a)
                    if a != b and edge in edges:
                        removed.add(i)
                        break
        else:
            raise ValueError(f"unknown element mode: {mode!r}")
        if not removed:
            return None

        old_indices = mesh["indices"]
        kept_indices = []
        for face_index in range(len(self.faces)):
            if face_index not in removed:
                kept_indices.extend(
                    old_indices[face_index * 3:face_index * 3 + 3])
        used = []
        remap = {}
        for render_index in kept_indices:
            render_index = int(render_index)
            if render_index not in remap:
                remap[render_index] = len(used)
                used.append(render_index)
        positions, normals, uvs = [], [], []
        for render_index in used:
            positions.extend(mesh["positions"][render_index * 3:
                                               render_index * 3 + 3])
            normals.extend(mesh["normals"][render_index * 3:
                                           render_index * 3 + 3])
            uvs.extend(mesh["uvs"][render_index * 2:
                                   render_index * 2 + 2])
        result = {"positions": positions, "normals": normals, "uvs": uvs,
                  "indices": [remap[int(i)] for i in kept_indices]}
        recompute_normals(result)
        return result


def recompute_normals(mesh):
    """Rebuild render-vertex normals from incident triangles.

    Split render vertices stay split, so a crisp box corner does not
    become smooth. A render vertex used only by degenerate triangles
    keeps its stored normal rather than gaining an invented one.
    """
    positions, normals, indices = (mesh["positions"], mesh["normals"],
                                   mesh["indices"])
    sums = [[0.0, 0.0, 0.0] for _ in range(len(positions) // 3)]
    for base in range(0, len(indices), 3):
        corners = [int(indices[base + i]) for i in range(3)]
        points = [tuple(positions[i * 3:i * 3 + 3]) for i in corners]
        normal = _cross(*points)
        length = math.sqrt(sum(v * v for v in normal))
        if length < 1e-12:
            continue
        normal = tuple(v / length for v in normal)
        for corner in corners:
            for i in range(3):
                sums[corner][i] += normal[i]
    for vertex, total in enumerate(sums):
        length = math.sqrt(sum(v * v for v in total))
        if length < 1e-12:
            continue
        normals[vertex * 3:vertex * 3 + 3] = [
            v / length for v in total]


def _distance_to_segment(x, y, a, b):
    ax, ay = a[0], a[1]
    dx, dy = b[0] - ax, b[1] - ay
    length2 = dx * dx + dy * dy
    if length2 < 1e-12:
        return math.hypot(x - ax, y - ay)
    t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / length2))
    return math.hypot(x - (ax + dx * t), y - (ay + dy * t))


def _point_in_triangle(x, y, a, b, c):
    def sign(px, py, q, r):
        return (px - r[0]) * (q[1] - r[1]) - (q[0] - r[0]) * (py - r[1])
    d1 = sign(x, y, a, b)
    d2 = sign(x, y, b, c)
    d3 = sign(x, y, c, a)
    has_negative = d1 < -1e-9 or d2 < -1e-9 or d3 < -1e-9
    has_positive = d1 > 1e-9 or d2 > 1e-9 or d3 > 1e-9
    return not (has_negative and has_positive)


def pick_element(topology, projected, mode, x, y,
                 vertex_radius=12.0, edge_radius=8.0):
    """Pick one element from projected editable vertices.

    ``projected`` contains ``(screen x, screen y, depth)`` or None for
    a vertex behind the camera. Smaller depth is nearer. Vertex and
    edge picks use screen distance first; face picks use the nearest
    containing triangle. The edit overlay is not occlusion-culled in
    M1, so picking honestly matches what is drawn.
    """
    if mode == "vertex":
        best = None
        radius2 = vertex_radius * vertex_radius
        for i, point in enumerate(projected):
            if point is None:
                continue
            dx, dy = x - point[0], y - point[1]
            distance2 = dx * dx + dy * dy
            if distance2 <= radius2:
                key = (distance2, point[2], i)
                if best is None or key < best[0]:
                    best = (key, i)
        return None if best is None else best[1]
    if mode == "edge":
        best = None
        for i, (a, b) in enumerate(topology.edges):
            pa, pb = projected[a], projected[b]
            if pa is None or pb is None:
                continue
            if x < min(pa[0], pb[0]) - edge_radius \
                    or x > max(pa[0], pb[0]) + edge_radius \
                    or y < min(pa[1], pb[1]) - edge_radius \
                    or y > max(pa[1], pb[1]) + edge_radius:
                continue
            distance = _distance_to_segment(x, y, pa, pb)
            if distance <= edge_radius:
                key = (distance, (pa[2] + pb[2]) / 2.0, i)
                if best is None or key < best[0]:
                    best = (key, i)
        return None if best is None else best[1]
    if mode == "face":
        best = None
        for i, face in enumerate(topology.faces):
            points = [projected[v] for v in face]
            if any(point is None for point in points):
                continue
            if len(set(face)) < 3:
                continue
            if x < min(p[0] for p in points) or x > max(p[0] for p in points) \
                    or y < min(p[1] for p in points) \
                    or y > max(p[1] for p in points):
                continue
            if _point_in_triangle(x, y, *points):
                key = (sum(point[2] for point in points) / 3.0, i)
                if best is None or key < best[0]:
                    best = (key, i)
        return None if best is None else best[1]
    raise ValueError(f"unknown element mode: {mode!r}")


def box_select(topology, projected, mode, left, top, right, bottom):
    """Elements whose representative screen point is in a rectangle.

    Vertices use themselves, edges their midpoint, and faces their
    centroid. That makes a small box around a visible face useful
    without requiring the whole triangle to fit inside it.
    """
    x0, x1 = sorted((float(left), float(right)))
    y0, y1 = sorted((float(top), float(bottom)))
    selected = set()
    if mode == "vertex":
        return {i for i, p in enumerate(projected)
                if p is not None and x0 <= p[0] <= x1 and y0 <= p[1] <= y1}
    elements = topology.edges if mode == "edge" else topology.faces
    if mode not in ("edge", "face"):
        raise ValueError(f"unknown element mode: {mode!r}")
    for i, vertices in enumerate(elements):
        points = [projected[v] for v in vertices]
        if any(point is None for point in points):
            continue
        scale = 1.0 / len(points)
        x = sum(point[0] for point in points) * scale
        y = sum(point[1] for point in points) * scale
        if x0 <= x <= x1 and y0 <= y <= y1:
            selected.add(i)
    return selected


def wireframe_edges(mesh):
    """(vertex positions, unique undirected edges) for one triangle
    mesh, indexed or soup (SHD).

    This is the editable topology's own derivation, reused: exact
    stored positions are one vertex, so a box corner split across
    render vertices for its UV and normal seams is still one corner
    here, and an edge shared by two triangles appears once. The
    triangle diagonals stay — they are real edges of the stored
    triangles, and hiding them would lie about the mesh. A soup
    (a flat primitive) gets the identity index list its triangles
    already imply. No vertex, triangle, or edge cap: a dense mesh
    costs what it costs once, and the viewport caches the buffer.
    A trailing partial triangle, if a corrupt caller hands one in,
    is left out rather than crashing a paint.
    """
    positions = mesh.get("positions") or []
    indices = mesh.get("indices")
    if indices is None:
        indices = list(range(len(positions) // 3))
    indices = list(indices[:len(indices) - len(indices) % 3])
    topology = MeshTopology({"positions": positions,
                             "indices": indices})
    return topology.vertex_positions, topology.edges


# ---------------------------------------------------------------------
# M3 — mesh construction tools.
#
# Every tool works on the M1 editable topology (exact positions,
# honest triangles) and returns a brand new mesh dict; the input is
# never mutated, so the caller can snapshot it for undo as it stands.
#
# The shared builder below is what keeps UVs and seams honest. An
# output triangle is three corners, and a corner carries a group key
# beside its position, UV, and seed normal. Corners with the same key
# become one render vertex; corners with different keys stay split
# even at one position. A surviving original corner keeps a key
# naming its original render vertex, so faces that shared a smooth
# render vertex still share one, a box corner split for its UVs stays
# split, and copied UVs are byte-for-byte the stored ones. Genuinely
# new geometry (extrude walls, inset rings, a created face) gets its
# own keys and deliberate 0..1 UVs, which is also what makes its
# normals crisp: recompute_normals averages only the faces incident
# to each render vertex. No vertex, face, or selection cap anywhere.
#
# Selection indices in every result refer to the NEW mesh's
# MeshTopology. Faces an operation replaces in place (an extrude cap,
# an inset inner face) keep their original index; geometry an
# operation adds is appended in a predictable order. Render vertices
# no face uses are compacted away, as M1 deletion already did — the
# one exception is a merged vertex, which is kept even when merging
# removed its last face, so the returned selection always names it.
# An invalid selection or amount raises MeshEditError in plain words
# and changes nothing.

_AREA_EPSILON = 1e-12


class MeshEditError(ValueError):
    """A mesh edit that cannot be done, explained in plain words.

    The message is written for the person modeling — what is wrong
    with the selection or the amount, and what to do instead — so the
    GUI can show it as it stands.
    """


def _check_mode(mode):
    if mode not in ELEMENT_MODES:
        raise MeshEditError(
            "Select vertices, edges, or faces first.")


def _valid_selection(topology, mode, selection):
    try:
        return topology.valid_selection(
            mode, () if selection is None else selection)
    except (TypeError, ValueError):
        raise MeshEditError(
            "That selection could not be read. Select the geometry "
            "again and retry.") from None


def _finite(value, message):
    if isinstance(value, bool):
        raise MeshEditError(message)
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise MeshEditError(message) from None
    if not math.isfinite(number):
        raise MeshEditError(message)
    return number


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _scale(a, factor):
    return (a[0] * factor, a[1] * factor, a[2] * factor)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _length(a):
    return math.sqrt(_dot(a, a))


def _cross_vectors(u, v):
    return (u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0])


def _undirected(a, b):
    return (a, b) if a < b else (b, a)


def _directed_edges(face):
    return [(face[i], face[(i + 1) % 3]) for i in range(3)]


def _stored(mesh, field, render_index, width):
    base = render_index * width
    return tuple(float(v) for v in mesh[field][base:base + width])


def _corner(key, position, uv, normal=(0.0, 0.0, 1.0)):
    return (key, tuple(float(v) for v in position),
            tuple(float(v) for v in uv),
            tuple(float(v) for v in normal))


def _original_corner(mesh, render_index, key=None, position=None):
    """One stored corner: its own UV and seed normal, always.

    ``key`` names a copy of the render vertex (a cap, a duplicate)
    and ``position`` where that copy went; without them the corner is
    the original render vertex itself, seams and all.
    """
    return _corner(
        ("orig", render_index) if key is None else key,
        _stored(mesh, "positions", render_index, 3)
        if position is None else position,
        _stored(mesh, "uvs", render_index, 2),
        _stored(mesh, "normals", render_index, 3))


def _face_render_indices(mesh, face_index):
    base = face_index * 3
    return [int(mesh["indices"][base + i]) for i in range(3)]


def _original_triangle(mesh, face_index, group="orig"):
    return tuple(
        _original_corner(mesh, render, key=(group, render))
        for render in _face_render_indices(mesh, face_index))


def _build(triangles, extra_corners=()):
    """A mesh dict from corner triangles (see the M3 note above).

    Render vertices appear in first-use order, one per group key.
    Normals are then rebuilt per render vertex, so shared groups
    shade smooth and split groups stay crisp. ``extra_corners`` are
    render vertices no triangle uses (a lone merged vertex).
    """
    positions, normals, uvs, indices = [], [], [], []
    render_of = {}

    def add(corner):
        key, position, uv, normal = corner
        render = render_of.get(key)
        if render is None:
            render = len(render_of)
            render_of[key] = render
            positions.extend(position)
            normals.extend(normal)
            uvs.extend(uv)
        return render

    for triangle in triangles:
        indices.extend(add(corner) for corner in triangle)
    for corner in extra_corners:
        add(corner)
    result = {"positions": positions, "normals": normals,
              "uvs": uvs, "indices": indices}
    recompute_normals(result)
    return result


def selected_face_indices(topology, mode, selection):
    """The faces a selection covers, whatever mode it was made in.

    Face mode is the valid selected faces themselves. Vertex mode
    covers a face only when all of its vertices are selected, and
    edge mode only when all of its real (non-degenerate) edges are —
    half a face is never quietly treated as the whole face. Indices
    outside the mesh are ignored, as in M1.
    """
    _check_mode(mode)
    valid = _valid_selection(topology, mode, selection)
    if mode == "face":
        return set(valid)
    faces = set()
    if mode == "vertex":
        for index, face in enumerate(topology.faces):
            if face and set(face) <= valid:
                faces.add(index)
        return faces
    edges = {topology.edges[i] for i in valid}
    for index, face in enumerate(topology.faces):
        real = {_undirected(a, b) for a, b in _directed_edges(face)
                if a != b}
        if real and real <= edges:
            faces.add(index)
    return faces


def _faces_to_change(mesh, mode, selection):
    _check_mode(mode)
    topology = MeshTopology(mesh)
    valid = _valid_selection(topology, mode, selection)
    faces = selected_face_indices(topology, mode, valid)
    if not faces:
        if valid and mode != "face":
            raise MeshEditError(
                "That selection does not cover a whole face yet. "
                "Select all the corners or edges of a face, or "
                "switch to face select.")
        raise MeshEditError("Select at least one face first.")
    return topology, faces


def _has_area(topology, index):
    face = topology.faces[index]
    points = [topology.vertex_positions[v] for v in face]
    return len(set(face)) == 3 \
        and _length(_cross(*points)) > _AREA_EPSILON


def _no_area_error(action):
    return MeshEditError(
        f"The selected faces have no area, so they cannot be "
        f"{action}. Select faces with a surface to them.")


def _faces_with_area(topology, faces, action):
    """The selected faces that have a surface.

    Reblend's own sphere and cone carry zero-area triangles at their
    poles, so a selection containing one is ordinary work, not an
    error: the pole triangles ride along with their region and only
    the faces with area steer normals, centers, borders, and splits.
    A selection with no area at all is refused.
    """
    real = {index for index in faces if _has_area(topology, index)}
    if not real:
        raise _no_area_error(action)
    return real


def _components(topology, faces):
    """Selected faces grouped into edge-connected regions.

    Faces that only touch at a corner are separate regions, so each
    extrudes or insets by its own normal or center. Order is
    deterministic: regions by their first face, faces sorted.
    """
    by_edge = {}
    for index in faces:
        for a, b in _directed_edges(topology.faces[index]):
            if a != b:
                by_edge.setdefault(_undirected(a, b), []).append(index)
    remaining = set(faces)
    regions = []
    while remaining:
        start = min(remaining)
        region, stack = [], [start]
        remaining.remove(start)
        while stack:
            index = stack.pop()
            region.append(index)
            for a, b in _directed_edges(topology.faces[index]):
                if a == b:
                    continue
                for other in by_edge.get(_undirected(a, b), ()):
                    if other in remaining:
                        remaining.remove(other)
                        stack.append(other)
        regions.append(sorted(region))
    return regions


def _boundary_edges(topology, region):
    """Directed edges used by exactly one face of the region.

    The direction is the one that face traverses, which is what orients
    a new wall or ring outward. An edge two selected faces share is
    inside the region and gets no wall; the diagonal between a box
    top's two triangles is the everyday case. Zero-area pole
    triangles do not count: their edges are the real faces' edges
    already, and counting them would hide a true border.
    """
    region = [index for index in region if _has_area(topology, index)]
    counts = {}
    for index in region:
        for a, b in _directed_edges(topology.faces[index]):
            if a != b:
                edge = _undirected(a, b)
                counts[edge] = counts.get(edge, 0) + 1
    boundary = []
    for index in region:
        for a, b in _directed_edges(topology.faces[index]):
            if a != b and counts[_undirected(a, b)] == 1:
                boundary.append((a, b))
    return boundary


def _quad_triangles(a, b, c, d):
    """One honest quad as two triangles, a-b-c-d around the loop."""
    return [(a, b, c), (a, c, d)]


def _border_quad(key, a, b, moved_b, moved_a):
    """Corners of one new wall or ring quad, with 0..1 UVs.

    The quad gets render vertices of its own, so it shades crisp
    against the faces it joins and its texture is one whole tile
    rather than a smear of its neighbours' UVs.
    """
    return _quad_triangles(
        _corner(key + ("a",), a, (0.0, 0.0)),
        _corner(key + ("b",), b, (1.0, 0.0)),
        _corner(key + ("moved-b",), moved_b, (1.0, 1.0)),
        _corner(key + ("moved-a",), moved_a, (0.0, 1.0)))


def extrude_faces(mesh, mode, selection, distance):
    """Extrude the selected faces by ``distance`` cm.

    Each edge-connected region moves as one piece along its
    area-weighted normal — a big face steers more than a sliver, and
    a flat box top goes straight up. A negative distance extrudes
    the other way, into the shape. Walls (two triangles each) are
    built only on the region's border, never on edges selected faces
    share, and the moved cap keeps the original faces' UVs and seam
    groups at their original indices. Walls get their own 0..1 UVs
    and crisp normals.

    A region whose face normals cancel out — a whole closed box is
    the plain case — has no direction to extrude in and is refused
    in plain words rather than given an invented one. Returns
    ``(new mesh, "face", cap face indices)``.
    """
    distance = _finite(
        distance,
        "Enter an extrude distance in cm, such as 10 or -10.")
    if distance == 0.0:
        raise MeshEditError(
            "An extrude distance of zero would not change anything. "
            "Enter a distance in cm, such as 10 or -10.")
    topology, selected = _faces_to_change(mesh, mode, selection)
    real = _faces_with_area(topology, selected, "extruded")

    caps = {}
    walls = []
    for region_index, region in enumerate(
            _components(topology, selected)):
        if not real.intersection(region):
            raise _no_area_error("extruded")
        total = (0.0, 0.0, 0.0)
        weight = 0.0
        for index in region:
            points = [topology.vertex_positions[v]
                      for v in topology.faces[index]]
            normal = _cross(*points)  # twice the area, so area-weighted
            total = _add(total, normal)
            weight += _length(normal)
        if _length(total) <= weight * 1e-12:
            raise MeshEditError(
                "Those faces point every way at once, so there is no "
                "one direction to extrude them in. Select one side "
                "of the shape instead.")
        offset = _scale(total, distance / _length(total))
        # One moved position per editable vertex of the region, so
        # cap and walls meet at exact positions and stay one vertex
        # in the new topology.
        moved = {v: _add(topology.vertex_positions[v], offset)
                 for index in region for v in topology.faces[index]}
        for index in region:
            caps[index] = tuple(
                _original_corner(
                    mesh, render,
                    key=("extrude-cap", region_index, render),
                    position=moved[vertex])
                for render, vertex in zip(
                    _face_render_indices(mesh, index),
                    topology.faces[index]))
        for a, b in _boundary_edges(topology, region):
            walls.extend(_border_quad(
                ("extrude-wall", region_index, a, b),
                topology.vertex_positions[a],
                topology.vertex_positions[b], moved[b], moved[a]))

    triangles = [caps[index] if index in caps
                 else _original_triangle(mesh, index)
                 for index in range(topology.face_count)]
    return _build(triangles + walls), "face", set(selected)


def inset_faces(mesh, mode, selection, amount):
    """Inset the selected faces by ``amount`` cm.

    Each edge-connected region keeps its faces, shrunk, with a new
    border ring (two triangles per border edge) between the old
    border and the shrunk one. The inner faces keep the original
    UVs and seam groups at their original indices; the ring gets its
    own 0..1 UVs and crisp normals. Vertices inside a region stay
    where they are — only the border moves.

    The method, honestly: every border corner travels ``amount`` cm
    straight toward the region's area-weighted center. The amount is
    how far the corners travel, not the perpendicular width of the
    ring, and the method suits convex or near-convex regions. A
    deeply concave region, or one whose center falls outside it, can
    fold — so a result whose inner faces flip or collapse is refused
    as too large instead of being handed back broken. Returns
    ``(new mesh, "face", inner face indices)``.
    """
    amount = _finite(
        amount, "Enter an inset amount in cm, such as 5.")
    if amount <= 0.0:
        raise MeshEditError(
            "Enter an inset amount above zero, in cm, such as 5.")
    topology, selected = _faces_to_change(mesh, mode, selection)
    real = _faces_with_area(topology, selected, "inset")
    too_large = MeshEditError(
        "That inset is too large for these faces. The border would "
        "reach or cross the middle. Try a smaller amount.")

    inners = {}
    rings = []
    for region_index, region in enumerate(
            _components(topology, selected)):
        if not real.intersection(region):
            raise _no_area_error("inset")
        boundary = _boundary_edges(topology, region)
        if not boundary:
            raise MeshEditError(
                "Those faces have no outside border to inset. Select "
                "one side of the shape instead.")
        center = (0.0, 0.0, 0.0)
        weight = 0.0
        for index in region:
            points = [topology.vertex_positions[v]
                      for v in topology.faces[index]]
            area = _length(_cross(*points))
            middle = _scale(_add(_add(points[0], points[1]),
                                 points[2]), 1.0 / 3.0)
            center = _add(center, _scale(middle, area))
            weight += area
        center = _scale(center, 1.0 / weight)

        moved = {}
        for a, b in boundary:
            for vertex in (a, b):
                if vertex in moved:
                    continue
                point = topology.vertex_positions[vertex]
                toward = _sub(center, point)
                if amount >= _length(toward):
                    raise too_large
                moved[vertex] = _add(
                    point, _scale(toward, amount / _length(toward)))

        def place(vertex):
            return moved.get(vertex, topology.vertex_positions[vertex])

        for index in region:
            face = topology.faces[index]
            before = _cross(*[topology.vertex_positions[v]
                              for v in face])
            after = _cross(*[place(v) for v in face])
            if index in real and (_length(after) <= _AREA_EPSILON
                                  or _dot(before, after) <= 0.0):
                raise too_large
            inners[index] = tuple(
                _original_corner(
                    mesh, render,
                    key=("inset-inner", region_index, render),
                    position=place(vertex))
                for render, vertex in zip(
                    _face_render_indices(mesh, index), face))
        for a, b in boundary:
            quad = _border_quad(
                ("inset-ring", region_index, a, b),
                topology.vertex_positions[a],
                topology.vertex_positions[b], moved[b], moved[a])
            for triangle in quad:
                if _length(_cross(*[corner[1] for corner in triangle])) \
                        <= _AREA_EPSILON:
                    raise too_large
            rings.extend(quad)

    triangles = [inners[index] if index in inners
                 else _original_triangle(mesh, index)
                 for index in range(topology.face_count)]
    return _build(triangles + rings), "face", set(selected)


def merge_vertices(mesh, mode, selection):
    """Merge the selected vertices into one, at their center.

    The vertices are the ones the selection names in any mode: the
    corners themselves, an edge's ends, or a face's corners. Faces
    the merge collapses — a repeated corner, or no area left — are
    dropped; surviving corners keep their UVs and seam groups, so a
    merged box corner is still split per face for its texture. If
    merging removes the last face that used the vertex, the lone
    vertex itself is kept, ready to build a face from. Returns
    ``(new mesh, "vertex", {merged vertex})`` in the new topology.
    """
    _check_mode(mode)
    topology = MeshTopology(mesh)
    vertices = topology.selected_vertices(
        mode, _valid_selection(topology, mode, selection))
    if len(vertices) < 2:
        raise MeshEditError(
            "Select at least two vertices to merge into one.")
    center = tuple(
        sum(topology.vertex_positions[v][i] for v in vertices)
        / len(vertices) for i in range(3))

    triangles = []
    used = False
    for index, face in enumerate(topology.faces):
        if not vertices.intersection(face):
            # Untouched faces ride through exactly, including a
            # sphere's zero-area pole triangles: only faces this
            # merge collapses are dropped.
            triangles.append(_original_triangle(mesh, index))
            continue
        mapped = ["merged" if v in vertices else v for v in face]
        if len(set(mapped)) < 3:
            continue
        points = [center if v in vertices
                  else topology.vertex_positions[v] for v in face]
        if _length(_cross(*points)) <= _AREA_EPSILON:
            continue
        used = used or "merged" in mapped
        triangles.append(tuple(
            _original_corner(mesh, render, key=("merge", render),
                             position=center)
            if vertex in vertices
            else _original_corner(mesh, render)
            for render, vertex in zip(
                _face_render_indices(mesh, index), face)))
    if not triangles:
        raise MeshEditError(
            "Merging those vertices would leave no faces at all. "
            "Select fewer vertices, or delete the shape instead.")

    extra = ()
    if not used:
        copies = [render for v in sorted(vertices)
                  for render in topology.vertex_render_indices[v]]
        uv = tuple(sum(_stored(mesh, "uvs", r, 2)[i] for r in copies)
                   / len(copies) for i in range(2)) if copies \
            else (0.0, 0.0)
        extra = (_corner(("merge", "lone"), center, uv),)
    result = _build(triangles, extra)
    # Exact positions are the topology, so the merged vertex is the
    # one at the center — including when the center lands exactly on
    # a vertex that was already there.
    merged = MeshTopology(result).vertex_positions.index(center)
    return result, "vertex", {merged}


def _midpoint_corner(mesh, first, second):
    """The render vertex halfway along one stored edge.

    Keyed by the pair of original render vertices, so two faces that
    shared the edge's render vertices share this midpoint too and
    stay smooth, while faces split at a UV seam each get a midpoint
    carrying their own side's interpolated UV.
    """
    def average(field, width):
        a = _stored(mesh, field, first, width)
        b = _stored(mesh, field, second, width)
        return tuple((a[i] + b[i]) / 2.0 for i in range(width))

    normal = average("normals", 3)
    if _length(normal) <= _AREA_EPSILON:
        normal = (0.0, 0.0, 1.0)
    return _corner(("midpoint", min(first, second), max(first, second)),
                   average("positions", 3), average("uvs", 2), normal)


def _retriangulate(corners, midpoints):
    """One triangle split at the given edge midpoints.

    ``midpoints[i]`` sits on the edge from corner i to the next, or
    is None. One split edge makes two triangles, two make three, and
    three make the usual four — every case keeps the original winding
    and uses the midpoints it was given, which is what leaves no
    T-junction against a subdivided neighbour.
    """
    split = [i for i, m in enumerate(midpoints) if m is not None]
    if not split:
        return [tuple(corners)]
    if len(split) == 3:
        a, b, c = corners
        ab, bc, ca = midpoints
        return [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
    if len(split) == 1:
        i = split[0]
        a, b, c = (corners[i], corners[(i + 1) % 3],
                   corners[(i + 2) % 3])
        return [(a, midpoints[i], c), (midpoints[i], b, c)]
    # Two split edges always meet at one corner: the corner opposite
    # the unsplit edge. That corner keeps its own small triangle and
    # the rest of the face is a quad.
    unsplit = ({0, 1, 2} - set(split)).pop()
    b = (unsplit + 2) % 3
    a, c = (b + 2) % 3, (b + 1) % 3
    first, second = midpoints[a], midpoints[b]
    return [(first, corners[b], second),
            (corners[a], first, second),
            (corners[a], second, corners[c])]


def subdivide_faces(mesh, mode, selection):
    """Subdivide the selected faces, with no cracks left behind.

    Each selected triangle becomes four, split at its edge midpoints.
    A neighbour sharing a split edge is retriangulated around the
    same midpoint — two triangles for one shared edge, three for two,
    four when selected faces surround it — so the mesh stays
    conforming: no T-junctions, and a watertight shape stays
    watertight. Original corners keep their UVs and seam groups;
    midpoint UVs are interpolated per face, so a texture crossing a
    subdivided face does not move. Faces keep their relative order,
    each replaced by its children. A zero-area pole triangle is
    carried through unchanged — it has no surface to split — and
    counts as its own child when it was selected. Returns
    ``(new mesh, "face", children of the selected faces)``.
    """
    topology, selected = _faces_to_change(mesh, mode, selection)
    real = _faces_with_area(topology, selected, "subdivided")
    split = {_undirected(a, b) for index in real
             for a, b in _directed_edges(topology.faces[index])}

    triangles = []
    children = set()
    for index, face in enumerate(topology.faces):
        renders = _face_render_indices(mesh, index)
        corners = [_original_corner(mesh, r) for r in renders]
        if len(set(face)) < 3:
            pieces = [tuple(corners)]
        else:
            midpoints = [
                _midpoint_corner(mesh, renders[i],
                                 renders[(i + 1) % 3])
                if _undirected(face[i], face[(i + 1) % 3]) in split
                else None
                for i in range(3)]
            pieces = _retriangulate(corners, midpoints)
        if index in selected:
            children.update(range(len(triangles),
                                  len(triangles) + len(pieces)))
        triangles.extend(pieces)
    return _build(triangles), "face", children


def duplicate_geometry(mesh, mode, selection, offset):
    """Copy the selected faces, moved by ``offset`` cm.

    The copy keeps the original UVs and seam groups and is appended
    after the untouched original faces. The offset may not be zero:
    editable vertices are exact positions, so a copy left exactly in
    place would be the same vertices, not a copy anyone could move.
    Returns ``(new mesh, "face", copied face indices)``.
    """
    message = ("Enter how far to move the copy, in cm: an x, a y, "
               "and a z, such as 10, 0, 0.")
    if isinstance(offset, (str, bytes)):
        raise MeshEditError(message)
    try:
        items = tuple(offset)
    except TypeError:
        raise MeshEditError(message) from None
    if len(items) != 3:
        raise MeshEditError(message)
    offset = tuple(_finite(v, message) for v in items)
    if offset == (0.0, 0.0, 0.0):
        raise MeshEditError(
            "A copy left exactly in place would be the same "
            "vertices, not a copy. Move it at least a little, in cm.")
    topology, selected = _faces_to_change(mesh, mode, selection)

    triangles = [_original_triangle(mesh, index)
                 for index in range(topology.face_count)]
    copied = set()
    for index in sorted(selected):
        copied.add(len(triangles))
        triangles.append(tuple(
            _original_corner(
                mesh, render, key=("duplicate", render),
                position=_add(_stored(mesh, "positions", render, 3),
                              offset))
            for render in _face_render_indices(mesh, index)))
    return _build(triangles), "face", copied


def separate_geometry(mesh, mode, selection):
    """Split the selected faces out as geometry of their own.

    Returns ``(remaining mesh, separated mesh)``, both in the same
    local space with their UVs and seam groups untouched, so the
    caller can put the separated half in a new object under the same
    transform and nothing on screen moves. Separating nothing, or
    everything, is refused in plain words.
    """
    topology, selected = _faces_to_change(mesh, mode, selection)
    if len(selected) >= topology.face_count:
        raise MeshEditError(
            "That is every face in the shape, so nothing would be "
            "left behind. Select only the part to separate.")
    remaining = [_original_triangle(mesh, index)
                 for index in range(topology.face_count)
                 if index not in selected]
    separated = [_original_triangle(mesh, index)
                 for index in range(topology.face_count)
                 if index in selected]
    return _build(remaining), _build(separated)


def create_face(mesh, mode, selection):
    """Make a face from the selected vertices or edge ends.

    Three vertices make one triangle. More are ordered by angle
    around their center in a projection plane through the selection
    (the exact plane when they are flat, which is the usual case) and
    fan-triangulated into honest triangles sharing the first corner.
    That ordering suits convex, fairly flat selections; a concave or
    doubled-back set whose fan would fold or collapse is refused in
    plain words rather than built broken. So are fewer than three
    vertices, vertices in a line, a vertex sitting in the middle of
    the rest, and a triangle the mesh already has.

    The new face takes its facing from the faces around it when they
    share its border — closing a hole faces the same way as the shape
    — and otherwise faces the positive side of its main axis, so a
    flat face in the ground plane faces up. Its UVs are a deliberate
    planar 0..1 map of the selection, and it gets render vertices of
    its own, so its normal is its own. Returns
    ``(new mesh, "face", new face indices)``.
    """
    _check_mode(mode)
    if mode == "face":
        raise MeshEditError(
            "A new face is made from corners, not from faces. "
            "Switch to vertex or edge select and pick the corners.")
    topology = MeshTopology(mesh)
    vertices = sorted(topology.selected_vertices(
        mode, _valid_selection(topology, mode, selection)))
    if len(vertices) < 3:
        raise MeshEditError(
            "Select at least three vertices to make a face.")
    points = {v: topology.vertex_positions[v] for v in vertices}
    center = tuple(sum(points[v][i] for v in vertices) / len(vertices)
                   for i in range(3))

    # A projection plane without a matrix library: one axis toward
    # the corner farthest from the center, the other toward the
    # corner farthest from that line. Flat selections get their own
    # exact plane; bent ones get the plane of their widest spread.
    farthest = max(vertices,
                   key=lambda v: _dot(_sub(points[v], center),
                                      _sub(points[v], center)))
    spread = _sub(points[farthest], center)
    if _length(spread) <= 1e-9:
        raise MeshEditError(
            "Those vertices are all in one place. Select corners "
            "that spread out into a face.")
    first_axis = _scale(spread, 1.0 / _length(spread))

    def off_line(vertex):
        delta = _sub(points[vertex], center)
        return _sub(delta, _scale(first_axis, _dot(delta, first_axis)))

    widest = max(vertices, key=lambda v: _length(off_line(v)))
    if _length(off_line(widest)) <= 1e-9:
        raise MeshEditError(
            "Those vertices are in a straight line, so they have no "
            "face between them. Pick a corner off the line too.")
    second_axis = _scale(off_line(widest),
                         1.0 / _length(off_line(widest)))
    normal = _cross_vectors(first_axis, second_axis)
    # Re-aim the plane's axes at the world axis lying flattest in it,
    # so the UVs of a box top run along the box rather than along a
    # diagonal toward whichever corner was farthest away.
    world = min(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                key=lambda axis: abs(_dot(normal, axis)))
    first_axis = _sub(world, _scale(normal, _dot(world, normal)))
    first_axis = _scale(first_axis, 1.0 / _length(first_axis))
    second_axis = _cross_vectors(normal, first_axis)
    flat = {v: (_dot(_sub(points[v], center), first_axis),
                _dot(_sub(points[v], center), second_axis))
            for v in vertices}
    if any(math.hypot(*flat[v]) <= 1e-9 for v in vertices):
        raise MeshEditError(
            "One selected vertex sits in the middle of the rest. "
            "Select just the outside corners of the face.")
    order = sorted(vertices,
                   key=lambda v: (math.atan2(flat[v][1], flat[v][0]), v))

    def fan(loop):
        return [(loop[0], loop[i], loop[i + 1])
                for i in range(1, len(loop) - 1)]

    for a, b, c in fan(order):
        signed = ((flat[b][0] - flat[a][0]) * (flat[c][1] - flat[a][1])
                  - (flat[b][1] - flat[a][1])
                  * (flat[c][0] - flat[a][0]))
        if signed <= _AREA_EPSILON:
            raise MeshEditError(
                "Those corners do not make a clean face. They may "
                "double back, bend too far, or cave inward. Select "
                "the corners of one fairly flat, convex face, or "
                "build it a triangle at a time.")
    existing = {tuple(sorted(face)) for face in topology.faces
                if len(set(face)) == 3}
    if any(tuple(sorted(triangle)) in existing
           for triangle in fan(order)):
        raise MeshEditError(
            "The shape already has a face between those corners.")

    # Facing: a border edge the mesh already traverses one way should
    # be traversed the other way by the new face, exactly as two
    # faces of one surface meet. With no such hint, face the positive
    # side of the main axis.
    traversed = {}
    for face in topology.faces:
        for edge in _directed_edges(face):
            traversed[edge] = traversed.get(edge, 0) + 1
    loop = [(order[i], order[(i + 1) % len(order)])
            for i in range(len(order))]
    keep = sum(traversed.get((b, a), 0) for a, b in loop)
    flip = sum(traversed.get((a, b), 0) for a, b in loop)
    main = max(range(3), key=lambda i: abs(normal[i]))
    if flip > keep or (flip == keep and normal[main] < 0.0):
        order = [order[0]] + list(reversed(order[1:]))
        normal = _scale(normal, -1.0)
        # The plane's second axis flips with the facing, so the UVs
        # are not mirrored when the face is seen from the front.
        flat = {v: (x, -y) for v, (x, y) in flat.items()}

    lows = [min(flat[v][i] for v in vertices) for i in range(2)]
    spans = [max(flat[v][i] for v in vertices) - lows[i]
             for i in range(2)]
    corners = {
        v: _corner(("created", v), points[v],
                   tuple((flat[v][i] - lows[i]) / spans[i]
                         if spans[i] > 0.0 else 0.0 for i in range(2)),
                   normal)
        for v in vertices}
    triangles = [_original_triangle(mesh, index)
                 for index in range(topology.face_count)]
    created = set()
    for triangle in fan(order):
        created.add(len(triangles))
        triangles.append(tuple(corners[v] for v in triangle))
    return _build(triangles), "face", created


def join_meshes(target_mesh, other_mesh):
    """Append one mesh's geometry to another's.

    ``other_mesh`` must already be transformed into the target's
    local space; this only joins the geometry. Both sides keep their
    UVs and seam groups exactly, and the joined render vertices stay
    a group of their own — there is no hidden weld, beyond the M1
    rule that corners at one exact position are one editable vertex.
    Returns ``(new mesh, "face", joined face indices)``.
    """
    target = MeshTopology(target_mesh)
    other = MeshTopology(other_mesh)
    if not target.face_count:
        raise MeshEditError(
            "The shape being joined onto has no faces.")
    if not other.face_count:
        raise MeshEditError("The shape being joined in has no faces.")
    triangles = [_original_triangle(target_mesh, index)
                 for index in range(target.face_count)]
    triangles.extend(_original_triangle(other_mesh, index,
                                        group="joined")
                     for index in range(other.face_count))
    return (_build(triangles), "face",
            set(range(target.face_count, len(triangles))))


# ---------------------------------------------------------------------
# M4 — mesh precision tools.
#
# Reblend's meshes are triangles, and these tools do not pretend
# otherwise. There are no hidden quads for a loop to follow and no
# n-gon for a knife to leave behind, so each tool says exactly what
# geometry it works with:
#
# * Loop cut is a plane square to one selected edge, cut through
#   that edge's connected shape. On a box or cylinder that is the
#   familiar loop around the shape, diagonals included, because
#   the diagonals are real edges and the plane crosses them too.
# * Knife is a plane through two clicked points and the viewing
#   direction, cut through the selected faces only. Neighbours
#   sharing a cut edge are retriangulated around the same point,
#   so the cut leaves no crack.
# * Bevel trims each face beside a selected edge back by the width,
#   measured square to the edge inside that face, then fills the
#   gap with a strip and fills the corners where strips meet. A
#   trimmed triangle is still a triangle; points a neighbour puts
#   on a shared edge are triangulated in, never left as a
#   T-junction.
#
# Cut points are shared exactly between the faces around an edge,
# UVs at a cut are interpolated from the face being cut, and a
# face a tool does not touch keeps its corners, UVs, and seams.
# New bevel strips and corner caps get deliberate 0..1 UVs and
# render vertices of their own, so they shade crisp. Normals are
# rebuilt from the resulting faces, as in M3 — with one deliberate
# exception, Shade smooth, whose docstring says what a later edit
# does to it. No vertex, face, or selection cap anywhere; an
# invalid selection or amount raises MeshEditError in plain words
# and changes nothing.

PIVOT_MODES = ("selection", "bounds", "origin")
ORIENTATION_MODES = ("world", "local")


def pivot_point(topology, mode, selection, pivot):
    """The local point a gizmo transform works around, or None.

    ``selection`` is the middle of the selected vertices, each
    vertex counting once. ``bounds`` is the middle of the box
    around them, which stays put when one side of a selection is
    denser than the other. ``origin`` is the object's own origin,
    so a selection can swing or scale around the point the object
    was built on. Nothing selected is None in every mode: a pivot
    with nothing to transform is not a gizmo.
    """
    if pivot not in PIVOT_MODES:
        raise ValueError(f"unknown pivot: {pivot!r}")
    vertices = topology.selected_vertices(mode, selection)
    if not vertices:
        return None
    if pivot == "origin":
        return (0.0, 0.0, 0.0)
    points = [topology.vertex_positions[v] for v in vertices]
    if pivot == "bounds":
        return tuple((min(p[i] for p in points)
                      + max(p[i] for p in points)) / 2.0
                     for i in range(3))
    return tuple(sum(p[i] for p in points) / len(points)
                 for i in range(3))


def proportional_weights(topology, vertices, radius):
    """How much of a transform each vertex takes, by distance.

    Selected vertices take all of it. A vertex inside ``radius``
    cm of the nearest selected vertex takes a smooth share that
    starts at all of it beside the selection and eases to none at
    the rim — (1 - (d/r)^2)^2, flat at both ends, so neither the
    selection nor the rim creases. Distance is straight through
    space in the object's own centimetres, not along the surface:
    a thin wall's far side inside the radius moves too, and the
    radius is the user's to shrink. Vertices at or past the rim
    are not in the result at all.
    """
    radius = _finite(
        radius, "Enter a proportional radius in cm, such as 50.")
    if radius <= 0.0:
        raise MeshEditError(
            "Enter a proportional radius above zero, in cm, "
            "such as 50.")
    chosen = {int(v) for v in vertices
              if 0 <= int(v) < topology.vertex_count}
    if not chosen:
        return {}
    near = [topology.vertex_positions[v] for v in chosen]
    weights = {}
    for vertex, point in enumerate(topology.vertex_positions):
        if vertex in chosen:
            weights[vertex] = 1.0
            continue
        distance = min(_length(_sub(point, other)) for other in near)
        if distance < radius:
            share = 1.0 - (distance / radius) ** 2
            weights[vertex] = share * share
    return weights


def _point3(value, message):
    if isinstance(value, (str, bytes)):
        raise MeshEditError(message)
    try:
        items = tuple(value)
    except TypeError:
        raise MeshEditError(message) from None
    if len(items) != 3:
        raise MeshEditError(message)
    return tuple(_finite(v, message) for v in items)


def _lerp(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(len(a)))


def _cut_corner(mesh, first, second, t, position, tag):
    """A render vertex where a cut crosses one stored edge.

    ``position`` is worked out once for the editable edge and
    handed to every face around it, so the faces meet at one exact
    vertex however they are split for UVs. The UV is this face's
    own, interpolated along its stored edge, and the key names the
    pair of render vertices: faces that shared the edge's render
    vertices share the cut point and stay smooth, faces split at a
    seam each keep their own side's texture.
    """
    normal = _lerp(_stored(mesh, "normals", first, 3),
                   _stored(mesh, "normals", second, 3), t)
    if _length(normal) <= _AREA_EPSILON:
        normal = (0.0, 0.0, 1.0)
    return _corner(
        (tag, min(first, second), max(first, second)), position,
        _lerp(_stored(mesh, "uvs", first, 2),
              _stored(mesh, "uvs", second, 2), t), normal)


def _plane_splits(topology, faces, point, normal):
    """(edge -> cut point, cut segments) for one plane.

    Only the given faces steer the cut: an edge is split when one
    of them has corners strictly on both sides of the plane, and
    the point is worked out from the edge's own ends in their own
    order, so every face around the edge is handed the identical
    position. A corner already on the plane is a cut end as it
    stands, never a new vertex beside itself.
    """
    splits = {}
    segments = []
    for index in sorted(faces):
        face = topology.faces[index]
        if len(set(face)) < 3 or not _has_area(topology, index):
            continue
        distances = [_dot(_sub(topology.vertex_positions[v], point),
                          normal) for v in face]
        signs = [0 if abs(d) <= 1e-9 else (1 if d > 0.0 else -1)
                 for d in distances]
        if 1 not in signs or -1 not in signs:
            continue
        ends = []
        for i in range(3):
            a, b = face[i], face[(i + 1) % 3]
            if signs[i] == 0:
                ends.append(topology.vertex_positions[a])
            if signs[i] * signs[(i + 1) % 3] < 0:
                edge = _undirected(a, b)
                if edge not in splits:
                    first, second = edge
                    low = _dot(_sub(topology.vertex_positions[first],
                                    point), normal)
                    high = _dot(_sub(topology.vertex_positions[second],
                                     point), normal)
                    splits[edge] = _lerp(
                        topology.vertex_positions[first],
                        topology.vertex_positions[second],
                        low / (low - high))
                ends.append(splits[edge])
        ends = list(dict.fromkeys(ends))
        if len(ends) == 2:
            segments.append(tuple(ends))
    return splits, segments


def _rebuild_with_splits(mesh, topology, splits, tag):
    """Every face retriangulated around the split edges it has.

    The M3 subdivide retriangulation, reused: a face the cut
    crosses gains the cut as a real edge, and a neighbour sharing
    one split edge is split around the same point, which is what
    leaves the mesh conforming. Zero-area pole triangles ride
    through unchanged, as they do in Subdivide.
    """
    triangles = []
    for index, face in enumerate(topology.faces):
        renders = _face_render_indices(mesh, index)
        corners = [_original_corner(mesh, r) for r in renders]
        if len(set(face)) < 3:
            triangles.append(tuple(corners))
            continue
        points = []
        for i in range(3):
            a, b = face[i], face[(i + 1) % 3]
            position = splits.get(_undirected(a, b))
            if position is None:
                points.append(None)
                continue
            start = topology.vertex_positions[a]
            along = _sub(topology.vertex_positions[b], start)
            t = _dot(_sub(position, start), along) / _dot(along, along)
            points.append(_cut_corner(mesh, renders[i],
                                      renders[(i + 1) % 3], t,
                                      position, tag))
        triangles.extend(_retriangulate(corners, points))
    return _build(triangles)


def _cut_edge_selection(mesh, segments):
    """The new topology's edge indices for cut segments, by position."""
    topology = MeshTopology(mesh)
    at = {point: vertex for vertex, point
          in enumerate(topology.vertex_positions)}
    found = set()
    for a, b in segments:
        if a in at and b in at and at[a] != at[b]:
            edge = topology.edge_index.get(_undirected(at[a], at[b]))
            if edge is not None:
                found.add(edge)
    return found


def loop_cut(mesh, mode, selection, offset):
    """Cut a loop around a shape, square to one selected edge.

    Triangles have no quad ring to follow, so the loop is stated
    honestly: a plane square to the selected edge, through a point
    ``offset`` cm from the edge's middle, cut through every face
    of that edge's connected shape that the plane crosses. Zero
    cuts the middle. A positive offset moves toward the positive
    end of the edge's main axis — up a standing edge, along +X a
    lying one — and a negative offset the other way. On a box or a
    cylinder the result is the familiar loop all the way around,
    with a vertex where the plane crosses a diagonal as well as
    where it crosses a border, because the diagonals are real.
    A bent shape the plane crosses twice is cut in both places;
    a separate shape in the same object is not touched at all.

    The cut must land between the edge's ends. Returns
    ``(new mesh, "edge", the cut edges)``, so the loop comes back
    selected and ready to move.
    """
    _check_mode(mode)
    offset = _finite(
        offset,
        "Enter how far from the edge's middle to cut, in cm. "
        "Zero cuts the middle.")
    if mode != "edge":
        raise MeshEditError(
            "A loop cut starts from one edge. Switch to edge "
            "select and pick the edge the loop should cross.")
    topology = MeshTopology(mesh)
    chosen = _valid_selection(topology, mode, selection)
    if len(chosen) != 1:
        raise MeshEditError(
            "Select exactly one edge for a loop cut. The loop "
            "runs square to that edge, all the way around.")
    edge = topology.edges[chosen.pop()]
    a, b = (topology.vertex_positions[v] for v in edge)
    along = _sub(b, a)
    length = _length(along)
    if length <= _AREA_EPSILON:
        raise MeshEditError(
            "That edge has no length to cut across. Pick a real "
            "edge of the shape.")
    main = max(range(3), key=lambda i: abs(along[i]))
    if along[main] < 0.0:
        along = _scale(along, -1.0)
    if abs(offset) >= length / 2.0:
        raise MeshEditError(
            f"That cut would land on or past the end of the edge. "
            f"The edge is {length:.1f} cm long, and the Amount is "
            f"centimetres from its middle, so it needs to stay "
            f"inside {length / 2.0:.1f} cm either way.")
    direction = _scale(along, 1.0 / length)
    point = _add(_lerp(a, b, 0.5), _scale(direction, offset))
    region = next(
        (faces for faces in _components(
            topology, set(range(topology.face_count)))
         if any(edge in {_undirected(x, y)
                         for x, y in _directed_edges(topology.faces[i])}
                for i in faces)), [])
    splits, segments = _plane_splits(topology, region, point, direction)
    if not splits:
        raise MeshEditError(
            "That cut lands on geometry that is already there, so "
            "there is nothing new to cut. Move the Amount a little.")
    result = _rebuild_with_splits(mesh, topology, splits, "loop-cut")
    return result, "edge", _cut_edge_selection(result, segments)


def knife_cut(mesh, mode, selection, start, end, view_direction):
    """Cut the selected faces along the line between two points.

    The knife is the plane through ``start``, ``end``, and the
    viewing direction — the line as it was drawn on screen, given
    depth — and only the selected faces steer it. The cut runs
    across each selected face the plane crosses, edge to edge, so
    clicking two points on a panel cuts the panel and nothing
    behind it. A neighbour sharing a cut edge is retriangulated
    around the same point rather than left with a crack, and its
    surface does not move. Clicks that line up with the view, or a
    line that misses the selected faces, are refused in plain
    words. Returns ``(new mesh, "edge", the cut edges)``.
    """
    message = "Click two points on the selected faces to cut between."
    start = _point3(start, message)
    end = _point3(end, message)
    view = _point3(view_direction, message)
    along = _sub(end, start)
    if _length(along) <= _AREA_EPSILON:
        raise MeshEditError(
            "Those two clicks landed in one place. Click two "
            "points apart on the selected faces.")
    normal = _cross_vectors(along, view)
    if _length(normal) <= _AREA_EPSILON * _length(along):
        raise MeshEditError(
            "That line points straight at the camera, so it has "
            "no cut to make. Turn the view a little and click again.")
    normal = _scale(normal, 1.0 / _length(normal))
    topology, selected = _faces_to_change(mesh, mode, selection)
    real = _faces_with_area(topology, selected, "cut")
    splits, segments = _plane_splits(topology, real, start, normal)
    if not splits:
        raise MeshEditError(
            "That line does not cross the selected faces, so "
            "nothing was cut. Click two points on them.")
    result = _rebuild_with_splits(mesh, topology, splits, "knife")
    return result, "edge", _cut_edge_selection(result, segments)


def _edge_faces(topology):
    """Undirected edge -> [(face, from, to)] in face order."""
    found = {}
    for index, face in enumerate(topology.faces):
        for a, b in _directed_edges(face):
            if a != b:
                found.setdefault(_undirected(a, b), []).append(
                    (index, a, b))
    return found


def _barycentric(point, a, b, c):
    u, v, w = _sub(b, a), _sub(c, a), _sub(point, a)
    uu, uv, vv = _dot(u, u), _dot(u, v), _dot(v, v)
    bottom = uu * vv - uv * uv
    if abs(bottom) <= _AREA_EPSILON:
        return (1.0, 0.0, 0.0)
    second = (_dot(w, u) * vv - _dot(w, v) * uv) / bottom
    third = (_dot(w, v) * uu - _dot(w, u) * uv) / bottom
    return (1.0 - second - third, second, third)


def _face_uv_at(mesh, topology, index, point):
    """One face's own UV at a point in its plane, seams and all."""
    weights = _barycentric(
        point, *[topology.vertex_positions[v]
                 for v in topology.faces[index]])
    uvs = [_stored(mesh, "uvs", r, 2)
           for r in _face_render_indices(mesh, index)]
    return tuple(sum(weights[j] * uvs[j][i] for j in range(3))
                 for i in range(2))


def _triangulate_polygon(corners, facing=None):
    """Triangles for one ordered polygon, or None if it folds.

    The split is searched, not assumed: a polygon can carry
    points lying flat along one of its edges — a face a bevel put
    points on, or a corner cap — and a fan from an arbitrary
    corner, or clipping the first ear that offers, can leave
    three of those points as a sliver with no area. A flat face
    passes its facing, and every triangle must agree with it. A
    corner cap is bent by nature, so it passes none and takes
    the split with the least surface, which is the one that
    hugs the corner instead of bridging across it. The polygons
    here are one face or one corner, so the search is small.
    """
    own = list(corners)

    def sound(ids):
        normal = _cross(*[own[i][1] for i in ids])
        return _length(normal) > _AREA_EPSILON and (
            facing is None or _dot(normal, facing) > 0.0)

    def area(ids):
        return _length(_cross(*[own[i][1] for i in ids]))

    def split(ids):
        if len(ids) == 3:
            return [ids] if sound(ids) else None
        best = None
        for k in range(1, len(ids) - 1):
            triangle = (ids[0], ids[k], ids[-1])
            if not sound(triangle):
                continue
            left = split(ids[:k + 1]) if k >= 2 else []
            right = split(ids[k:]) if len(ids) - k >= 3 else []
            if left is None or right is None:
                continue
            found = left + [triangle] + right
            if facing is not None:
                return found
            if best is None or sum(map(area, found)) \
                    < sum(map(area, best)):
                best = found
        return best

    found = split(tuple(range(len(own)))) if len(own) >= 3 else None
    return None if found is None else [
        tuple(own[i] for i in ids) for ids in found]


def bevel_edges(mesh, mode, selection, width):
    """Chamfer the selected edges by ``width`` cm.

    The width is measured square to the edge, inside each face
    beside it: both faces are trimmed back by that much and a
    flat strip of two triangles fills the gap, so a standing box
    corner bevels to a standing chamfer however its sides are
    triangulated. Where strips meet at a corner, the gap they
    leave is capped; where a bevel ends against plain faces, the
    small corner gap is capped too, and a plain face whose shared
    edge gained a point is triangulated around that point. The
    result is conforming — a closed shape stays closed — and the
    strip is one flat chamfer, not a rounded profile. A diagonal
    beside a bevelled edge is a real edge, so where the chamfer
    meets one its end can kink along that diagonal instead of
    running as it would on a quad; bevelling the border around a
    corner together caps the corner cleanly.

    Trimmed faces keep their own UVs, read at the trimmed corners,
    so a texture does not slide. Strips and caps get their own
    0..1 UVs and crisp normals. Bevel needs a closed, consistently
    faced corner to work on: an edge on an opening, an edge more
    than two faces share, faces facing opposite ways, and a width
    the faces cannot take are each refused in plain words.
    Returns ``(new mesh, "face", the strip and cap faces)``.
    """
    _check_mode(mode)
    width = _finite(width, "Enter a bevel width in cm, such as 5.")
    if width <= 0.0:
        raise MeshEditError(
            "Enter a bevel width above zero, in cm, such as 5.")
    if mode != "edge":
        raise MeshEditError(
            "A bevel runs along edges. Switch to edge select and "
            "pick the edges to chamfer.")
    topology = MeshTopology(mesh)
    chosen = _valid_selection(topology, mode, selection)
    if not chosen:
        raise MeshEditError("Select at least one edge to bevel.")
    selected = {topology.edges[i] for i in chosen}
    around = _edge_faces(topology)
    too_large = MeshEditError(
        "That bevel is too wide for these faces. The trimmed "
        "faces would fold or vanish. Try a smaller Amount.")

    # A closed, consistently faced corner, or a plain refusal.
    for edge in sorted(selected):
        faces = around.get(edge, [])
        if len(faces) != 2 or not all(
                _has_area(topology, index) for index, _a, _b in faces):
            raise MeshEditError(
                "Bevel needs edges shared by exactly two faces "
                "with a surface to them. An edge on an opening, "
                "or one extra faces share, has no corner to "
                "chamfer. Close the shape there first.")
        if faces[0][1:] == faces[1][1:]:
            raise MeshEditError(
                "The faces beside a selected edge face opposite "
                "ways, so there is no one corner to bevel. "
                "Recalculate the normals first.")
    for vertex in sorted({v for edge in selected for v in edge}):
        incident = [i for i, face in enumerate(topology.faces)
                     if vertex in face]
        if not all(len(set(topology.faces[i])) == 3
                   and _has_area(topology, i) for i in incident) \
                or any(len(around[_undirected(a, b)]) != 2
                       for i in incident
                       for a, b in _directed_edges(topology.faces[i])
                       if vertex in (a, b)):
            raise MeshEditError(
                "A selected edge ends at an opening or a crowded "
                "corner, so its bevel would have nowhere clean to "
                "end. Close the shape there first.")
        order = [min(incident)]
        while True:
            face = topology.faces[order[-1]]
            at = face.index(vertex)
            edge = _undirected(vertex, face[(at + 1) % 3])
            other = next(i for i, _a, _b in around[edge]
                         if i != order[-1])
            if other == order[0]:
                break
            order.append(other)
            if len(order) > len(incident):
                break
        if sorted(order) != sorted(incident):
            raise MeshEditError(
                "A selected edge ends where separate surfaces "
                "meet at one vertex, so its bevel would have "
                "nowhere clean to end.")

    # Trim every face beside a selected edge. A corner is where
    # the two lines meeting there cross: an edge's own line, or
    # that line moved into the face by the width.
    corners = {}
    for index, face in enumerate(topology.faces):
        points = [topology.vertex_positions[v] for v in face]
        flags = [_undirected(face[i], face[(i + 1) % 3]) in selected
                 for i in range(3)]
        if not any(flags):
            for i in range(3):
                corners[(index, i)] = points[i]
            continue
        normal = _cross(*points)
        normal = _scale(normal, 1.0 / _length(normal))
        first = _sub(points[1], points[0])
        first = _scale(first, 1.0 / _length(first))
        second = _cross_vectors(normal, first)

        def flat(point, origin=points[0]):
            delta = _sub(point, origin)
            return (_dot(delta, first), _dot(delta, second))

        lines = []
        for i in range(3):
            a, b = points[i], points[(i + 1) % 3]
            along = _sub(b, a)
            along = _scale(along, 1.0 / _length(along))
            inward = _cross_vectors(normal, along)
            start = _add(a, _scale(inward, width if flags[i] else 0.0))
            lines.append((flat(start),
                          (_dot(along, first), _dot(along, second))))
        trimmed = []
        for i in range(3):
            if not flags[i] and not flags[(i + 2) % 3]:
                trimmed.append(points[i])
                continue
            (px, py), (ux, uy) = lines[(i + 2) % 3]
            (qx, qy), (vx, vy) = lines[i]
            bottom = ux * vy - uy * vx
            if abs(bottom) <= 1e-12:
                raise too_large
            t = ((qx - px) * vy - (qy - py) * vx) / bottom
            x, y = px + ux * t, py + uy * t
            trimmed.append(_add(points[0], _add(_scale(first, x),
                                                 _scale(second, y))))
        if _length(_cross(*trimmed)) <= _AREA_EPSILON \
                or _dot(_cross(*points), _cross(*trimmed)) <= 0.0:
            raise too_large
        for i in range(3):
            corners[(index, i)] = trimmed[i]

    # Points trimmed faces put on plain shared edges, one exact
    # position per point however many faces meet it.
    edge_points = {}
    for edge, faces in around.items():
        if edge in selected:
            continue
        a, b = (topology.vertex_positions[v] for v in edge)
        along = _sub(b, a)
        if _dot(along, along) <= _AREA_EPSILON:
            continue
        refs = []
        for index, _from, _to in faces:
            for i, vertex in enumerate(topology.faces[index]):
                if vertex in edge:
                    t = _dot(_sub(corners[(index, i)], a), along) \
                        / _dot(along, along)
                    refs.append((t, index, i, vertex))
        if any(t < -1e-9 or t > 1.0 + 1e-9 for t, _i, _j, _v in refs) \
                and any(_undirected(*e) in selected
                        for index, _f, _t in faces
                        for e in _directed_edges(topology.faces[index])):
            raise too_large
        found = []
        for t, index, i, vertex in sorted(refs):
            if t <= 1e-9:
                corners[(index, i)] = a
            elif t >= 1.0 - 1e-9:
                corners[(index, i)] = b
            elif found and abs(found[-1][0] - t) <= 1e-9:
                corners[(index, i)] = found[-1][1]
            else:
                # On the edge itself, exactly, not a hair off it
                # where two lines happened to cross in floats.
                corners[(index, i)] = _lerp(a, b, t)
                found.append((t, corners[(index, i)], vertex))
        if any(t >= other for t, _p, v in found if v == edge[0]
               for other, _q, w in found if w == edge[1]):
            raise too_large
        if found:
            edge_points[edge] = found

    triangles = []
    for index, face in enumerate(topology.faces):
        renders = _face_render_indices(mesh, index)
        own = []
        for i, vertex in enumerate(face):
            point = corners[(index, i)]
            own.append(_original_corner(mesh, renders[i])
                       if point == topology.vertex_positions[vertex]
                       else _corner(("bevel-face", index, i), point,
                                    _face_uv_at(mesh, topology,
                                                index, point)))
        extra = []
        for i in range(3):
            a, b = face[i], face[(i + 1) % 3]
            found = edge_points.get(_undirected(a, b), [])
            if a > b:
                found = [(1.0 - t, p, v) for t, p, v in reversed(found)]
            start = topology.vertex_positions[a]
            along = _sub(topology.vertex_positions[b], start)
            span = _dot(along, along)
            ends = [_dot(_sub(corners[(index, j)], start), along)
                    / span if span else 0.0
                    for j in (i, (i + 1) % 3)]
            extra.append([
                (_corner(("bevel-point", index, i, point), point,
                         _face_uv_at(mesh, topology, index, point)),
                 vertex)
                for t, point, vertex in found
                if ends[0] + 1e-9 < t < ends[1] - 1e-9])
        # A plain face at a bevelled corner is clipped there too.
        # Its triangle may hold no selected edge at all — the side
        # triangle across a diagonal from a bevelled rim is the
        # everyday case — and left alone it would keep the old
        # sharp vertex standing through the chamfer. When the
        # bevel put a point on both of its edges at that corner,
        # the corner goes and the points join.
        polygon = []
        for i, vertex in enumerate(face):
            clipped = (
                corners[(index, i)]
                == topology.vertex_positions[vertex]
                and any(v == vertex for _c, v in extra[i])
                and any(v == vertex for _c, v in extra[(i + 2) % 3]))
            if not clipped:
                polygon.append(own[i])
            polygon.extend(corner for corner, _v in extra[i])
        facing = _cross(*[topology.vertex_positions[v] for v in face])
        if _length(facing) <= _AREA_EPSILON:
            triangles.append(tuple(own))
            continue
        pieces = _triangulate_polygon(polygon, facing)
        if pieces is None:
            raise too_large
        triangles.extend(pieces)

    made = set()

    def corner_at(index, vertex):
        return corners[(index, topology.faces[index].index(vertex))]

    for edge in sorted(selected):
        (one, a, b), (two, _c, _d) = around[edge]
        strip = _border_quad(
            ("bevel-strip", edge), corner_at(one, b), corner_at(one, a),
            corner_at(two, a), corner_at(two, b))
        if any(_length(_cross(*[c[1] for c in triangle]))
               <= _AREA_EPSILON for triangle in strip):
            raise too_large
        made.update(range(len(triangles), len(triangles) + len(strip)))
        triangles.extend(strip)

    # The corner gaps are read off the geometry just built, not
    # guessed from the old corners: a plain face that still
    # reaches a vertex has already filled its share of the corner,
    # and what is left is exactly the boundary loops the strip
    # ends belong to. An opening elsewhere in the shape belongs
    # to no strip and is left alone. Each loop is walked half-edge
    # by half-edge around its vertices, so two gaps at one vertex
    # stay two caps, and the cap is wound against the loop, which
    # is the way the faces around it need.
    directed = {}
    for index, triangle in enumerate(triangles):
        points = [corner[1] for corner in triangle]
        for i in range(3):
            directed[(points[i], points[(i + 1) % 3])] = index
    strip_faces = set(made)
    boundary = [edge for edge in directed
                if (edge[1], edge[0]) not in directed]
    visited = set()
    caps = []
    for seed in boundary:
        if seed in visited or directed[seed] not in strip_faces:
            continue
        loop, edge = [], seed
        while edge not in visited:
            visited.add(edge)
            loop.append(edge)
            current = edge
            while True:
                points = [c[1] for c in triangles[directed[current]]]
                at = points.index(current[1])
                following = (current[1], points[(at + 1) % 3])
                if (following[1], following[0]) not in directed:
                    edge = following
                    break
                current = (following[1], following[0])
        if len(loop) >= 3:
            caps.append([edge[0] for edge in reversed(loop)])
    for number, polygon in enumerate(caps):
        facing = (0.0, 0.0, 0.0)
        for i in range(len(polygon)):
            facing = _add(facing, _cross_vectors(
                polygon[i], polygon[(i + 1) % len(polygon)]))
        up = _scale(facing, 1.0 / _length(facing)) \
            if _length(facing) > _AREA_EPSILON else (0.0, 0.0, 1.0)
        seed = min(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                    (0.0, 0.0, 1.0)),
                   key=lambda axis: abs(_dot(up, axis)))
        first = _sub(seed, _scale(up, _dot(seed, up)))
        first = _scale(first, 1.0 / _length(first))
        second = _cross_vectors(up, first)
        flat = [(_dot(p, first), _dot(p, second)) for p in polygon]
        lows = [min(p[i] for p in flat) for i in range(2)]
        spans = [max(p[i] for p in flat) - lows[i] for i in range(2)]
        own = [_corner(
            ("bevel-cap", number, point), point,
            tuple((flat[j][i] - lows[i]) / spans[i]
                  if spans[i] > 0.0 else 0.5 for i in range(2)))
            for j, point in enumerate(polygon)]
        fan = _triangulate_polygon(own)
        if fan is None:
            raise MeshEditError(
                "One corner of that bevel folds flat, so it "
                "cannot be capped cleanly. Bevel fewer edges "
                "at that corner, or try a smaller Amount.")
        made.update(range(len(triangles), len(triangles) + len(fan)))
        triangles.extend(fan)
    return _build(triangles), "face", made


def _closest_on_segment(point, a, b):
    along = _sub(b, a)
    if _dot(along, along) <= _AREA_EPSILON:
        return a
    t = max(0.0, min(1.0, _dot(_sub(point, a), along)
                     / _dot(along, along)))
    return _lerp(a, b, t)


def _closest_on_triangle(point, a, b, c):
    normal = _cross(a, b, c)
    if _length(normal) <= _AREA_EPSILON:
        candidates = [_closest_on_segment(point, x, y)
                      for x, y in ((a, b), (b, c), (c, a))]
        return min(candidates,
                   key=lambda p: _dot(_sub(p, point), _sub(p, point)))
    normal = _scale(normal, 1.0 / _length(normal))
    flat = _sub(point, _scale(normal, _dot(_sub(point, a), normal)))
    if all(w >= -1e-12 for w in _barycentric(flat, a, b, c)):
        return flat
    candidates = [_closest_on_segment(point, x, y)
                  for x, y in ((a, b), (b, c), (c, a))]
    return min(candidates,
               key=lambda p: _dot(_sub(p, point), _sub(p, point)))


def snap_selection(mesh, mode, selection, target):
    """Move the selection so its centre lands on the nearest target.

    ``target`` is ``vertex``, ``edge``, or ``face``: the nearest
    vertex, the nearest point on an edge, or the nearest point on
    a face, counting only geometry the selection does not touch,
    so a selection never snaps onto itself. The whole selection
    moves by the one distance, keeping its shape — vertices are
    never collapsed onto the target one by one. A vertex that
    lands exactly on another becomes one editable vertex with it,
    which is the M1 exact-position rule doing what it says. UVs
    stay; normals are rebuilt. Returns
    ``(new mesh, "vertex", the moved vertices)``.
    """
    _check_mode(mode)
    if target not in ELEMENT_MODES:
        raise MeshEditError(
            "Snap to a vertex, an edge, or a face.")
    topology = MeshTopology(mesh)
    vertices = topology.selected_vertices(
        mode, _valid_selection(topology, mode, selection))
    if not vertices:
        raise MeshEditError("Select the geometry to snap first.")
    centre = pivot_point(topology, "vertex", vertices, "selection")
    candidates = []
    if target == "vertex":
        candidates = [(i, point) for i, point
                      in enumerate(topology.vertex_positions)
                      if i not in vertices]
    elif target == "edge":
        candidates = [
            (i, _closest_on_segment(
                centre, topology.vertex_positions[a],
                topology.vertex_positions[b]))
            for i, (a, b) in enumerate(topology.edges)
            if a not in vertices and b not in vertices]
    else:
        candidates = [
            (i, _closest_on_triangle(
                centre, *[topology.vertex_positions[v] for v in face]))
            for i, face in enumerate(topology.faces)
            if len(set(face)) == 3 and not vertices.intersection(face)]
    if not candidates:
        noun = "vertices" if target == "vertex" else target + "s"
        raise MeshEditError(
            f"There are no {noun} clear of the selection to snap "
            f"to. Select less of the shape.")
    _index, point = min(
        candidates,
        key=lambda item: (_dot(_sub(item[1], centre),
                               _sub(item[1], centre)), item[0]))
    delta = _sub(point, centre)
    if _length(delta) <= 1e-12:
        raise MeshEditError(
            "The selection is already there, so nothing moved.")
    result = {key: list(mesh[key]) for key in
              ("positions", "normals", "uvs", "indices")}
    moved = {v: _add(topology.vertex_positions[v], delta)
             for v in vertices}
    topology.set_vertex_positions(result, moved)
    fresh = MeshTopology(result)
    at = {p: i for i, p in enumerate(fresh.vertex_positions)}
    return result, "vertex", {at[p] for p in moved.values() if p in at}


def _reversed(triangle):
    return (triangle[0], triangle[2], triangle[1])


def flip_faces(mesh, mode, selection):
    """Turn the selected faces the other way round.

    Winding only: the same corners and UVs in the opposite order,
    with normals rebuilt so the light agrees with the new facing.
    Returns ``(new mesh, "face", the flipped faces)``.
    """
    topology, selected = _faces_to_change(mesh, mode, selection)
    triangles = [
        _reversed(_original_triangle(mesh, index))
        if index in selected else _original_triangle(mesh, index)
        for index in range(topology.face_count)]
    return _build(triangles), "face", set(selected)


def recalculate_normals(mesh):
    """Make every connected surface face one way, outward if closed.

    Faces are walked edge to edge: two faces sharing an edge must
    run along it in opposite directions, and one that does not is
    turned round. A closed shape is then pointed outward by its
    signed volume, so an inside-out box comes back a box. An open
    surface has no outside to find, so it keeps the facing of its
    first face and the rest are made to agree with it. An edge
    more than two faces share steers nothing — there is no one
    agreement to reach there — and zero-area pole triangles ride
    along with their surface. UVs and seams stay; normals are
    rebuilt from the faces, which also repairs stored normals
    that no longer match the geometry. Returns
    ``(new mesh, "face", the faces turned round)``.
    """
    topology = MeshTopology(mesh)
    if not topology.face_count:
        raise MeshEditError("This shape has no faces to recalculate.")
    around = _edge_faces(topology)
    flips = {}
    for seed in range(topology.face_count):
        if seed in flips:
            continue
        region, stack = [], [seed]
        flips[seed] = False
        while stack:
            index = stack.pop()
            region.append(index)
            for a, b in _directed_edges(topology.faces[index]):
                faces = around.get(_undirected(a, b), []) \
                    if a != b else []
                if len(faces) != 2:
                    continue
                other = next(item for item in faces
                             if item[0] != index)
                if other[0] in flips:
                    continue
                # Same direction along the shared edge means one
                # of the two is facing the other way.
                flips[other[0]] = flips[index] \
                    != (other[1:] == (a, b))
                stack.append(other[0])
        closed = all(
            len(around[_undirected(a, b)]) == 2
            for index in region
            for a, b in _directed_edges(topology.faces[index])
            if a != b)
        if closed:
            volume = 0.0
            for index in region:
                points = [topology.vertex_positions[v]
                          for v in topology.faces[index]]
                if flips[index]:
                    points = [points[0], points[2], points[1]]
                volume += _dot(points[0],
                               _cross_vectors(points[1], points[2]))
            if volume < 0.0:
                for index in region:
                    flips[index] = not flips[index]
    triangles = [
        _reversed(_original_triangle(mesh, index)) if flips[index]
        else _original_triangle(mesh, index)
        for index in range(topology.face_count)]
    return _build(triangles), "face", {i for i, f in flips.items() if f}


def shade_faces(mesh, mode, selection, smooth=True):
    """Shade the selected faces smooth or flat.

    Flat splits the selected faces' render vertices away from
    everything, so each face carries its own normal — and stays
    flat, because the split is in the stored mesh. Smooth gives
    every copy of a vertex used by the selected faces one shared
    normal, the average of those faces, while keeping the copies
    themselves: a UV seam is two render vertices because the
    texture needs two UVs, and smoothing must not throw one away.
    Faces outside the selection keep their corners and their
    shading.

    The honest edge of that: a smooth normal across a seam is a
    stored value, and a later geometry tool rebuilds normals from
    the render vertices, as every M3 and M4 tool says it does, so
    the seam goes crisp again and Shade smooth is worth pressing
    again at the end. Saving, reloading, and exporting keep the
    normals exactly as stored. Returns
    ``(new mesh, "face", the selected faces)``.
    """
    topology, selected = _faces_to_change(mesh, mode, selection)
    _faces_with_area(topology, selected, "shaded")
    triangles = []
    for index in range(topology.face_count):
        if index not in selected:
            triangles.append(_original_triangle(mesh, index))
            continue
        triangles.append(tuple(
            _original_corner(
                mesh, render,
                key=("shade-flat", index, i) if not smooth
                else ("shade-smooth", render))
            for i, render in enumerate(
                _face_render_indices(mesh, index))))
    result = _build(triangles)
    if smooth:
        sums = {}
        for index in selected:
            if not _has_area(topology, index):
                continue
            normal = _cross(*[topology.vertex_positions[v]
                              for v in topology.faces[index]])
            normal = _scale(normal, 1.0 / _length(normal))
            for vertex in set(topology.faces[index]):
                sums[vertex] = _add(sums.get(vertex, (0.0, 0.0, 0.0)),
                                    normal)
        # Faces keep their order through the builder, so a selected
        # face's stored corners are its corners still.
        for index in selected:
            for i, vertex in enumerate(topology.faces[index]):
                total = sums.get(vertex, (0.0, 0.0, 0.0))
                if _length(total) <= _AREA_EPSILON:
                    continue
                render = int(result["indices"][index * 3 + i])
                result["normals"][render * 3:render * 3 + 3] = \
                    _scale(total, 1.0 / _length(total))
    return result, "face", set(selected)
