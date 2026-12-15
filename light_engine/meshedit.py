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
