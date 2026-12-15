"""Editable mesh topology (M1). No Qt here.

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
