"""Isosurface triangulation on a regular grid (vectorized marching tetrahedra).

Orbitals are drawn as triangle meshes computed here, on the server, so the browser
only receives a few thousand vertices instead of the full volume.

Each grid cube is split into six tetrahedra around its main diagonal. The split is the
same in every cube, so neighbouring cubes share face diagonals and the surface is closed.
Vertices on shared edges are merged, which gives smooth shading in Plotly ``Mesh3d``.
Triangles are oriented so their normals point away from the region above the level.
"""

from __future__ import annotations

import numpy as np

# Cube corners as (di, dj, dk) offsets.
_CORNERS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
)
# Six tetrahedra sharing the 0-6 diagonal (corner indices into _CORNERS).
_TETS = np.array([[0, 5, 1, 6], [0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6]])
# The six edges of a tetrahedron (vertex pairs).
_TET_EDGES = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])


def _build_case_table() -> tuple[np.ndarray, np.ndarray]:
    """Triangles (as tetrahedron edge ids) for each of the 16 inside/outside cases."""
    edge_id = {tuple(e): n for n, e in enumerate(_TET_EDGES.tolist())}
    eid = lambda a, b: edge_id[(min(a, b), max(a, b))]
    table = -np.ones((16, 2, 3), dtype=np.int64)
    ntri = np.zeros(16, dtype=np.int64)
    for code in range(1, 15):
        inside = [v for v in range(4) if code >> v & 1]
        outside = [v for v in range(4) if not code >> v & 1]
        if len(inside) in (1, 3):
            lone = inside[0] if len(inside) == 1 else outside[0]
            others = [v for v in range(4) if v != lone]
            table[code, 0] = [eid(lone, o) for o in others]
            ntri[code] = 1
        else:
            (p, q), (r, s) = inside, outside
            # Quad pr-ps-qs-qr, split into two triangles.
            table[code, 0] = [eid(p, r), eid(p, s), eid(q, s)]
            table[code, 1] = [eid(p, r), eid(q, s), eid(q, r)]
            ntri[code] = 2
    return table, ntri


_CASE_TRIS, _CASE_NTRI = _build_case_table()


def isosurface_mesh(
    values: np.ndarray,
    level: float,
    origin=(0.0, 0.0, 0.0),
    spacing: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate the surface ``values == level`` on a regular grid.

    Args:
        values: 3D array (nx, ny, nz) sampled at ``origin + spacing * (i, j, k)``.
        level: Isovalue. The region ``values > level`` counts as inside.
        origin: Coordinates of grid point (0, 0, 0).
        spacing: Grid spacing (same along all axes).

    Returns:
        (vertices, faces): float32 array (n, 3) in the units of ``origin``/``spacing``, and
        int32 array (m, 3) of vertex indices. Both are empty if the level is not crossed.
    """
    V = np.asarray(values, dtype=np.float32)
    if V.ndim != 3 or min(V.shape) < 2:
        raise ValueError("values must be a 3D array with at least 2 points along each axis")
    nx, ny, nz = V.shape
    empty = (np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32))

    inside = V > level
    # Cubes with mixed corners are the only ones the surface passes through.
    count = np.zeros((nx - 1, ny - 1, nz - 1), dtype=np.uint8)
    for di, dj, dk in _CORNERS:
        count += inside[di : nx - 1 + di, dj : ny - 1 + dj, dk : nz - 1 + dk]
    ci, cj, ck = np.nonzero((count > 0) & (count < 8))
    if ci.size == 0:
        return empty

    strides = np.array([ny * nz, nz, 1], dtype=np.int64)
    base = ci.astype(np.int64) * strides[0] + cj * strides[1] + ck
    corner_offset = _CORNERS @ strides  # (8,)
    tet_pts = (base[:, None, None] + corner_offset[_TETS][None, :, :]).reshape(-1, 4)

    flat_v = V.reshape(-1)
    flat_in = inside.reshape(-1)
    code = (flat_in[tet_pts] * np.array([1, 2, 4, 8], dtype=np.uint8)).sum(axis=1)
    keep = (code > 0) & (code < 15)
    tet_pts, code = tet_pts[keep], code[keep]

    # First triangle of every cut tetrahedron, plus the second one for the quad cases.
    second = _CASE_NTRI[code] == 2
    tri_rows = np.concatenate([np.arange(code.size), np.nonzero(second)[0]])
    tri_edges = np.concatenate([_CASE_TRIS[code, 0], _CASE_TRIS[code[second], 1]])
    tri_pts = tet_pts[tri_rows]  # (m, 4)

    ea = np.take_along_axis(tri_pts, _TET_EDGES[tri_edges, 0], axis=1)  # (m, 3)
    eb = np.take_along_axis(tri_pts, _TET_EDGES[tri_edges, 1], axis=1)
    lo, hi = np.minimum(ea, eb), np.maximum(ea, eb)
    keys, faces = np.unique((lo * flat_v.size + hi).reshape(-1), return_inverse=True)
    faces = faces.reshape(-1, 3)

    # One vertex per unique cut edge, linearly interpolated.
    p0, p1 = keys // flat_v.size, keys % flat_v.size
    v0, v1 = flat_v[p0], flat_v[p1]
    t = np.clip((level - v0) / np.where(v1 != v0, v1 - v0, 1.0), 0.0, 1.0)
    ijk0 = np.stack(np.unravel_index(p0, V.shape), axis=1).astype(np.float32)
    ijk1 = np.stack(np.unravel_index(p1, V.shape), axis=1).astype(np.float32)
    verts_ijk = ijk0 + t[:, None] * (ijk1 - ijk0)

    # Orient each triangle so its normal points from inside to outside along its first edge.
    a, b, c = verts_ijk[faces[:, 0]], verts_ijk[faces[:, 1]], verts_ijk[faces[:, 2]]
    normal = np.cross(b - a, c - a)
    first_in, first_out = np.where(flat_in[ea[:, 0]], ea[:, 0], eb[:, 0]), np.where(flat_in[ea[:, 0]], eb[:, 0], ea[:, 0])
    out_dir = (np.stack(np.unravel_index(first_out, V.shape), axis=1)
               - np.stack(np.unravel_index(first_in, V.shape), axis=1)).astype(np.float32)
    flip = np.einsum("ij,ij->i", normal, out_dir) < 0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    # Zero-area slivers appear where grid values equal the level exactly; they carry no surface.
    faces = faces[np.einsum("ij,ij->i", normal, normal) > 0]

    verts = np.asarray(origin, dtype=np.float32) + np.float32(spacing) * verts_ijk
    return verts.astype(np.float32), faces.astype(np.int32)


def taubin_smooth(verts: np.ndarray, faces: np.ndarray, iterations: int = 3,
                  lam: float = 0.5, mu: float = -0.53) -> np.ndarray:
    """Smooth mesh vertices without shrinking the surface (Taubin's lambda/mu filter).

    Marching tetrahedra produces irregular, sometimes thin triangles. Plotly derives vertex
    normals from the faces, so those show up as dark facets; a few smoothing passes make the
    triangles regular and the shading smooth. Vertices move by a small fraction of the grid
    spacing.

    Returns:
        float32 array of smoothed vertices (same shape as ``verts``).
    """
    n = len(verts)
    if n == 0 or iterations <= 0:
        return np.asarray(verts, dtype=np.float32)
    from scipy.sparse import coo_matrix, diags

    rows = faces[:, [0, 1, 2, 1, 2, 0]].ravel()
    cols = faces[:, [1, 2, 0, 0, 1, 2]].ravel()
    adj = coo_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n)).tocsr()
    adj.data[:] = 1.0  # an edge shared by two faces counts once
    degree = np.asarray(adj.sum(axis=1)).ravel()
    mean_of_neighbours = diags(1.0 / np.maximum(degree, 1.0)) @ adj
    v = np.asarray(verts, dtype=np.float64)
    for _ in range(int(iterations)):
        v = v + lam * (mean_of_neighbours @ v - v)
        v = v + mu * (mean_of_neighbours @ v - v)
    return v.astype(np.float32)


def unit_sphere(subdivisions: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Icosphere of radius 1 centred at the origin, faces wound outward.

    Returns:
        (vertices (n, 3), faces (m, 3) int32); subdivision 2 gives 162 vertices.
    """
    t = (1.0 + 5.0 ** 0.5) / 2.0
    verts = [np.array(v, dtype=float) for v in (
        [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
        [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1])]
    verts = [v / np.linalg.norm(v) for v in verts]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
             (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
             (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(int(subdivisions)):
        midpoint: dict[tuple[int, int], int] = {}

        def mid(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in midpoint:
                v = verts[a] + verts[b]
                verts.append(v / np.linalg.norm(v))
                midpoint[key] = len(verts) - 1
            return midpoint[key]

        new_faces = []
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new_faces
    return np.array(verts), np.array(faces, dtype=np.int32)


def unit_cylinder(segments: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Open tube of radius 1 from z = 0 to z = 1, faces wound outward (ends sit inside atoms)."""
    ang = 2 * np.pi * np.arange(int(segments)) / int(segments)
    ring = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    verts = np.concatenate([np.column_stack([ring, np.zeros(len(ang))]),
                            np.column_stack([ring, np.ones(len(ang))])])
    a = np.arange(len(ang))
    b = (a + 1) % len(ang)
    faces = np.concatenate([np.stack([a, b, b + len(ang)], 1), np.stack([a, b + len(ang), a + len(ang)], 1)])
    return verts, faces.astype(np.int32)


# Sticks per bond order: (offset, radius) in units of the single-bond radius.
STICKS = {1: ((0.0, 1.0),), 2: ((-0.95, 0.6), (0.95, 0.6)), 3: ((-1.25, 0.5), (0.0, 0.5), (1.25, 0.5))}


def bond_frame(p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors perpendicular to p->q (fixed convention, shared with the browser code)."""
    u = (q - p) / max(float(np.linalg.norm(q - p)), 1e-12)
    axis = np.array([1.0, 0.0, 0.0]) if abs(u[0]) <= 0.9 else np.array([0.0, 1.0, 0.0])
    a = np.cross(u, axis)
    a /= np.linalg.norm(a)
    return a, np.cross(u, a)


def molecule_meshes(coords, radii, colors, bonds, bond_radius: float, bond_colors=None,
                    sphere=None, cylinder=None) -> dict:
    """Ball-and-stick geometry grouped by colour.

    Args:
        coords, radii, colors: per atom (Angstrom, Angstrom, colour string).
        bonds: (i, j, order, weight) tuples; the stick radius is scaled by the weight.
        bond_radius: radius of a full single bond.
        bond_colors: per-atom colours for the stick halves (default: ``colors``).

    Returns:
        ``{color: {"atoms": (verts, faces, atom_of_vertex), "bonds": (verts, faces)}}``; each bond
        is split at its midpoint and coloured by the atom at each end.
    """
    sv, sf = unit_sphere() if sphere is None else sphere
    cv, cf = unit_cylinder() if cylinder is None else cylinder
    coords = np.asarray(coords, dtype=float)
    bond_colors = colors if bond_colors is None else bond_colors
    parts: dict = {}

    def bucket(color: str, kind: str) -> list:
        return parts.setdefault(color, {"atoms": [], "bonds": []})[kind]

    for a, (c, r, col) in enumerate(zip(coords, radii, colors)):
        bucket(col, "atoms").append((c + r * sv, sf, a))
    for i, j, order, weight in bonds:
        p, q = coords[i], coords[j]
        e1, e2 = bond_frame(p, q)
        mid = 0.5 * (p + q)
        for offset, rel in STICKS[int(order)]:
            rho = bond_radius * rel * float(weight)
            shift = offset * bond_radius * e1
            for start, end, col in ((p, mid, bond_colors[i]), (mid, q, bond_colors[j])):
                s0 = start + shift
                verts = s0 + rho * (cv[:, :1] * e1 + cv[:, 1:2] * e2) + cv[:, 2:3] * (end - start)
                bucket(col, "bonds").append((verts, cf, -1))

    out = {}
    for col, kinds in parts.items():
        out[col] = {}
        for kind, pieces in kinds.items():
            if not pieces:
                out[col][kind] = (np.zeros((0, 3)), np.zeros((0, 3), np.int32), np.zeros(0, int))
                continue
            offsets = np.cumsum([0] + [len(v) for v, _, _ in pieces[:-1]])
            out[col][kind] = (np.concatenate([v for v, _, _ in pieces]),
                              np.concatenate([f + o for (_, f, _), o in zip(pieces, offsets)]),
                              np.concatenate([np.full(len(v), a) for v, _, a in pieces]))
    return out
