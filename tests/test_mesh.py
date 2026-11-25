import numpy as np
import pytest

from orbitaldash.mesh import isosurface_mesh


def _sphere_field(radius=2.03, n=50, spacing=0.1):
    origin = np.array([-2.5, -2.5, -2.5])
    idx = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), axis=-1)
    points = origin + spacing * idx
    return radius - np.linalg.norm(points, axis=-1), origin, spacing


def _face_normals(verts, faces):
    return np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])


def test_sphere_mesh_is_closed_oriented_and_accurate():
    radius = 2.03
    values, origin, spacing = _sphere_field(radius)
    verts, faces = isosurface_mesh(values, 0.0, origin, spacing)

    assert verts.dtype == np.float32 and faces.dtype == np.int32
    assert verts.shape[1] == 3 and faces.shape[1] == 3
    assert faces.min() >= 0 and faces.max() < len(verts)
    # On the surface, within interpolation error.
    assert np.abs(np.linalg.norm(verts, axis=1) - radius).max() < 0.1 * spacing

    # Closed: every edge is shared by exactly two faces.
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert np.all(counts == 2)
    # Consistent winding: each directed edge appears once.
    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    assert len(np.unique(directed, axis=0)) == len(directed)

    # Normals point out of the region values > level (here: away from the centre).
    normals = _face_normals(verts, faces)
    centroids = verts[faces].mean(axis=1)
    assert np.all(np.einsum("ij,ij->i", normals, centroids) > 0)

    area = 0.5 * np.linalg.norm(normals, axis=1).sum()
    assert area == pytest.approx(4 * np.pi * radius**2, rel=0.01)


def test_level_exactly_on_grid_points_gives_no_degenerate_faces():
    values, origin, spacing = _sphere_field(radius=2.0)  # many grid points lie on the sphere
    verts, faces = isosurface_mesh(values, 0.0, origin, spacing)
    assert len(faces) > 0
    assert np.all(np.linalg.norm(_face_normals(verts, faces), axis=1) > 0)


def test_level_not_crossed_returns_empty_mesh():
    values = np.ones((4, 5, 6))
    verts, faces = isosurface_mesh(values, 2.0)
    assert verts.shape == (0, 3) and faces.shape == (0, 3)
    assert verts.dtype == np.float32 and faces.dtype == np.int32


def test_origin_and_spacing_place_the_surface():
    # Plane x = 1.25 (in grid units) inside a 4x3x3 grid, shifted and scaled.
    values = np.broadcast_to(np.arange(4.0)[:, None, None], (4, 3, 3)) - 1.25
    verts, faces = isosurface_mesh(values, 0.0, origin=(10.0, 0.0, -5.0), spacing=0.5)
    assert len(faces) > 0
    np.testing.assert_allclose(verts[:, 0], 10.0 + 0.5 * 1.25, atol=1e-5)
    assert verts[:, 1].min() >= 0.0 and verts[:, 1].max() <= 1.0
    assert verts[:, 2].min() >= -5.0 and verts[:, 2].max() <= -4.0


@pytest.mark.parametrize("bad", [np.zeros((3, 3)), np.zeros((1, 4, 4))])
def test_invalid_volume_raises(bad):
    with pytest.raises(ValueError):
        isosurface_mesh(bad, 0.0)


def test_taubin_smooth_regularizes_triangles_without_shrinking():
    from orbitaldash.mesh import taubin_smooth

    radius = 2.03
    values, origin, spacing = _sphere_field(radius)
    verts, faces = isosurface_mesh(values, 0.0, origin, spacing)
    smoothed = taubin_smooth(verts, faces)
    assert smoothed.shape == verts.shape and smoothed.dtype == np.float32

    def sliver_fraction(v):
        normals = _face_normals(v, faces)
        longest = np.max([np.linalg.norm(v[faces[:, k]] - v[faces[:, (k + 1) % 3]], axis=1) for k in range(3)], axis=0)
        return np.mean(longest**2 / np.linalg.norm(normals, axis=1) > 5)

    assert sliver_fraction(smoothed) < 0.2 * sliver_fraction(verts)
    assert np.abs(np.linalg.norm(smoothed, axis=1) - radius).max() < 0.1 * spacing  # no shrinking
    assert taubin_smooth(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32)).shape == (0, 3)
