import numpy as np
import pytest
from matplotlib.figure import Figure

from orbitaldash.export import View, auto_view, draw_scene, export_image, export_orbitals
from orbitaldash.geometry import Molecule
from orbitaldash.orbitals import OrbitalData, make_grid

H2 = Molecule(symbols=["H", "H"], coords=np.array([[0.0, 0.0, -0.37], [0.0, 0.0, 0.37]]))
WATER = Molecule(symbols=["O", "H", "H"],
                 coords=np.array([[0.0, 0.0, 0.12], [0.0, 0.76, -0.47], [0.0, -0.76, -0.47]]))


def _two_lobes(mol: Molecule, spacing: float = 0.2) -> OrbitalData:
    """A positive Gaussian on the first atom and a negative one on the second."""
    grid, origin, steps, spacing = make_grid(mol, padding=2.0, spacing=spacing)
    r0 = np.linalg.norm(grid - mol.coords[0], axis=1)
    r1 = np.linalg.norm(grid - mol.coords[1], axis=1)
    values = np.exp(-2.0 * r0**2) - np.exp(-2.0 * r1**2)
    return OrbitalData(grid=grid, values=values, origin=origin, steps=steps, spacing=spacing)


def test_auto_view_is_orthonormal_right_handed_and_frames_all_frames():
    """The automatic camera has orthonormal, right-handed axes and frames every given frame."""
    moved = Molecule(symbols=WATER.symbols, coords=WATER.coords + np.array([0.0, 3.0, 0.0]))
    view = auto_view([WATER, moved], padding=0.5)
    axes = np.stack([view.right, view.up, view.toward])
    assert np.allclose(axes @ axes.T, np.eye(3), atol=1e-12)
    assert np.allclose(np.cross(view.right, view.up), view.toward, atol=1e-12)
    for mol in (WATER, moved):
        cam = view.to_camera(mol.coords)
        assert np.all(np.abs(cam[:, 0]) <= view.half_width - 0.5 + 1e-9)
        assert np.all(np.abs(cam[:, 1]) <= view.half_height - 0.5 + 1e-9)


def test_auto_view_with_eye_looks_from_eye_and_keeps_up_vertical():
    """An explicit eye direction points at the viewer, and the up vector stays up on the page."""
    view = auto_view(WATER, eye=[1.0, 0.0, 0.0], up=[0.0, 0.0, 1.0])
    assert np.allclose(view.toward, [1.0, 0.0, 0.0])
    assert np.allclose(view.up, [0.0, 0.0, 1.0])
    assert np.allclose(view.right, [0.0, 1.0, 0.0])


def test_draw_scene_drops_back_faces_and_shades_opaque_scenes_smoothly():
    """Opaque scenes lose their back faces and get a smooth layer; transparent ones keep both sides."""
    data = _two_lobes(H2)
    view = auto_view(H2)
    counts = {}
    for opacity in (1.0, 0.5):
        ax = Figure().add_subplot()
        draw_scene(ax, H2, data, 0.2, view=view, opacity=opacity)
        counts[opacity] = [len(c.get_paths() or []) for c in ax.collections]
    assert len(counts[1.0]) == 2  # flat underlay + smooth layer
    assert len(counts[0.5]) == 1
    # Transparent lobes keep their back faces, so more triangles are drawn.
    assert counts[0.5][0] > counts[1.0][0]


@pytest.mark.parametrize("suffix", [".pdf", ".png", ".svg"])
def test_export_image_writes_each_format(tmp_path, suffix):
    """export_image writes PDF, PNG and SVG files and returns the view it used."""
    path = tmp_path / f"orbital{suffix}"
    view = export_image(path, H2, _two_lobes(H2), 0.2, width=2.0, dpi=100)
    assert isinstance(view, View)
    head = path.read_bytes()[:8]
    expected = {".pdf": b"%PDF", ".png": b"\x89PNG", ".svg": b"<?xml"}[suffix]
    assert head.startswith(expected)


def test_export_image_rasterized_pdf_is_smaller(tmp_path):
    """Rasterizing the meshes gives a smaller PDF than the vector version."""
    data = _two_lobes(H2, spacing=0.1)
    export_image(tmp_path / "vector.pdf", H2, data, 0.2)
    export_image(tmp_path / "raster.pdf", H2, data, 0.2, rasterize=True, dpi=150)
    assert (tmp_path / "raster.pdf").stat().st_size < (tmp_path / "vector.pdf").stat().st_size


def test_export_orbitals_from_pyscf_mole(tmp_path):
    """export_orbitals takes a PySCF Mole as geometry and basis and writes one file per index."""
    gto = pytest.importorskip("pyscf.gto")
    scf = pytest.importorskip("pyscf.scf")
    mol = gto.M(atom="H 0 0 -0.37; H 0 0 0.37", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    export_orbitals(str(tmp_path / "mo_{index}.png"), mol, mf.mo_coeff, [0, 1], spacing=0.2, dpi=80)
    assert (tmp_path / "mo_0.png").exists() and (tmp_path / "mo_1.png").exists()
    with pytest.raises(ValueError):
        export_orbitals(str(tmp_path / "x_{index}.png"), H2, mf.mo_coeff, [0])
