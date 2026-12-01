"""Static images (PDF, SVG, PNG) of a molecule and its orbitals, without a browser.

Plotly writes images only through Kaleido, which drives a headless Chrome. This module draws the
app's own meshes (the ball-and-stick model and the marching-tetrahedra lobes) with matplotlib
instead: it projects every triangle orthographically, shades it with a Blinn-Phong model and
paints the triangles back to front. Opaque surfaces are closed, so their back faces are dropped.
The result is a vector file (or an embedded bitmap, see ``rasterize``) that goes straight into
LaTeX, and it works headless, e.g. on a cluster.

Typical use::

    from orbitaldash.export import auto_view, export_orbitals
    view = export_orbitals("mo_{index}.pdf", mol, mf.mo_coeff, [6, 7, 8])

``mol`` may be a PySCF ``Mole``; it then also supplies the basis. Pass the returned ``view`` to
later calls (or build one with :func:`auto_view` from all frames of a trajectory) so that several
images share orientation and scale.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Union

import numpy as np
from matplotlib.artist import allow_rasterization
from matplotlib.collections import Collection, PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox

from .geometry import Molecule, standardize_geometry
from .mesh import molecule_meshes, unit_sphere
from .orbitals import OrbitalData, OrbitalEvaluator
from .style import _BOND_RADIUS, _NEG_COLOR, _POS_COLOR, _atom_colors, _atom_radii, _orbital_meshes

# Light from the upper left, in front of the molecule (camera coordinates: right, up, toward).
_LIGHT = np.array([-0.45, 0.55, 0.70]) / np.linalg.norm([-0.45, 0.55, 0.70])
_HALFWAY = (_LIGHT + np.array([0.0, 0.0, 1.0])) / np.linalg.norm(_LIGHT + np.array([0.0, 0.0, 1.0]))
# (ambient, diffuse, specular, shininess)
_MOLECULE_MATERIAL = (0.42, 0.62, 0.28, 30.0)
_ORBITAL_MATERIAL = (0.32, 0.72, 0.30, 40.0)
# Opaque triangles get an outline in their own colour, which hides the hairline seams that
# antialiasing leaves between neighbouring triangles (in points).
_SEAM_WIDTH = 0.25


@dataclass(frozen=True)
class View:
    """An orthographic camera: which part of the scene the image shows, and from where.

    Attributes:
        center: Scene point at the centre of the image (Angstrom).
        right, up: Unit vectors along the image's x and y axes.
        toward: Unit vector from the scene to the viewer (``right x up``).
        half_width, half_height: Half the visible width and height (Angstrom).
    """

    center: np.ndarray
    right: np.ndarray
    up: np.ndarray
    toward: np.ndarray
    half_width: float
    half_height: float

    def to_camera(self, points: np.ndarray) -> np.ndarray:
        """Coordinates (x right, y up, z toward the viewer) of points (..., 3) in Angstrom."""
        axes = np.stack([self.right, self.up, self.toward], axis=1)
        return (np.asarray(points, dtype=float) - self.center) @ axes

    @property
    def aspect(self) -> float:
        """Height over width of the image."""
        return self.half_height / self.half_width


def as_molecule(geometry: Any) -> Molecule:
    """A :class:`Molecule` from any geometry ``standardize_geometry`` accepts, or a PySCF ``Mole``."""
    if hasattr(geometry, "atom_coords") and hasattr(geometry, "atom_pure_symbol"):
        symbols = [geometry.atom_pure_symbol(i) for i in range(geometry.natm)]
        return Molecule(symbols=symbols, coords=np.asarray(geometry.atom_coords(unit="Angstrom")))
    return standardize_geometry(geometry)


def _unit(v: np.ndarray) -> np.ndarray:
    return np.asarray(v, dtype=float) / np.linalg.norm(v)


def _principal_axes(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Longest and second-longest principal axes, each with its largest component positive."""
    centred = coords - coords.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=True)
    axes = []
    for a in vt[:2]:
        axes.append(a if a[np.argmax(np.abs(a))] > 0 else -a)
    return axes[0], axes[1]


def auto_view(
    molecules: Union[Any, Sequence[Any]],
    *,
    eye: Optional[Sequence[float]] = None,
    up: Optional[Sequence[float]] = None,
    elev: float = 20.0,
    azim: float = 30.0,
    padding: float = 1.6,
) -> View:
    """A camera that frames one molecule, or every frame of a trajectory, at one scale.

    Without ``eye``, the principal axes fix the orientation: the longest axis runs left to right
    and the shortest one points at the viewer; then the camera turns by ``azim`` degrees about the
    vertical and rises by ``elev`` degrees, so that the molecule does not look flat. With ``eye``
    (a direction from the molecule to the camera, as in Plotly's ``camera.eye``), ``up`` sets
    which direction is vertical on the page (default: +z, or +y when looking along z).

    Args:
        molecules: A geometry or PySCF ``Mole``, or a list of them (frames of a trajectory).
        eye: Optional viewing direction (from the scene toward the camera).
        up: Optional direction that should point up on the page.
        elev: Camera elevation in degrees (automatic orientation only).
        azim: Camera azimuth in degrees (automatic orientation only).
        padding: Margin around the atoms in Angstrom; lobes beyond it are cut off.

    Returns:
        The :class:`View`.
    """
    frames = molecules if isinstance(molecules, (list, tuple)) else [molecules]
    coords = np.concatenate([as_molecule(m).coords for m in frames])
    if eye is None:
        right, vertical = _principal_axes(coords)
        toward = np.cross(right, vertical)
        a, e = np.radians(azim), np.radians(elev)
        toward, right = np.cos(a) * toward + np.sin(a) * right, np.cos(a) * right - np.sin(a) * toward
        toward, vertical = np.cos(e) * toward + np.sin(e) * vertical, np.cos(e) * vertical - np.sin(e) * toward
    else:
        toward = _unit(eye)
        if up is None:
            up = [0.0, 0.0, 1.0] if abs(toward[2]) < 0.95 else [0.0, 1.0, 0.0]
        vertical = np.asarray(up, dtype=float) - np.dot(up, toward) * toward
        vertical = _unit(vertical)
        right = np.cross(vertical, toward)
    right, vertical, toward = _unit(right), _unit(vertical), _unit(toward)
    centre = coords.mean(axis=0)
    x, y = (coords - centre) @ right, (coords - centre) @ vertical
    centre = centre + 0.5 * (x.min() + x.max()) * right + 0.5 * (y.min() + y.max()) * vertical
    return View(
        center=centre,
        right=right,
        up=vertical,
        toward=toward,
        half_width=0.5 * float(x.max() - x.min()) + padding,
        half_height=0.5 * float(y.max() - y.min()) + padding,
    )


def _rgb(color: str) -> np.ndarray:
    """RGB in [0, 1] from a matplotlib colour or a CSS ``rgb(r, g, b)`` string."""
    match = re.fullmatch(r"\s*rgb\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\s*", color)
    if match:
        return np.array([int(c) for c in match.groups()], dtype=float) / 255.0
    return np.array(to_rgb(color))


def _segmented_tube(segments: int = 16, rings: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Open tube of radius 1 from z = 0 to 1, cut into short bands.

    Long triangles would get one depth for their whole length and could be painted over the atom
    they start in; short bands sort correctly against the balls.
    """
    ang = 2 * np.pi * np.arange(segments) / segments
    z = np.linspace(0.0, 1.0, rings + 1)
    verts = np.array([[np.cos(t), np.sin(t), zz] for zz in z for t in ang])
    k = np.arange(segments)
    faces = []
    for i in range(rings):
        a, b = i * segments + k, i * segments + (k + 1) % segments
        faces.append(np.stack([a, b, b + segments], 1))
        faces.append(np.stack([a, b + segments, a + segments], 1))
    return verts, np.concatenate(faces).astype(np.int32)


_SPHERE = unit_sphere(3)
_TUBE = _segmented_tube()


def _scene_parts(mol: Molecule, orbital_data: Optional[OrbitalData], isovalue: Optional[float],
                 atom_scale: float, bond_width: float, bond_scale: float,
                 pos_color: str, neg_color: str, opacity: float) -> list[tuple]:
    """Meshes of the scene as (vertices (n, 3), faces (m, 3), rgb, alpha, material) groups."""
    parts = []
    radii = [r * float(atom_scale) for r in _atom_radii(mol)]
    bonds = mol.weighted_bonds(scale=float(bond_scale))
    groups = molecule_meshes(mol.coords, radii, _atom_colors(mol), bonds,
                             _BOND_RADIUS * float(bond_width) / 10.0, sphere=_SPHERE, cylinder=_TUBE)
    for color, kinds in groups.items():
        for kind in ("bonds", "atoms"):
            verts, faces, _ = kinds[kind]
            if len(faces):
                parts.append((np.asarray(verts), np.asarray(faces), _rgb(color), 1.0, _MOLECULE_MATERIAL))
    if orbital_data is not None:
        values = np.asarray(orbital_data.values).reshape(orbital_data.steps)
        iso = 0.15 * float(np.abs(values).max()) if isovalue is None else float(isovalue)
        (nv, nf), (pv, pf) = _orbital_meshes(values, iso, orbital_data.origin, orbital_data.spacing)
        for verts, faces, color in ((nv, nf, neg_color), (pv, pf, pos_color)):
            if len(faces):
                parts.append((np.asarray(verts), np.asarray(faces), _rgb(color), float(opacity),
                              _ORBITAL_MATERIAL))
    return parts


def _shade(normals: np.ndarray, rgb: np.ndarray, material: tuple) -> np.ndarray:
    ambient, diffuse, specular, shininess = material
    lambert = np.clip(normals @ _LIGHT, 0.0, None)
    highlight = np.clip(normals @ _HALFWAY, 0.0, None) ** shininess
    color = rgb[None, :] * (ambient + diffuse * lambert)[..., None] + specular * highlight[..., None]
    return np.clip(color, 0.0, 1.0)


def _vertex_normals(verts: np.ndarray, faces: np.ndarray, face_normals: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals (``face_normals`` unnormalized, so their length is the weight)."""
    normals = np.zeros_like(verts)
    for k in range(3):
        np.add.at(normals, faces[:, k], face_normals)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.where(length > 0, length, 1.0)


class _GouraudTriangles(Collection):
    """Triangles with one colour per vertex, blended smoothly (a PDF smooth shading)."""

    def __init__(self, triangles: np.ndarray, colors: np.ndarray, **kwargs):
        super().__init__(**kwargs)
        self._triangles = np.asarray(triangles, dtype=float)
        self._vertex_colors = np.asarray(colors, dtype=float)

    def get_datalim(self, transData):
        return Bbox.from_extents(*self._triangles.reshape(-1, 2).min(0), *self._triangles.reshape(-1, 2).max(0))

    @allow_rasterization
    def draw(self, renderer):
        if not self.get_visible() or len(self._triangles) == 0:
            return
        renderer.open_group(type(self).__name__, gid=self.get_gid())
        gc = renderer.new_gc()
        self._set_gc_clip(gc)
        renderer.draw_gouraud_triangles(gc, self._triangles, self._vertex_colors,
                                        self.get_transform().frozen())
        gc.restore()
        renderer.close_group(type(self).__name__)


def draw_scene(ax, mol: Any, orbital_data: Optional[OrbitalData] = None, isovalue: Optional[float] = None, *,
               view: Optional[View] = None, atom_scale: float = 1.0, bond_width: float = 6,
               bond_scale: float = 1.2, opacity: float = 1.0, pos_color: str = _POS_COLOR,
               neg_color: str = _NEG_COLOR, smooth: bool = True, rasterize: bool = False) -> View:
    """Draw a molecule and (optionally) one orbital into a matplotlib ``Axes``.

    The arguments mirror :func:`orbitaldash.app.build_figure` (without importing Dash). ``isovalue`` is absolute (atomic
    units, like the PySCF orbital values); ``None`` takes 0.15 of the largest value, as the app
    does. Opaque scenes are shaded smoothly (one colour per vertex, interpolated), on top of a flat
    copy whose antialiased edges keep the outlines clean. With ``opacity < 1`` the lobes keep
    their back faces and every triangle is blended back to front with one flat colour, so atoms
    show through. The axes get equal scaling, the view's limits and no frame.

    Returns:
        The :class:`View` used (built with :func:`auto_view` if none was given).
    """
    mol = as_molecule(mol)
    view = auto_view(mol) if view is None else view
    parts = _scene_parts(mol, orbital_data, isovalue, atom_scale, bond_width, bond_scale,
                         pos_color, neg_color, opacity)
    smooth = smooth and all(alpha >= 1.0 for *_, alpha, _ in parts)
    tris, flat, gouraud, depths = [], [], [], []
    for verts, faces, rgb, alpha, material in parts:
        cam = view.to_camera(verts)
        tri = cam[faces]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        length = np.linalg.norm(normals, axis=1)
        keep = length > 0
        if alpha >= 1.0:
            keep &= normals[:, 2] > 0  # closed surface: the back faces are hidden
        unit = normals / np.where(length > 0, length, 1.0)[:, None]
        unit[unit[:, 2] < 0] *= -1.0  # back faces of transparent lobes are lit from inside
        flat.append(np.column_stack([_shade(unit[keep], rgb, material), np.full(keep.sum(), alpha)]))
        if smooth:
            shaded = _shade(_vertex_normals(cam, faces, normals), rgb, material)
            gouraud.append(np.concatenate([shaded, np.ones((len(cam), 1))], axis=1)[faces[keep]])
        tris.append(tri[keep, :, :2])
        depths.append(tri[keep, :, 2].mean(axis=1))
    order = np.argsort(np.concatenate(depths), kind="stable")  # far to near
    tris, flat = np.concatenate(tris)[order], np.concatenate(flat)[order]
    edges = flat.copy()
    edges[flat[:, 3] < 1.0, 3] = 0.0  # outlines would blend twice on transparent triangles
    layers = [PolyCollection(tris, facecolors=flat, edgecolors=edges, linewidths=_SEAM_WIDTH,
                             joinstyle="round")]
    if smooth:
        layers.append(_GouraudTriangles(tris, np.concatenate(gouraud)[order]))
    for layer in layers:
        layer.set_rasterized(bool(rasterize))
        ax.add_collection(layer, autolim=False)
    ax.set_xlim(-view.half_width, view.half_width)
    ax.set_ylim(-view.half_height, view.half_height)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return view


def export_image(path: Union[str, Path], mol: Any, orbital_data: Optional[OrbitalData] = None,
                 isovalue: Optional[float] = None, *, view: Optional[View] = None, width: float = 3.0,
                 dpi: int = 300, background: Optional[str] = None, **style) -> View:
    """Write a molecule and (optionally) one orbital to an image file.

    The format follows the suffix of ``path`` (``.pdf``, ``.svg``, ``.png``, ...). PDF and SVG are
    vector files; pass ``rasterize=True`` to embed the drawing as a bitmap of ``dpi`` instead,
    which keeps files small for large meshes.

    Args:
        path: Output file.
        mol: :class:`Molecule`, any geometry ``standardize_geometry`` accepts, or a PySCF ``Mole``.
        orbital_data: Optional orbital on a grid (see :class:`OrbitalEvaluator`).
        isovalue: Absolute isovalue; ``None`` takes 0.15 of the largest value.
        view: Camera; ``None`` frames this molecule with :func:`auto_view`.
        width: Image width in inches; the height follows the view's aspect ratio.
        dpi: Resolution of bitmaps (PNG, or rasterized PDF/SVG).
        background: Background colour; ``None`` leaves it transparent.
        **style: Passed to :func:`draw_scene` (``atom_scale``, ``bond_width``, ``opacity``, ...).

    Returns:
        The :class:`View` used, to reuse for further images.
    """
    mol = as_molecule(mol)
    view = auto_view(mol) if view is None else view
    fig = Figure(figsize=(width, width * view.aspect))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    draw_scene(ax, mol, orbital_data, isovalue, view=view, **style)
    if background is None:
        fig.savefig(path, dpi=dpi, transparent=True)
    else:
        fig.savefig(path, dpi=dpi, facecolor=background)
    return view


def export_orbitals(path_pattern: str, geometry: Any, mo_coeff: np.ndarray, indices: Iterable[int], *,
                    basis: Any = None, isovalue: float = 0.04, spacing: float = 0.15,
                    view: Optional[View] = None, **kwargs) -> View:
    """Write one image per orbital, all with the same camera.

    Args:
        path_pattern: Output path with an ``{index}`` field, e.g. ``"figs/mo_{index}.pdf"``.
        geometry: A PySCF ``Mole`` (which then also gives the basis) or any geometry that
            ``standardize_geometry`` accepts.
        mo_coeff: MO coefficients (n_ao, n_mo); columns are orbitals.
        indices: Columns of ``mo_coeff`` to draw.
        basis: Basis or PySCF ``Mole`` for the AOs; defaults to ``geometry`` if that is a ``Mole``.
        isovalue: Absolute isovalue in atomic units (Jmol's ``mo cutoff``).
        spacing: Grid spacing in Angstrom.
        view: Camera; ``None`` frames the molecule with :func:`auto_view`.
        **kwargs: Passed to :func:`export_image` (``width``, ``opacity``, ``rasterize``, ...).

    Returns:
        The :class:`View` used.
    """
    if basis is None:
        if not hasattr(geometry, "eval_gto"):
            raise ValueError("Pass 'basis' unless 'geometry' is a PySCF Mole.")
        basis = geometry
    mol = as_molecule(geometry)
    view = auto_view(mol) if view is None else view
    evaluator = OrbitalEvaluator(mol, basis, np.asarray(mo_coeff), spacing=spacing)
    for idx in indices:
        export_image(path_pattern.format(index=idx), mol, evaluator.orbital_data(int(idx)), isovalue,
                     view=view, **kwargs)
    return view
