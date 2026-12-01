"""The look shared by the Dash app and the static exporter: colours, ball sizes, orbital lobes.

Kept free of Dash and Plotly so that :mod:`orbitaldash.export` works where only numpy, scipy and
matplotlib are installed (e.g. a cluster environment).
"""

import numpy as np

from .geometry import ELEMENT_COLORS, VDW_RADII
from .mesh import isosurface_mesh, taubin_smooth

_POS_COLOR = 'rgb(220, 50, 47)'
_NEG_COLOR = 'rgb(38, 139, 210)'
# Ball-and-stick model: balls of 0.22x the van der Waals radius, sticks of 0.13 A radius at the
# default UI values (atom scale 1, bond width 10); both are real sizes, so they zoom naturally.
_BALL_SCALE = 0.22
_BOND_RADIUS = 0.13


def _atom_radii(mol) -> list[float]:
    """Ball radii in Angstrom (before the UI atom scale)."""
    return [_BALL_SCALE * VDW_RADII.get(int(z), 1.8) for z in mol.atomic_numbers]


def _atom_colors(mol) -> list[str]:
    return [ELEMENT_COLORS.get(int(z), '#BBBBBB') for z in mol.atomic_numbers]


def _orbital_meshes(V: np.ndarray, isovalue: float, origin, spacing: float):
    """Triangle meshes of the negative and positive lobes, as ((verts, faces), (verts, faces)).

    Vertices are lightly smoothed so Plotly's shading shows no facets.
    """
    out = []
    for field in (-V, V):
        verts, faces = isosurface_mesh(field, float(isovalue), origin, spacing)
        out.append((taubin_smooth(verts, faces), faces))
    return out[0], out[1]
