import numpy as np
from orbitaldash.geometry import standardize_geometry


def test_water_bonds_present():
    # Same geometry as example (approximate water geometry)
    geom = {"symbols": ["O", "H", "H"], "coords": np.array([
        [0.0, 0.0, 0.0],
        [0.0, -0.757, 0.587],
        [0.0, 0.757, 0.587]
    ])}
    mol = standardize_geometry(geom)
    bonds = mol.infer_bonds()
    # Expect exactly two O-H bonds and no H-H bond (due to distance and radii)
    oh_pairs = {tuple(sorted(b)) for b in bonds if 0 in b}
    hh_pairs = {tuple(sorted(b)) for b in bonds if b[0] != 0 and b[1] != 0}
    assert len(oh_pairs) == 2, f"Expected 2 O-H bonds, got {oh_pairs}"
    assert len(hh_pairs) == 0, f"Unexpected H-H bond detected: {hh_pairs}"


def test_n2_triple_bond_order():
    # Approximate N2 equilibrium geometry
    geom = {"symbols": ["N", "N"], "coords": np.array(
        [[0.0, 0.0, -0.55], [0.0, 0.0, 0.55]])}
    mol = standardize_geometry(geom)
    bonds = mol.infer_bonds(with_order=True)
    assert len(bonds) == 1
    i, j, order = bonds[0]
    assert {i, j} == {0, 1}
    # Visualization heuristic should classify this as triple
    assert order == 3


def test_weighted_bonds_fade_with_distance():
    def weight(d):
        mol = standardize_geometry({"symbols": ["C", "N"], "coords": np.array([[0.0, 0.0, 0.0], [d, 0.0, 0.0]])})
        bonds = mol.weighted_bonds()
        return bonds[0][3] if bonds else 0.0

    # C-N radius sum 1.47 A: full up to 1.05x (1.54 A), gone from 1.35x (1.98 A), monotonic between.
    assert weight(1.47) == 1.0 and weight(1.54) == 1.0
    assert weight(2.0) == 0.0
    ws = [weight(d) for d in np.linspace(1.55, 1.90, 8)]  # (below 0.02 a bond is dropped)
    assert all(a > b for a, b in zip(ws, ws[1:])) and 0 < ws[-1] < ws[0] < 1


def test_weighted_bonds_agree_with_infer_bonds_for_normal_molecules():
    geom = {"symbols": ["O", "H", "H"], "coords": np.array([[0.0, 0.0, 0.0], [0.0, -0.757, 0.587], [0.0, 0.757, 0.587]])}
    mol = standardize_geometry(geom)
    weighted = {(i, j): (order, w) for i, j, order, w in mol.weighted_bonds()}
    assert set(weighted) == {tuple(b) for b in mol.infer_bonds()}
    assert all(w == 1.0 for _order, w in weighted.values())
