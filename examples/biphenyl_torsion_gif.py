"""Example: a GIF of one orbital following a biphenyl ring as it twists (the README animation).

One phenyl ring of biphenyl turns about the inter-ring bond in 15 degree steps, 0..180 degrees.
``data/biphenyl_torsion_rose_pi.h5`` holds the 12 pi orbitals at every angle: ROSE intrinsic
bond orbitals in uncontracted cc-pVDZ (Cartesian), tracked frame to frame (overlap between
neighbouring geometries, Hungarian assignment, signs fixed), so orbital k is the same orbital
in every frame. Orbitals 0-5 are occupied, 6-11 virtual; 11 is the turning ring's highest pi*.
The file also has the CAS(12,12)-CI energy in that pi space at every angle.

The script evaluates one orbital on a grid per frame, draws every frame with one fixed camera
(``orbitaldash.export``) and writes a GIF that plays 0 -> 180 -> 0. Going back and forth keeps
the loop smooth: over the half turn this orbital comes back with the opposite sign.

Run:
    python examples/biphenyl_torsion_gif.py                # writes biphenyl_torsion.gif
    python examples/biphenyl_torsion_gif.py --orbital 5    # another orbital
    python examples/biphenyl_torsion_gif.py --view         # browse all 12 in the viewer instead

Requires: pyscf, h5py, pillow
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import h5py
import numpy as np
from pyscf import gto

from orbitaldash import launch_app
from orbitaldash.export import auto_view, export_image
from orbitaldash.orbitals import OrbitalEvaluator

DATA = Path(__file__).resolve().parent / "data" / "biphenyl_torsion_rose_pi.h5"


def load_trajectory(path: Path = DATA) -> list[dict]:
    """Frames in the form ``launch_app(trajectory=...)`` takes."""
    frames = []
    with h5py.File(path, "r") as h5:
        symbols = [s.decode() for s in h5["symbols"][()]]
        basis, cart = str(h5.attrs["basis"]), bool(h5.attrs["cart"])
        for k, angle in enumerate(h5["angle"][()]):
            coords = h5["coords"][k]
            mol = gto.M(atom=list(zip(symbols, coords)), basis=basis, cart=cart,
                        unit="Angstrom", verbose=0)
            frames.append({
                "geometry": {"symbols": symbols, "coords": coords},
                "basis": mol,
                "mo_coeff": h5["mo_coeff"][k].astype(np.float64),
                "mo_energies": h5["mo_energy"][k],
                "mo_occ": h5["mo_occ"][k],
                "metadata": {"reaction_coordinate": float(angle),
                             "pes": {"CAS(12,12)-CI": float(h5["e_casci"][k])}},
            })
    return frames


def write_gif(frames: list[dict], orbital: int, out: Path, isovalue: float = 0.04,
              ms_per_frame: int = 180) -> None:
    from PIL import Image

    view = auto_view([f["basis"] for f in frames], elev=15.0, azim=35.0)  # one camera for all
    images = []
    with tempfile.TemporaryDirectory() as tmp:
        for k, f in enumerate(frames):
            evaluator = OrbitalEvaluator(f["geometry"], f["basis"], f["mo_coeff"][:, [orbital]],
                                         spacing=0.25)
            png = Path(tmp) / f"frame_{k:02d}.png"
            export_image(png, f["geometry"], evaluator.orbital_data(0), isovalue, view=view,
                         width=4.0, dpi=110, background="white")
            images.append(Image.open(png).convert("RGB"))
            print(f"frame {k + 1}/{len(frames)}", flush=True)
    sequence = images + images[-2:0:-1]  # 0 -> 180 -> 0, end frames shown once
    palette = sequence[0].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    sequence = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in sequence]
    sequence[0].save(out, save_all=True, append_images=sequence[1:], duration=ms_per_frame,
                     loop=0, optimize=True)
    print(f"Wrote {out} ({out.stat().st_size / 1024:.0f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="GIF of a biphenyl orbital along the torsion.")
    parser.add_argument("--orbital", type=int, default=11, help="orbital 0-11 (default: 11)")
    parser.add_argument("--out", type=Path, default=Path("biphenyl_torsion.gif"))
    parser.add_argument("--view", action="store_true", help="open the trajectory viewer instead")
    args = parser.parse_args()

    frames = load_trajectory()
    if args.view:
        launch_app(trajectory=frames, mode="lazy", spacing_options=[0.25], port=8063)
    else:
        write_gif(frames, args.orbital, args.out)


if __name__ == "__main__":
    main()
