"""HF molecule CASCI(4,4) with a hand-picked active space, shown in two orbital orders.

The active orbitals are RHF orbitals 2, 4, 6 and 8 (0-based), which are not the ones closest
to the Fermi level. ``CASCI.sort_mo(..., base=0)`` moves them into the active block.

- ``--order reordered`` (default): pass the sorted MO matrix. The active orbitals then sit
  next to each other (indices 3-6 here) and the viewer marks them as active.
- ``--order hf``: keep the RHF order and pass ``active=[2, 4, 6, 8]``. These are the same
  orbitals, highlighted where they are in the RHF order.

``active`` is always 0-based. ``sort_mo`` is 1-based unless you pass ``base=0``.

Run:
    python examples/hf_casci.py [--order reordered|hf]

Requires: pyscf
"""
from __future__ import annotations

import argparse

from pyscf import gto, mcscf, scf

from orbitaldash import launch_app

ACTIVE = [2, 4, 6, 8]  # 0-based RHF orbital indices


def main() -> None:
    parser = argparse.ArgumentParser(description="CASCI(4,4) of HF in the orbital viewer.")
    parser.add_argument("--order", choices=["reordered", "hf"], default="reordered")
    args = parser.parse_args()

    mol = gto.M(atom="H 0 0 0; F 0 0 1.2", basis="cc-pvdz", verbose=0)
    mf = scf.RHF(mol).run()
    mycas = mcscf.CASCI(mf, 4, 4)
    mycas.canonicalization = False
    mo = mycas.sort_mo(ACTIVE, base=0)
    mycas.kernel(mo)
    print(f"E(RHF) = {mf.e_tot:.6f}  E(CASCI) = {mycas.e_tot:.6f}")

    if args.order == "reordered":
        # The CASCI object gives the active block [ncore, ncore + ncas) automatically.
        launch_app(mycas, mo_coeff=mo, port=8055)
    else:
        launch_app(mycas, mo_coeff=mf.mo_coeff, active=ACTIVE, port=8056)


if __name__ == "__main__":
    main()
