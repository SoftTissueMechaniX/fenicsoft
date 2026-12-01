r"""One case of the :math:`f_{max}` sweep, gel disc free floating or held in a rigid, impermeable well.

Problem: ``hill_cylinder.py`` (gel disc with the volume of the pillar microtissue, Hill chain; :math:`\alpha` ramped
0 -> 1 in 10 s then held, 96 h = the two 48 h stages of the pillars) with the cell law of ``case.json``
(``sweep_case``: tension-only PEE) and its constraint, ``held`` in ``case.json``:

* ``held = false``: free floating, drained and traction-free, 3-2-1 support;
* ``held = true``: :math:`\mathbf u = \mathbf 0` and impermeable on the lateral wall and the bottom, :math:`p = 0`
  and traction-free on the top only.

Unknowns, weak form, BCs: module docstring of ``hill_cylinder.py``. Outputs (current, case folder):
``outputs_hill_cylinder_free/`` or ``outputs_hill_cylinder_held/`` (XDMF; ``.dat`` with ``mean_jacobian``
:math:`= V/V_0`, ``top_center_disp_z`` (thinning), ``wall_disp_y`` :math:`= -\Delta R` (free), orientation order,
well reactions ``wall_force_r`` (N), ``wall_traction_r`` (Pa), ``bottom_force_z`` (N), :math:`\approx 0` when free).

Usage (in the case folder): ``mpirun -np 16 python3 <demo>/cylinder/sweep_cylinder.py``.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import dolfin

from fenicsoft import io

project_root = str(Path(__file__).resolve().parents[2])  # folder holding mostert2026_constraints/
if project_root not in sys.path:
	sys.path.insert(0, project_root)

import mostert2026_constraints.cylinder.hill_cylinder as cylinder  # noqa: E402
from mostert2026_constraints import sweep_case  # noqa: E402

comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)

CASE_KEYS = (*sweep_case.HILL_KEYS, "held")
"""Required keys of ``case.json``."""


def main() -> bool:
	"""Run the disc with the case's cell law and constraint.

	Returns:
	    True if the simulation completed.
	"""
	case = sweep_case.read_case(required=CASE_KEYS)
	if rank == 0:
		logging.getLogger(__name__).info(f"Sweep case {case}.")
	user_inputs = cylinder.UserInputs(**sweep_case.hill_inputs(case), held=bool(case["held"]))
	sweep_case.set_mumps_options()
	return cylinder.main(user_inputs)


if __name__ == "__main__":
	io.configure_logging(rank)
	if not main():
		comm.Abort(errorcode=1)
