r"""One case of the :math:`f_{max}` sweep, microtissue between pillars: stage A, cut or stage B.

Problem: the demo of this folder with the cell law of ``case.json`` (``sweep_case``; tension-only PEE in both
stages, so that the stage A hand-over is consistent with stage B):

* stage A (``pillars_biaxial.py``): gel + Hill chain held by twelve pillars, :math:`\alpha` ramped 0 -> 1 in 10 s,
  then held to 48 h;
* cut (``pillars_cut_to_core.py``, serial): core patch and its four pillars, stage A state transferred;
* stage B (``pillars_uniaxial_release.py``): side reaction released over ``release_duration``
  (:math:`R_u(\mathbf s) - \bar\beta(t) R_u(\mathbf s_A) = 0`), then 48 h on four pillars.

Unknowns, weak form, BCs: module docstrings of these files. Outputs: those of the demo
(``outputs_pillars_biaxial/``, ``outputs_pillars_uniaxial_release/``) in the current (case) folder.

Usage (in the case folder; the launcher mounts the demo code at ``/app/demos/applications/mostert2026_constraints``)::

    mpirun -np 30 python3 <demo>/pillars/sweep_pillars.py stage_a
    python3 <demo>/pillars/sweep_pillars.py cut
    mpirun -np 30 python3 <demo>/pillars/sweep_pillars.py stage_b
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import dolfin

from fenicsoft import io

project_root = str(Path(__file__).resolve().parents[4])
if project_root not in sys.path:
	sys.path.insert(0, project_root)

import demos.applications.mostert2026_constraints.pillars.pillars_biaxial as stage_a  # noqa: E402
import demos.applications.mostert2026_constraints.pillars.pillars_cut_to_core as cut_to_core  # noqa: E402
import demos.applications.mostert2026_constraints.pillars.pillars_uniaxial_release as stage_b  # noqa: E402
from demos.applications.mostert2026_constraints import sweep_case  # noqa: E402

comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)

CASE_KEYS = (*sweep_case.HILL_KEYS, "release_duration")
"""Required keys of ``case.json`` (SI)."""


def inputs(case: Dict[str, Any]) -> Tuple[stage_a.UserInputs, stage_b.UserInputs]:
	"""Stage A and stage B configurations of the case (same cell law).

	Args:
	    case: Parameters (``sweep_case.read_case``).

	Returns:
	    ``(stage A inputs, stage B inputs)``.
	"""
	hill = sweep_case.hill_inputs(case)
	return stage_a.UserInputs(**hill), stage_b.UserInputs(**hill, steps=stage_b.release_steps(case["release_duration"]))


def main(stage: str) -> bool:
	"""Run one stage of the case.

	Args:
	    stage: ``"stage_a"``, ``"cut"`` (serial) or ``"stage_b"``.

	Returns:
	    True if the stage completed.
	"""
	stage_a_inputs, stage_b_inputs = inputs(sweep_case.read_case(required=CASE_KEYS))
	if stage == "cut":
		cut_to_core.cut(stage_a_inputs, stage_b_inputs)
		return True
	sweep_case.set_mumps_options()
	if stage == "stage_a":
		return stage_a.main(stage_a_inputs)
	return stage_b.main(stage_b_inputs)


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	parser.add_argument("stage", choices=("stage_a", "cut", "stage_b"))
	args = parser.parse_args()
	io.configure_logging(rank)
	if rank == 0:
		logging.getLogger(__name__).info(f"Sweep case {sweep_case.read_case(required=CASE_KEYS)}, {args.stage}.")
	if not main(args.stage):
		comm.Abort(errorcode=1)
