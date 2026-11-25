r"""Parameters of one case of the :math:`f_{max}` sweep (``case.json``) and solver options shared by the geometries.

The launcher (``launch_sweep.sh``) writes ``case.json`` in each case folder; ``pillars/sweep_pillars.py`` and
``cylinder/sweep_cylinder.py`` read it (current directory) and build the demo ``UserInputs`` from it. Only
:math:`f_{max}` changes between the cases of the article; the cell law is

.. math::
	T = \alpha f_{max} f_{FL}(\lambda_a)\,h(D_a) + T_p(\lambda_a) = T_e(\lambda_e), \qquad
	f_{FL} = e^{-((\lambda_a - \lambda_{opt})/W)^2}, \qquad
	T_p = \tfrac{k_p}{2}\lambda_a^2\langle\lambda_a^2 - 1\rangle_+ \ (\texttt{pee\_variant = "tension\_only"}),

with :math:`\lambda_{opt} = 1`, :math:`W = 0.15`, :math:`k_e = k_p = 1` MPa (``fenicsoft.materials.cell.active.hill``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Sequence

CASE_FILE = Path("./case.json")
"""Parameters of the case (written by the launcher), in the current directory."""
HILL_KEYS: Sequence[str] = ("f_max", "lmbda_opt", "width_fl", "k_e", "k_p", "pee_variant", "k_2p")
"""Cell-law keys of :data:`CASE_FILE`, passed as is to the demo ``UserInputs`` (SI)."""
MUMPS_OPTIONS: Dict[str, int] = {"mat_mumps_icntl_14": 200, "mat_mumps_icntl_4": 1}
"""PETSc options of the MUMPS LU (global options database, read by the solver's ``setFromOptions``):
ICNTL(14) = 200 % extra workspace (default 20-35 %: a factorisation with more delayed pivots than estimated fails with
INFOG(1) = -9, reported by PETSc as ``DIVERGED_PC_FAILED``); ICNTL(4) = 1: MUMPS prints its error codes."""


def read_case(path: Path = CASE_FILE, required: Sequence[str] = HILL_KEYS) -> Dict[str, Any]:
	"""Read ``case.json`` and check its keys.

	Args:
	    path: Case file.
	    required: Keys that must be present.

	Returns:
	    Key -> value (SI).

	Raises:
	    KeyError: A key of ``required`` is missing.
	"""
	case = json.loads(Path(path).read_text())
	missing = [key for key in required if key not in case]
	if missing:
		raise KeyError(f"{path}: missing {missing}.")
	return case


def hill_inputs(case: Dict[str, Any]) -> Dict[str, Any]:
	"""Cell-law fields of the demo ``UserInputs`` (:data:`HILL_KEYS`).

	Args:
	    case: Parameters (:func:`read_case`).

	Returns:
	    ``UserInputs`` keyword arguments.
	"""
	return {key: case[key] for key in HILL_KEYS}


def set_mumps_options() -> None:
	"""Put :data:`MUMPS_OPTIONS` in the PETSc options database (call before the solver is built)."""
	import dolfin  # local: keeps this module importable without FEniCS (tests, launcher)

	for key, value in MUMPS_OPTIONS.items():
		dolfin.PETScOptions.set(key, value)
