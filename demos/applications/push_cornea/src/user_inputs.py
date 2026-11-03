r"""Inputs of the push-cornea demo."""

from __future__ import annotations

# Local files
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from dolfin_mech.problems import Problem

from fenicsoft import integration
from fenicsoft.mesh_geometries import Bicone, CorneaGeometry, GmshKeys, MeshOptions

project_root = str(Path(__file__).resolve().parents[4])
if project_root not in sys.path:
	sys.path.insert(0, project_root)

import demos.applications.push_cornea.src.problem as problem  # isort: skip # noqa: E402


@dataclass(slots=True, frozen=True)
class MaterialParameter:
	r"""Material parameter to identify.

	Attributes:
	    name: Key in the parameter dictionary.
	    initial_guess: Initial value.
	    bounds: ``(min, max)``, ``None`` for unbounded.
	    history: Values taken during the optimisation.
	"""

	name: str
	initial_guess: float
	bounds: Tuple[Optional[float], Optional[float]] = (None, None)
	history: List[float] = field(default_factory=lambda: [])


ProblemConstructor = Callable[[Dict[str, float], Path, "UserInputs"], Problem]
"""Type alias for the common function type that will initialize the problem."""


@dataclass(slots=True, frozen=True)
class UserInputs:
	r"""Inputs of the demo (mm, MPa).

	Attributes:
	    optimize: Optimise the parameters, else one run at the initial guess.
	    outputs_prefix: Output root folder.
	    stem_name: Base name of results and logs.
	    stem_mesh_name: Base name of the mesh files.
	    experimental_data_path: Experimental CSV (pressure in mmHg, apex displacement).
	    geometry: Cornea geometry.
	    mesh_options: Gmsh options.
	    problem_constructor: ``(parameters, mesh path, inputs) -> Problem``.
	    material_parameters: Parameters to identify.
	    displacement_degree: Degree of :math:`\mathbf u`.
	    quadrature_degree: Quadrature degree.
	    foi_degree: Degree of the output fields.
	    displacement_family: Element family of :math:`\mathbf u`.
	    displacement_name: Name of :math:`\mathbf u`.
	    gradient_family: Element family of :math:`g` (:mod:`~demos.applications.push_cornea.src.gradient`).
	    gradient_name: Name of :math:`g`.
	    step: Loading step: duration 15 = 15 increments of initial size 1 (adaptive).
	    pressure_final: Final pressure :math:`P` (MPa).
	    solver_parameters: Newton parameters.
	    integrator_parameters: Adaptive time-stepping parameters.
	    optimize_parameters: Options of :func:`scipy.optimize.minimize`.
	    write_status: Append the error and parameters to ``status.txt`` at each evaluation.
	"""

	optimize: bool = True

	outputs_prefix: Path = Path("./outputs")
	stem_name: str = "push_cornea"
	stem_mesh_name: str = "cornea_mesh"
	experimental_data_path: Path = Path("resources/apex_pressure_JMA.csv")

	geometry: CorneaGeometry = field(
		default_factory=lambda: CorneaGeometry(
			bicone_bot=Bicone(6.5, 5.8, -0.85, -0.65),
			bicone_top=Bicone(7.5, 6.8, -0.7, -0.9),
			a0=11 / 2,
			b0=5,
			a1=11.85 / 2,
			b1=5.25,
			spacing=0.581,
		),
	)

	mesh_options: MeshOptions = field(
		default_factory=lambda: MeshOptions(
			min_size=0.20,
			max_size=0.25,
			extra_opts={
				GmshKeys.OPTIMIZE_NETGEN: 1,  # Legacy format
				GmshKeys.TERMINAL: 1,
			},
		)
	)

	problem_constructor: ProblemConstructor = field(default_factory=lambda: problem.initialize_default_problem)
	material_parameters: List[MaterialParameter] = field(default_factory=lambda: [])

	displacement_degree: int = 2
	quadrature_degree: int = 4
	foi_degree: int = 0

	displacement_family: str = "CG"
	displacement_name: str = "U"
	gradient_family: str = "CG"
	gradient_name: str = "LinearGradient"

	step: integration.Step = integration.Step(duration=15.0, init_dt=1.0, min_dt=1.0)
	pressure_final: float = 1.5e-2

	solver_parameters: Dict[str, Any] = field(
		default_factory=lambda: {
			"sol_tol": [1e-6],
			"n_iter_max": 32,
		}
	)

	integrator_parameters: Dict[str, Any] = field(
		default_factory=lambda: {
			"n_iter_for_accel": 4,
			"n_iter_for_decel": 16,
			"accel_coeff": 2.0,
			"decel_coeff": 2.0,
		}
	)

	optimize_parameters: Dict[str, int] = field(default_factory=lambda: {})

	write_status: bool = True
