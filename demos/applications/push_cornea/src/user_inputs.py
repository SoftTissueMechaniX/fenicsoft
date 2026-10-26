"""Module file for the "push_cornea" demo that handles the definition of a base class for the user inputs."""

from __future__ import annotations

# Local files
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from dolfin_mech.problems import Problem

from fenicsoft.mesh_geometries import Bicone, CorneaGeometry, GmshKeys, MeshOptions

project_root = str(Path(__file__).resolve().parents[4])
if project_root not in sys.path:
	sys.path.insert(0, project_root)

import demos.applications.push_cornea.src.problem as problem  # isort: skip # noqa: E402


@dataclass(slots=True, frozen=True)
class MaterialParameter:
	"""Base Class for material parameters.

	Attributes:
		name (str): Name of the material.
		initial_guess (float): initial guess for this value
		bounds (Tuple[Optional[float], Optional[float]]): Bounds for this values (min, max).
		history (List[float]): List of values previously taken by this parameter.
	"""

	name: str
	initial_guess: float
	bounds: Tuple[Optional[float], Optional[float]] = (None, None)
	history: List[float] = field(default_factory=lambda: [])


ProblemConstructor = Callable[[Dict[str, float], Path, "UserInputs"], Problem]
"""Type alias for the common function type that will initialize the problem."""


@dataclass(slots=True, frozen=True)
class UserInputs:
	"""Configuration parameters for the cornea simulation.

	This class centralizes all geometric, material, and numerical settings.
	It uses a frozen dataclass to ensure parameters remain constant throughout
	the simulation execution.

	Attributes:
		optimize (bool): Whether to optimize the parameters or just run the simulation.

		outputs_prefix (Path): Base folder for all output files.
		stem_name (str): Base filename for output files.
		stem_mesh_name (str): Base name for the generated mesh files.
		experimental_data_path (Path): Path to the experimental data file.

		geometry (CorneaGeometry): Geometry values for the cornea.
		mesh_options (MeshOptions): Mesh generation options.

		displacement_degree (int): Polynomial degree for the displacement field.
		quadrature_degree (int): Polynomial degree for the quadrature.
		foi_degree (int): Polynomial degree for the fields of interests (foi).

		displacement_family (str): Finite element family (e.g. "CG", "DG") for the displacement subsol.
		displacement_name (str): Name given to the displacement subsol.
		gradient_family (str): Finite element family (e.g. "CG", "DG") used for the auxiliary Laplacian gradient
			subsol computed in :func:`demos.applications.push_cornea.src.gradient.compute_gradient`.
		gradient_name (str): Name given to the auxiliary Laplacian gradient subsol.

		problem_constructor (ProblemConstructor): Function to create the problem.
		material_parameters: List[MaterialParameter]: List of material parameters required for this problems.
			These are the parameters to be optimized.

		nb_steps (int): Number of substeps the simulation takes each time (to reach the target pressure).
		pressure_final (float): Target pressure.

		solver_parameters (Dict[str, Any]): dolfin_mech solver parameters.
		integrator_parameters (Dict[str, Any]): dolfin_mech integrator parameters.
		optimize_parameters (Dict[str, Any]): scipy optimizer parameters.

		write_status (bool): Whether to plot/write the status at each iteration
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

	nb_steps: int = 15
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
