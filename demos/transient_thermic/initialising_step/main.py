# ----------------------------------- #
# Author:          Thomas Lavigne       #
# Affiliation:     LMS, Polytechnique   #
# Fund:            ANR ROSALY           #
# Date:            18-12-2025           #
# ----------------------------------- #

r"""Transient thermal diffusion simulation on a 2D rectangular domain.

This module provides a structured implementation of a heat equation solver.
It simulates temperature evolution in a solid medium with a Dirichlet boundary condition at the left inlet.

Mathematical Formulation
------------------------
The transient heat equation is solved using an Implicit Euler scheme:

.. math::
   \rho C_p \frac{T - T_n}{\Delta t} - \nabla \cdot (k \nabla T) = 0

**Unknowns:**

	* Temperature: :math:`T \in H^1(\Omega)`


Boundary Conditions
-------------------

* **At** :math:`x = 0` **(Inlet)**: Fixed cold temperature :math:`T = 0.0 °C`. An initial step is introduced to move
   on the boundary from :math:`T_{initial}` to 0.0 °C.
* **Other boundaries:** Adiabatic (natural :math:`\nabla T \cdot \mathbf{n} = 0`).


Initial Conditions
------------------

* **Temperature:** :math:`T(x, y, t=0) = 100.0` throughout the domain :math:`\Omega`.
"""

import logging
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import dolfin
import dolfin_mech
import matplotlib
import pandas

from fenicsoft import io
from fenicsoft.debug.mesh import get_mesh_object_size_stats
from fenicsoft.mesh_geometries import (
	GmshKeys,
	MeshOptions,
	RectangleGeometry,
	RectangleMarker,
	RectangleMeshGenerator,
)

project_root = str(Path(__file__).resolve().parents[3])
if project_root not in sys.path:
	sys.path.insert(0, project_root)


import demos.transient_thermic.post_process as post_process  # noqa: E402

matplotlib.use("Agg")

# MPI Setup
comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)

# --------------------------------------------------------- #
#                     Core Orchestration                    #
# --------------------------------------------------------- #


@dataclass(frozen=True)
class UserInputs:
	"""Configuration parameters for the thermal diffusion simulation."""

	project_prefix: Path = Path("./outputs")
	stem_name: str = "thermal_diffusion_2steps"
	stem_mesh_name: str = "rectangle_mesh"
	regenerate_mesh: bool = True
	length: float = 1e-4
	width: float = 1e-5
	min_char_length: float = 1e-4 / 50
	max_char_length: float = 1e-4 / 50

	initial_temperature: float = 100.0
	quadrature_degree: int = 4

	sol_tol: Any = field(default_factory=lambda: [1e-12])
	function_degree: int = 1

	steps: Sequence[Any] = field(
		default_factory=lambda: [
			{"duration": 1e-5, "dt_ini": 1e-5, "dt_min": 1e-5},
			{"duration": 1.0, "dt_ini": 0.05, "dt_min": 0.05},
		]
	)

	thermal_params: Any = field(
		default_factory=lambda: {
			"k_therm": 0.6,
			"rho_cp": 4.1e6,
		}
	)

	time_integrator_param: Any = field(
		default_factory=lambda: {
			"n_iter_for_accel": 4,
			"n_iter_for_decel": 16,
			"accel_coeff": 2,
			"decel_coeff": 2,
		}
	)

	n_iter_max: int = 32

	temperature_family: str = "CG"
	temperature_name: str = "temperature"


def main(user_inputs: UserInputs = UserInputs()) -> bool:
	"""Orchestrates the thermal FEM simulation and post-processing."""
	simulation_paths = io.configure_environment(user_inputs.project_prefix, user_inputs.stem_name)
	mesh_file_path = simulation_paths.mesh_folder / f"{user_inputs.stem_mesh_name}.msh"

	geometry_config = RectangleGeometry(length=user_inputs.length, width=user_inputs.width)

	if not mesh_file_path.exists() or user_inputs.regenerate_mesh:
		msh_file = None
		if rank == 0:
			if simulation_paths.mesh_folder.exists():
				shutil.rmtree(simulation_paths.mesh_folder)
				simulation_paths.mesh_folder.mkdir(parents=True, exist_ok=True)

			mesh_options = MeshOptions(
				min_size=user_inputs.min_char_length,
				max_size=user_inputs.max_char_length,
				generate_quads=False,
				extra_opts={GmshKeys.TERMINAL: 0, GmshKeys.OPTIMIZE_NETGEN: 1},
			)

			with RectangleMeshGenerator(geometry_config, mesh_options, simulation_paths.mesh_folder) as generator:
				msh_file = generator.generate(mesh_stem_name=user_inputs.stem_mesh_name)

			io.convert_msh_to_xdmf(msh_file, prune_z=True)
		comm.Barrier()
		msh_file = comm.bcast(msh_file, root=0)

	xdmf_base_path = Path(simulation_paths.mesh_folder / user_inputs.stem_mesh_name)
	mesh, domains_mf, boundaries_mf, points_mf = io.mesh.load_mesh_data(xdmf_base_path)

	get_mesh_object_size_stats(mesh)

	begin_t_fem = time.time()

	# Initialization and Assembly
	problem = initialise_problem(mesh, domains_mf, boundaries_mf, points_mf, user_inputs)
	problem = set_boundary_dirichlet(problem, boundaries_mf, user_inputs)
	problem = set_weak_form(problem, user_inputs)
	problem = set_qois(problem, geometry_config)

	# Solve
	success = solve_problem(
		problem, simulation_paths.results_base_name, simulation_paths.outputs_base_name, user_inputs
	)

	if rank == 0:
		logging.getLogger(__name__).info(f"FEM completed in {time.time() - begin_t_fem:.2f}s.")

	if success:
		post_processing(simulation_paths.results_base_name, simulation_paths.images_folder)

	return success


# --------------------------------------------------------- #
#                     Mesh & Problem Setup                  #
# --------------------------------------------------------- #


def initialise_problem(
	mesh: dolfin.Mesh,
	domains_mf: dolfin.MeshFunction,
	boundaries_mf: dolfin.MeshFunction,
	points_mf: dolfin.MeshFunction,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	"""Construct the thermal problem object and temporal sequence."""
	problem = dolfin_mech.problems.Problem()
	problem.set_mesh(mesh, define_facet_normals=True)
	problem.set_measures(domains=domains_mf, boundaries=boundaries_mf, points=points_mf)
	problem.set_quadrature_degree(quadrature_degree=user_inputs.quadrature_degree)

	problem.temp_subsol = problem.add_scalar_subsol(
		name=user_inputs.temperature_name,
		family=user_inputs.temperature_family,
		degree=user_inputs.function_degree,
		init_val=user_inputs.initial_temperature,
	)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	for element in user_inputs.steps:
		problem.add_step(Deltat=element["duration"], dt_ini=element["dt_ini"], dt_min=element["dt_min"])

	return problem


def set_boundary_dirichlet(
	problem: dolfin_mech.problems.Problem, boundaries_mf: dolfin.MeshFunction, user_inputs: UserInputs
) -> dolfin_mech.problems.Problem:
	"""Apply two-phase Dirichlet BCs: instantaneous drop followed by fixed value."""
	# Step 0: Ramp from T_initial to 0.0
	problem.add_constraint(
		V=problem.temp_subsol.fs,
		sub_domains=boundaries_mf,
		sub_domain_id=RectangleMarker.LEFT,
		val_ini=user_inputs.initial_temperature,
		val_fin=0.0,
		k_step=0,
	)
	# Step 1: Maintain at 0.0
	problem.add_constraint(
		V=problem.temp_subsol.fs,
		sub_domains=boundaries_mf,
		sub_domain_id=RectangleMarker.LEFT,
		val=0.0,
		k_step=1,
	)
	return problem


class OperatorThermalDiffusion(dolfin_mech.operators.Operator):
	r"""Define the governing variational statement for transient thermal diffusion.

	This operator implements the weak form of the heat equation using a
	First-Order Implicit Euler temporal discretization. It balances the
	rate of internal energy change (storage) with heat conduction (Fourier's Law).

	**Mathematical Formulation:**
	The residual form :math:`\mathcal{R}_T` is defined as:

	.. math::
	   \mathcal{R}_T = \int_{\Omega} \left( \rho C_p \frac{T - T_n}{\Delta t} v
	   + k \nabla T \cdot \nabla v \right) d\Omega = 0

	where:
	    * :math:`T` is the temperature at the current time step.
	    * :math:`T_n` is the temperature at the previous time step.
	    * :math:`v` is the scalar test function.
	    * :math:`\Delta t` is the time increment.
	"""

	def __init__(self, problem: dolfin_mech.problems.Problem, k: float, rho_cp: float):
		r"""Initialize the thermal diffusion operator.

		Args:
		    problem (dolfin_mech.problems.Problem): The mechanics problem container holding
		        the temperature sub-solution and measures.
		    k (float): Thermal conductivity of the medium (:math:`W \cdot m^{-1} \cdot K^{-1}`).
		    rho_cp (float): Volumetric heat capacity (:math:`\rho \cdot C_p`, in :math:`J \cdot m^{-3} \cdot K^{-1}`).

		"""
		super().__init__()
		temp = problem.temp_subsol.subfunc
		temp_n = problem.temp_subsol.func_old
		v = problem.temp_subsol.dsubtest
		self.measure = problem.dV
		self.tv_dt = dolfin_mech.core.TimeVaryingConstant(1.0)
		dt = self.tv_dt.val

		self.res_form = (
			rho_cp * (temp - temp_n) / dt * v * self.measure
			+ k * dolfin.dot(dolfin.grad(temp), dolfin.grad(v)) * self.measure
		)

	def set_dt(self, dt: float):
		r"""Update the time step value in the weak form.

		This method is called by the dolfin_mech TimeIntegrator at each increment
		to ensure the temporal term remains accurate during adaptive stepping.

		Args:
		    dt (float): The current time increment :math:`\Delta t`.

		"""
		self.tv_dt.set_value(dt)


def set_weak_form(problem: dolfin_mech.problems.Problem, user_inputs: UserInputs) -> dolfin_mech.problems.Problem:
	"""Define and register the thermal operator for all simulation steps."""
	op_therm = OperatorThermalDiffusion(
		problem, user_inputs.thermal_params["k_therm"], user_inputs.thermal_params["rho_cp"]
	)

	for index_step in range(len(problem.steps)):
		problem.add_operator(operator=op_therm, k_step=index_step)
	return problem


def set_qois(problem: dolfin_mech.problems.Problem, geometry_config: RectangleGeometry) -> dolfin_mech.problems.Problem:
	"""Define monitoring probes at key domain locations."""
	pts = {
		"temp_right": [geometry_config.length, geometry_config.width / 2],
		"temp_middle": [geometry_config.length / 2, geometry_config.width / 2],
		"temp_left": [0.0, geometry_config.width / 2],
	}

	for name, coord in pts.items():
		problem.add_qoi(
			name=name,
			expr=problem.temp_subsol.subfunc,
			point=coord,
			update_type="direct",
		)
	return problem


def solve_problem(
	problem: dolfin_mech.problems.Problem, results_base_name: Path, outputs_base_name: Path, user_inputs: UserInputs
) -> bool:
	"""Execute the temporal integration with adaptive time-stepping."""
	solver = dolfin_mech.core.NonlinearSolver(
		problem=problem,
		parameters={
			"sol_tol": user_inputs.sol_tol,
			"n_iter_max": user_inputs.n_iter_max,
		},
		relax_type="constant",
	)

	integrator = dolfin_mech.core.TimeIntegrator(
		problem=problem,
		solver=solver,
		parameters=user_inputs.time_integrator_param,
		print_out=str(outputs_base_name),  # type: ignore
		print_sta=str(outputs_base_name),  # type: ignore
		write_qois=str(results_base_name) + "-qois",  # type: ignore
		write_sol=str(results_base_name),  # type: ignore
	)

	success = integrator.integrate()
	integrator.close()
	comm.Barrier()
	return success


def post_processing(results_base_name: Path, images_folder: Path) -> None:
	"""Analyze results and generate time-series plots."""
	dat_file = str(results_base_name) + "-qois.dat"
	if rank == 0:
		if Path(dat_file).exists():
			df = pandas.read_csv(
				dat_file, sep=r"\s+", skiprows=1, names=["t", "temp_right", "temp_middle", "temp_left"]
			)
			for loc in ["right", "middle", "left"]:
				post_process.plot_data(
					df[f"temp_{loc}"].values,  # type: ignore
					df["t"].values,  # type: ignore
					(f"Temperature {loc} (°C)", "time (s)"),
					str(images_folder / f"temp_{loc}.png"),
				)
		else:
			logging.getLogger(__name__).error(f"QoI file not found: {dat_file}")


if __name__ == "__main__":
	io.configure_logging(rank)
	main()
