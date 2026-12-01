# ----------------------------------- #
# Author:          Thomas Lavigne       #
# Affiliation:     LMS, Polytechnique   #
# Fund:            ANR ROSALY           #
# Date:            18-12-2025           #
# ----------------------------------- #

r"""Transient heat diffusion in a rectangle, with an initialising step.

Rectangle :math:`[0, L] \times [0, W]` at :math:`T_0 = 100`, cooled through its left face. Step 1
(:math:`10^{-5}` s) ramps the left temperature from :math:`T_0` to 0; step 2 is the diffusion.

.. image:: /_static/resources/transient_thermic_bcs.svg
	:alt: Rectangle at T0, left face held at T = 0, other faces adiabatic
	:width: 100%
	:align: center

Backward Euler:

.. math::
	R_T = \int_{\Omega} \rho C_p \frac{T - T^n}{\Delta t}\,\delta T + k \nabla T \cdot \nabla \delta T \,\mathrm dV = 0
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

from fenicsoft import integration, io, operators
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
	r"""Inputs of the demo (SI units, :math:`T` in :math:`^\circ\mathrm C`)."""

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

	steps: Sequence[integration.Step] = field(
		default_factory=lambda: [
			integration.Step(duration=1e-5, init_dt=1e-5, min_dt=1e-5),
			integration.Step(duration=1.0, init_dt=0.05, min_dt=0.05),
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
	r"""Run the demo: mesh, problem, solve, post-processing (MPI-aware)."""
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
	r"""Build the :math:`T` problem and its steps."""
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

	integration.add_steps(problem, user_inputs.steps)

	return problem


def set_boundary_dirichlet(
	problem: dolfin_mech.problems.Problem, boundaries_mf: dolfin.MeshFunction, user_inputs: UserInputs
) -> dolfin_mech.problems.Problem:
	r"""Apply :math:`T` on LEFT: ramp :math:`T_0 \to 0` in step 1, then 0."""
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


def set_weak_form(problem: dolfin_mech.problems.Problem, user_inputs: UserInputs) -> dolfin_mech.problems.Problem:
	r"""Register :math:`R_T` at every step: storage (``ChangeRate``) + conduction (``DarcyGradient``).

	.. math::
		R_T = \underbrace{\rho C_p \int_{\Omega} \frac{T - T^n}{\Delta t}\,\delta T \,\mathrm dV}_{\texttt{ChangeRate}}
		+ \underbrace{\int_{\Omega} \nabla\delta T \cdot (k\mathbf I)\, \nabla T \,\mathrm dV}_{\texttt{DarcyGradient}}

	Args:
	    problem: Problem holding the temperature subsol.
	    user_inputs: Inputs (:math:`k`, :math:`\rho C_p`).

	Returns:
	    The problem.
	"""
	temperature = problem.temp_subsol
	k_therm = user_inputs.thermal_params["k_therm"]  # W/m/K
	rho_cp = user_inputs.thermal_params["rho_cp"]  # J/m^3/K
	identity = dolfin.Identity(problem.mesh.geometry().dim())

	op_storage = operators.ChangeRate(
		function=temperature.subfunc,
		function_old=temperature.func_old,
		test=temperature.dsubtest,
		dx=problem.dV,
		scale_factor=rho_cp,
	)
	op_conduction = operators.DarcyGradient(
		function=temperature.subfunc,
		test=temperature.dsubtest,
		conductivity=k_therm * identity,
		dx=problem.dV,
	)

	for index_step in range(len(problem.steps)):
		problem.add_operator(operator=op_storage, k_step=index_step)
		problem.add_operator(operator=op_conduction, k_step=index_step)
	return problem


def set_qois(problem: dolfin_mech.problems.Problem, geometry_config: RectangleGeometry) -> dolfin_mech.problems.Problem:
	r"""Register the temperature probes."""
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
	r"""Solve with Newton and the adaptive time integrator."""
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
	r"""Plot the probed temperatures against time."""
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
	io.exit_now(0 if main() else 1)
