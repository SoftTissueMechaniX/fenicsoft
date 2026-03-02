"""A rosaly_hydrogels demo about finding the mechanical properties of a cornea."""

# %% -------------------------------- #
#         Importing libraries         #
# ----------------------------------- #

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import dolfin_mech
import numpy
import pandas
import scipy

# File modules
from parse import load_experimental_data, load_simulation_data
from post_processing import plot_results

import rosaly_hydrogels
from rosaly_hydrogels.io import SimulationPaths, convert_msh_to_xdmf, load_mesh_data
from rosaly_hydrogels.mesh_geometries import (
	Bicone,
	CorneaGeometry,
	CorneaMarker,
	CorneaMeshGenerator,
	GmshKeys,
	MeshOptions,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True, frozen=True)
class UserInputs:
	"""Configuration parameters for the cornea simulation.

	This class centralizes all geometric, material, and numerical settings.
	It uses a frozen dataclass to ensure parameters remain constant throughout
	the simulation execution.

	Attributes:
		outputs_prefix (Path): Base folder for all output files.
		stem_name (str): Base filename for output files.
		stem_mesh_name (str): Base name for the generated mesh files.
		geometry (CorneaGeometry): Geometry values for the cornea.
		mesh_options (MeshOptions): Mesh generation options.
		displacement_degree (int): Polynomial degree for the displacement field.
		nb_steps (int): Number of substeps the simulation takes each time (to reach the target pressure).
		pressure_final (float): Target pressure.
		initial_guess_e (float): Initial guess for the Young's modulus of the material
		initial_guess_nu (float): Initial guess for the Poisson
	"""

	outputs_prefix: Path = Path("./outputs")
	stem_name: str = "push_cornea"
	stem_mesh_name: str = "cornea_mesh"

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
			},
		)
	)

	displacement_degree: int = 2
	nb_steps: int = 15
	pressure_final: float = 1.5e-2

	initial_guess_e: float = 2.2
	initial_guess_nu: float = 0.49

	optimize_bounds_e: Optional[Tuple[Optional[float], Optional[float]]] = (0, None)
	optimize_bounds_nu: Optional[Tuple[Optional[float], Optional[float]]] = (0, 0.49)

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

	optimize_parameters: Dict[str, int] = field(
		default_factory=lambda: {
			"maxiter": 3,
		}
	)

	plot_results: bool = True


# %% -------------------------------- #
#         Setting up the mesh         #
# ----------------------------------- #


def generate_mesh(geometry: CorneaGeometry, options: MeshOptions, mesh_folder: Path, mesh_stem_name: str) -> Path:
	"""Helper function to generate the cornea mesh.

	The mesh is exported and converted into xdmf format.

	Args:
		geometry (CorneaGeometry): The cornea geometry.
		options (MeshOptions): Generation options for gmsh.
		mesh_folder (Path): Path of the folder in which the generated mesh will be contained.
		mesh_stem_name (str): filename of the exported mesh file (will be contained in `mesh_folder`).

	Returns: The base path to the generated xdmf files.
	"""
	with CorneaMeshGenerator(geometry, options, mesh_folder) as generator:
		msh_file = generator.generate(mesh_stem_name)

	convert_msh_to_xdmf(msh_file)

	return mesh_folder / mesh_stem_name


# %% -------------------------------- #
#       Initialize the problem        #
# ----------------------------------- #


def initialize_problem(
	e: float, nu: float, xdmf_base_filepath: Path, user_inputs: UserInputs
) -> dolfin_mech.problems.Problem:
	"""Helper function to initialize the problem.

	Handles:
		Problem initialization
		Matertial law/properties
		Steps
		Boundary conditions
		Operators (external pressure)
		Qualities of interests (QOI)


	Args:
		e (float): Young's modulus of the material.
		nu (float): Poisson's ratio of the material.
		xdmf_base_filepath (Path): path to the mesh files.
		user_inputs (UserInputs): Simulation configuration.

	Returns: The created problem.
	"""
	mesh, domains, boundaries, points = load_mesh_data(xdmf_base_filepath)

	problem = dolfin_mech.problems.Hyperelasticity(
		w_incompressibility=False,
		mesh=mesh,
		domains_mf=domains,
		boundaries_mf=boundaries,
		points_mf=points,
		displacement_degree=user_inputs.displacement_degree,
		# Will change this once the new elastic operator has been created
		elastic_behavior={
			"model": "SaintVenantKirchhoff",
			"parameters": {
				"E": e,
				"nu": nu,
			},
		},
		define_facet_normals=True,
	)

	step = problem.add_step(
		Deltat=user_inputs.nb_steps,
		dt_ini=1.0,
	)

	problem.add_constraint(
		V=problem.displacement_subsol.fs,
		sub_domains=boundaries,
		sub_domain_id=CorneaMarker.WALL,
		val=[0.0, 0.0, 0.0],
	)

	pressure_operator = problem.add_surface_pressure_loading_operator(
		measure=problem.dS(int(CorneaMarker.BOTTOM)),
		P_ini=0.0,
		P_fin=user_inputs.pressure_final,
		k_step=step,
	)

	problem.displacement_subsol.subfunc.set_allow_extrapolation(True)

	problem.add_qoi(
		name="apex_displacement",
		expr=problem.displacement_subsol.subfunc[2],
		point=[0, 0, user_inputs.geometry.spacing],
		update_type="direct",
	)

	problem.add_qoi(
		name="internal_pressure",
		expr=pressure_operator.tv_P.val,
		update_type="direct",
	)

	return problem


# %% -------------------------------- #
#         Running the problem         #
# ----------------------------------- #


def run_problem(
	problem: dolfin_mech.problems.Problem,
	user_inputs: UserInputs,
	results_base_file_path: Path,
	output_base_file_path: Path,
) -> bool:
	"""Helper function to run the given problem.

	Handles the initialization/configuration of the integrator and solver.

	Args:
		problem (dolfin_mech.Problem): Problem to be solved.
		user_inputs (UserInputs): Simulation configuration.
		results_base_file_path (Path): General path to the result files.
		output_base_file_path (Path): General path to the output files (log).

	Returns: Whether the integrator succeeded or not.
	"""
	integrator = dolfin_mech.core.TimeIntegrator(
		problem=problem,
		solver=dolfin_mech.core.NonlinearSolver(
			problem=problem,
			parameters=user_inputs.solver_parameters,
		),
		parameters=user_inputs.integrator_parameters,
		print_sta=str(output_base_file_path),  # type:ignore
		write_qois=str(results_base_file_path),  # type:ignore
		write_sol=str(results_base_file_path),  # type:ignore
	)

	return integrator.integrate()


def compute_error_from_interpolated_data(test: pandas.DataFrame, ref: pandas.DataFrame) -> float:
	r"""Helper function to compute the error between two data sets.

	Linearly interpolates when the two points are not on the same pressure.

	.. math::
		E = \\sqrt{ \\sum_i (D_test (P_{ref, i} - D_ref (P_{ref, i})))^2}


	Args:
		test (Dict[str, List[float]]): data to compare
		ref (Dict[str, List[float]]): data to be compared to

	Returns: The computed error.
	"""
	res = 0

	ref_pressure = ref["internal_pressure"]
	ref_displacement = ref["apex_displacement"]

	assert len(ref_pressure) == len(ref_displacement)

	size = len(ref_pressure)

	for pressure, displacement in zip(test["internal_pressure"], test["apex_displacement"]):
		i = 0
		while i < size:
			if pressure < ref_pressure[i]:
				break
			i += 1

		if i == 0 or i == size:
			continue

		ref_p_lo = ref_pressure[i - 1]
		ref_p_hi = ref_pressure[i]

		ref_d_lo = ref_displacement[i - 1]
		ref_d_hi = ref_displacement[i]

		h = (pressure - ref_p_lo) / (ref_p_hi - ref_p_lo)

		interp_displacement = (1 - h) * ref_d_lo + h * ref_d_hi

		res += (displacement - interp_displacement) ** 2

	return numpy.sqrt(res)


# %% -------------------------------- #
#          Testing function           #
# ----------------------------------- #


def run_test_push_cornea(
	# Problem Variables
	data_args: Tuple[float, float],
	# Problem constants
	user_inputs: UserInputs,
	simulation_paths: SimulationPaths,
	xdmf_base_file_path: Path,
	experimental_data: pandas.DataFrame,
) -> float:
	"""Function ran using `scipy.optimize.minimize` to find the appropriate `data_args`.

	Handles everything from initialising the problem, solver, integrator, and error computation.


	Args:
		data_args (Tuple[float, float]): The material parameters (E, nu) being optimized.
		user_inputs (UserInputs): Configuration dataclass containing geometric,
			material, and solver parameters.
		simulation_paths (SimulationPaths): Container for output directories and
			filename prefixes.
		xdmf_base_file_path (Path): Path to the XDMF mesh files used for the
			finite element analysis.
		experimental_data (Dict[str, List[float]]): Experimental data to compare
			the simulation results against for error minimization.

	Returns:
		float: The computed error norm (L2) between the experimental data
			and the simulation result.
	"""
	e = data_args[0]
	nu = data_args[1]

	results_filename = Path(f"{simulation_paths.results_base_name}_E_{e}_nu_{nu}")
	out_filename = Path(f"{simulation_paths.outputs_base_name}_E_{e}_nu_{nu}")

	logger.log(logging.INFO, str(data_args))

	assert run_problem(
		initialize_problem(
			e,
			nu,
			xdmf_base_file_path,
			user_inputs,
		),
		user_inputs,
		results_filename,
		out_filename,
	), "Integrator failed! Aborting!"

	simulation_data = load_simulation_data(Path(f"{results_filename}.dat"))

	error = compute_error_from_interpolated_data(simulation_data, experimental_data)
	logger.log(logging.INFO, "The error is: " + str(error))

	if user_inputs.plot_results:
		plot_results(simulation_data, experimental_data, Path(f"{simulation_paths.images_folder}.png"))

	return error


# %% -------------------------------- #
#              Main code              #
# ----------------------------------- #


def main(user_inputs: UserInputs):
	"""Main function of the program.

	Args:
		user_inputs (UserInputs): Configuration for the simulation.

	Returns: The optimised material parameters
	"""
	simulation_paths = rosaly_hydrogels.io.configure_environment(user_inputs.outputs_prefix, user_inputs.stem_name)

	xdmf_base_file_path = generate_mesh(
		user_inputs.geometry, user_inputs.mesh_options, simulation_paths.mesh_folder, user_inputs.stem_mesh_name
	)

	experimental_data = load_experimental_data(Path("images/apex_vs_pressure_2.csv"))

	res = scipy.optimize.minimize(
		run_test_push_cornea,
		[user_inputs.initial_guess_e, user_inputs.initial_guess_nu],
		args=(
			user_inputs,
			simulation_paths,
			xdmf_base_file_path,
			experimental_data,
		),
		bounds=[user_inputs.optimize_bounds_e, user_inputs.optimize_bounds_nu],
		options=user_inputs.optimize_parameters,
	)

	return res


if __name__ == "__main__":
	res = main(UserInputs())
