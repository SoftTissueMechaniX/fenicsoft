r"""Simulation and optimisation loop of the push-cornea demo."""

import logging

# Local Files
import sys
from pathlib import Path
from typing import List

import dolfin_mech
from dolfin_mech.problems import Problem
from pandas import DataFrame
from scipy.optimize import minimize

import fenicsoft
from demos.applications.push_cornea.src.user_inputs import UserInputs
from fenicsoft.io import SimulationPaths

project_root = str(Path(__file__).resolve().parents[4])
if project_root not in sys.path:
	sys.path.insert(0, project_root)

from demos.applications.push_cornea.src.post_processing import plot_status, plot_results, write_status  # isort: skip # noqa: E402
from demos.applications.push_cornea.src.parse import load_simulation_data, load_experimental_data  # isort: skip # noqa: E402
from demos.applications.push_cornea.src.error import compute_error_from_interpolated_data  # isort: skip # noqa: E402
from demos.applications.push_cornea.src.mesh import generate_mesh  # noqa: E402

logger = logging.getLogger(__name__)


def run_problem(
	problem: Problem,
	user_inputs: UserInputs,
	simulation_paths: SimulationPaths,
) -> bool:
	r"""Solve the problem with Newton and the adaptive time integrator.

	Args:
	    problem: Problem.
	    user_inputs: Inputs (solver and integrator parameters).
	    simulation_paths: Output paths.

	Returns:
	    True if the integration completed.
	"""
	integrator = dolfin_mech.core.TimeIntegrator(
		problem=problem,
		solver=dolfin_mech.core.NonlinearSolver(
			problem=problem,
			parameters=user_inputs.solver_parameters,
		),
		parameters=user_inputs.integrator_parameters,
		print_sta=str(simulation_paths.outputs_base_name),  # type:ignore
		write_qois=str(simulation_paths.results_base_name),  # type:ignore
		write_sol=str(simulation_paths.results_base_name),  # type:ignore
	)

	try:
		return integrator.integrate()
	finally:
		integrator.close()  # release the files: they are rewritten at every optimiser evaluation


def run_test_push_cornea(
	material_parameters: List[float],
	error_history: List[float],
	user_inputs: UserInputs,
	simulation_paths: SimulationPaths,
	xdmf_base_file_path: Path,
	experimental_data: DataFrame,
	plot_result: bool,
) -> float:
	r"""Objective of :func:`scipy.optimize.minimize`: simulate with the given parameters and return the error.

	Error :math:`E` of :func:`~demos.applications.push_cornea.src.error.compute_error_from_interpolated_data`, or
	1000 if the solve fails. Appends to the histories and, if ``write_status``, to ``status.txt``.

	Args:
	    material_parameters: Values, in the order of ``user_inputs.material_parameters``.
	    error_history: Error history (appended).
	    user_inputs: Inputs.
	    simulation_paths: Output paths.
	    xdmf_base_file_path: Base path of the mesh files.
	    experimental_data: Experimental data.
	    plot_result: Plot the status and the results.

	Returns:
	    :math:`E`.
	"""
	reconstructed_vars = dict(zip((var.name for var in user_inputs.material_parameters), material_parameters))
	logger.log(logging.INFO, f"Running simulation with arguments: {reconstructed_vars}")

	success = run_problem(
		user_inputs.problem_constructor(
			reconstructed_vars,
			xdmf_base_file_path,
			user_inputs,
		),
		user_inputs,
		simulation_paths,
	)

	if success:
		simulation_data = load_simulation_data(Path(f"{simulation_paths.results_base_name}.dat"))

		error = compute_error_from_interpolated_data(simulation_data, experimental_data)

		if plot_result:
			plot_status(
				user_inputs.material_parameters,
				error_history,
				simulation_paths.images_folder / "status.png",
			)

			plot_results(
				simulation_data,
				experimental_data,
				simulation_paths.images_folder / "results.png",
			)

	else:
		error = 1000.0
		logger.log(logging.INFO, "Failed to converge! Setting the error to a high value.")

		if plot_result:
			logger.log(logging.INFO, "Failed to converge! Did not plot results.")

	for var, val in zip(user_inputs.material_parameters, material_parameters):
		var.history.append(val)

	logger.log(logging.INFO, f"The error is: {error}")
	error_history.append(error)

	if user_inputs.write_status:
		write_status(reconstructed_vars, error, simulation_paths.results_folder / "status.txt")

	return error


def run_optimization(user_inputs: UserInputs) -> None:
	r"""Run the demo: mesh, data, optimisation (if ``optimize``), final run with plots.

	Args:
	    user_inputs: Inputs.
	"""
	simulation_paths = fenicsoft.io.configure_environment(user_inputs.outputs_prefix, user_inputs.stem_name)

	xdmf_base_file_path = generate_mesh(
		user_inputs.geometry, user_inputs.mesh_options, simulation_paths.mesh_folder, user_inputs.stem_mesh_name
	)

	experimental_data = load_experimental_data(user_inputs.experimental_data_path)

	error_history = []

	if user_inputs.optimize:
		res = minimize(
			run_test_push_cornea,
			[var.initial_guess for var in user_inputs.material_parameters],
			args=(
				error_history,
				user_inputs,
				simulation_paths,
				xdmf_base_file_path,
				experimental_data,
				False,
			),
			bounds=[var.bounds for var in user_inputs.material_parameters],
			options=user_inputs.optimize_parameters,
		)

		# Optimum found by the optimiser (the last history entry is only the last evaluated point)
		final_parameters = [float(x) for x in res.x]

		logger.log(logging.INFO, f"Optimiser Converged! The result found is {res}")

	else:
		final_parameters = [var.initial_guess for var in user_inputs.material_parameters]

	run_test_push_cornea(
		material_parameters=final_parameters,
		error_history=error_history,
		user_inputs=user_inputs,
		simulation_paths=simulation_paths,
		xdmf_base_file_path=xdmf_base_file_path,
		experimental_data=experimental_data,
		plot_result=True,
	)

	return
