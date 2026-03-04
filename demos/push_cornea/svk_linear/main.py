"""A rosaly_hydrogels demo about finding the mechanical properties of a cornea.

Details:
"""

import sys
from pathlib import Path
from typing import Dict

import dolfin_mech

# Reconfigure for importing

parent_dir = str(Path(__file__).resolve().parent.parent)
if parent_dir not in sys.path:
	sys.path.append(parent_dir)

# Local files

from problem import initialize_default_problem  # noqa: E402
from run import run_optimization  # noqa: E402
from user_inputs import MaterialParameter, UserInputs  # noqa: E402


def initialize_problem(material_parameters: Dict[str, float], xdmf_base_filepath: Path, user_inputs: UserInputs):
	"""Function_initialising the problem.

	Args:
		material_parameters (Dict[str, float]): Dictionary containing the variables names and their associated values
		xdmf_base_filepath (Path): path to the mesh files.
		user_inputs (UserInputs): Simulation configuration.

	Returns:
		Problem: The created problem.
	"""
	problem = initialize_default_problem(material_parameters, xdmf_base_filepath, user_inputs)

	e = 1
	nu = 1

	problem.add_operator(
		dolfin_mech.operators.HyperElasticity(
			U=problem.displacement_subsol.subfunc,
			U_test=problem.displacement_subsol.dsubtest,
			kinematics=problem.kinematics,
			material_model="SVK",
			material_parameters={"lambda": e, "mu": nu},
			measure=problem.dV,
		)
	)

	return problem


if __name__ == "__main__":
	res = run_optimization(
		UserInputs(
			material_parameters=[
				MaterialParameter(name="lambda_min", initial_guess=10.0, bounds=(0, None)),
				MaterialParameter(name="lam", initial_guess=10.0, bounds=(0, None)),
				MaterialParameter(name="nu_min", initial_guess=0.49, bounds=(0.49, 0.499)),
				MaterialParameter(name="nu_max", initial_guess=0.49, bounds=(0.49, 0.499)),
			],
			problem_constructor=initialize_problem,
		)
	)
