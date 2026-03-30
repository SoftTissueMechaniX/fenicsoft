r"""A rosaly_hydrogels demo about finding the mechanical properties of a cornea.

Refer to the `README.md` file for instructions/general information.

Material Law used: Saint Venant-Kirchhoff

Material gradient type: Exponential (caracteristic length of 3).
"""

import argparse
import sys
from pathlib import Path
from typing import Dict

import dolfin

import rosaly_hydrogels

# Reconfigure for importing

parent_dir = str(Path(__file__).resolve().parent.parent / "src")
if parent_dir not in sys.path:
	sys.path.append(parent_dir)
# Local files

from gradient import compute_gradient  # noqa: E402
from problem import initialize_default_problem  # pyright: ignore[reportMissingImports] # noqa: E402
from run import run_optimization  # pyright: ignore[reportMissingImports] # noqa: E402
from user_inputs import MaterialParameter, UserInputs  # pyright: ignore[reportMissingImports] # noqa: E402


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

	gradient = compute_gradient(xdmf_base_filepath, user_inputs)
	gradient_fs = gradient.function_space()

	param_ratio = 100
	mu_bot = dolfin.Constant(material_parameters["mu_bot"])
	mu_top = dolfin.Constant(material_parameters["mu_top"])

	mu = mu_bot + (mu_top - mu_bot) * ((dolfin.exp(3 * gradient) - 1) / (dolfin.exp(3) - 1))
	lmbda = param_ratio * mu

	mu_func = dolfin.project(mu, gradient_fs)
	lambda_func = dolfin.project(lmbda, gradient_fs)

	# Dolfin crashes if this is not set
	mu_func.set_allow_extrapolation(True)
	lambda_func.set_allow_extrapolation(True)

	kirchhoff_params = rosaly_hydrogels.materials.iso.kirchhoff.Parameters(
		lame_lambda=lambda_func,
		lame_mu=mu_func,
	)
	kirchhoff_material = rosaly_hydrogels.materials.iso.kirchhoff.Constitutive(
		kinematics=problem.kinematics, parameters=kirchhoff_params, name="kirchoff"
	)

	problem.add_operator(
		rosaly_hydrogels.operators.hyper_elasticity.pk1.HyperElasticity(
			disp=problem.displacement_subsol.subfunc,
			disp_test=problem.displacement_subsol.dsubtest,
			material=kirchhoff_material,
			measure=problem.dV,
		)
	)

	problem.add_foi(
		expr=mu,
		fs=gradient_fs,
		name="MuGradient",
	)

	problem.add_foi(
		expr=lmbda,
		fs=gradient_fs,
		name="LambdaGradient",
	)

	return problem


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("output_prefix", help="Which folder you want the simulation outputs to be")
	args = parser.parse_args()

	run_optimization(
		UserInputs(
			optimize=False,
			outputs_prefix=Path(args.output_prefix),
			material_parameters=[
				MaterialParameter(name="mu_bot", initial_guess=1.790 * 0.9, bounds=(0, None)),
				MaterialParameter(name="mu_top", initial_guess=2.603 * 1.1, bounds=(0, None)),
			],
			problem_constructor=initialize_problem,
			# experimental_data_path=Path("../resources/apex_pressure_JMA.csv"),
		)
	)
