r"""A rosaly_hydrogels demo about finding the mechanical properties of a cornea.

Refer to the `README.md` file for instructions/general information.

Material Law used: Holzapfel-Gasser-Ogden

Material gradient type: Constant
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

	# Big number so that the term in kappa is always non negligible compared to the term in k1
	param_ratio = 1e3

	k_1_bot = dolfin.Constant(material_parameters["k_1_bot"])
	k_1_top = dolfin.Constant(material_parameters["k_1_top"])
	k_2 = dolfin.Constant(material_parameters["k_2"])
	kappa = dolfin.Constant(param_ratio * (k_1_bot + k_1_top) / 2)

	k_1 = k_1_bot + (k_1_top - k_1_bot) * ((dolfin.exp(3 * gradient) - 1) / (dolfin.exp(3) - 1))

	k_1_func = dolfin.project(k_1, gradient_fs)
	k_1_func.set_allow_extrapolation(True)

	iso_params = rosaly_hydrogels.materials.exponential.IsotropicExponentialParameters(k1=k_1_func, k2=k_2)
	mat_iso = rosaly_hydrogels.materials.exponential.IsotropicExponential(
		kinematics=problem.kinematics, parameters=iso_params, name="cornea_matrix"
	)

	vol_params = rosaly_hydrogels.materials.volumetric.VolumetricPenaltyParameters(kappa=kappa)
	mat_vol = rosaly_hydrogels.materials.volumetric.QuadraticVolumetricPenalty(
		kinematics=problem.kinematics, parameters=vol_params, name="volumetric_penalty"
	)

	cornea_hgo_material = mat_iso + mat_vol

	problem.add_operator(
		rosaly_hydrogels.operators.hyper_elasticity.pk1.HyperElasticity(
			disp=problem.displacement_subsol.subfunc,
			disp_test=problem.displacement_subsol.dsubtest,
			material=cornea_hgo_material,
			measure=problem.dV,
		)
	)

	problem.add_foi(
		expr=(problem.kinematics.IC_bar - 3),
		fs=problem.sfoi_fs,
		name="IC_bar",
	)

	problem.add_foi(
		expr=k_1,
		fs=gradient_fs,
		name="k_1Gradient",
	)

	return problem


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("output_prefix", help="Which folder you want the simulation outputs to be")
	args = parser.parse_args()

	run_optimization(
		UserInputs(
			outputs_prefix=Path(args.output_prefix),
			material_parameters=[
				MaterialParameter(name="k_1_bot", initial_guess=1.5, bounds=(0, None)),
				MaterialParameter(name="k_1_top", initial_guess=2.5, bounds=(0, None)),
				MaterialParameter(name="k_2", initial_guess=1.0e3, bounds=(0, None)),
			],
			problem_constructor=initialize_problem,
			# experimental_data_path=Path("../resources/apex_pressure_JMA.csv"),
		)
	)
