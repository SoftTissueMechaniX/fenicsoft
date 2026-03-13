r"""A rosaly_hydrogels demo about finding the mechanical properties of a cornea.

This program finds the optimal value for the material parameter :math:`k_1` and :math:`k_2` for the cornea.

It does so by minimising the error between the displacement of the apex as a function of the internal pressure
with experimental data (provided externally).

Refer to the `user_inputs` module for simulation configuration.

!!! NEEDS TO REWORK HGO MATERIAL FIRST !!!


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

	problem.add_operator(
		rosaly_hydrogels.operators.HyperElasticity(
			U=problem.displacement_subsol.subfunc,
			U_test=problem.displacement_subsol.dsubtest,
			kinematics=problem.kinematics,
			material_model="HGO",
			material_parameters={
				"k_1": dolfin.Constant(material_parameters["k_1"]),
				"k_2": dolfin.Constant(material_parameters["k_2"]),
				"kappa": dolfin.Constant(1000 * material_parameters["k_2"]),
			},
			measure=problem.dV,
		)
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
				MaterialParameter(name="k_1", initial_guess=1.0, bounds=(0, None)),
				MaterialParameter(name="k_2", initial_guess=1.0, bounds=(0, None)),
			],
			problem_constructor=initialize_problem,
		)
	)
