r"""Cornea inflation test: identify the Saint Venant--Kirchhoff parameters (constant through the thickness).

Problem (figure), data and optimisation loop: ``src``, ``README.md``.
Identified parameters: :math:`\mu`.

.. math::
	\Psi = \frac{\lambda}{2} \operatorname{tr}(\mathbf E)^2 + \mu \operatorname{tr}(\mathbf E^2), \qquad
	\lambda = 100\,\mu

Near-incompressible (:math:`\lambda \propto \mu`): only :math:`\mu` (not :math:`\lambda`) is identified.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict

import dolfin

import fenicsoft

# Reconfigure for importing

project_root = str(Path(__file__).resolve().parents[4])
if project_root not in sys.path:
	sys.path.insert(0, project_root)

# Local files

from demos.applications.push_cornea.src.problem import initialize_default_problem  # noqa: E402
from demos.applications.push_cornea.src.run import run_optimization  # noqa: E402
from demos.applications.push_cornea.src.user_inputs import MaterialParameter, UserInputs  # noqa: E402


def initialize_problem(material_parameters: Dict[str, float], xdmf_base_filepath: Path, user_inputs: UserInputs):
	r"""Default problem + ``HyperElasticity`` with the SVK law, constant profile (module docstring).

	Args:
	    material_parameters: Current values (``mu``).
	    xdmf_base_filepath: Base path of the mesh files.
	    user_inputs: Inputs.

	Returns:
	    The problem.
	"""
	problem = initialize_default_problem(material_parameters, xdmf_base_filepath, user_inputs)

	param_ratio = 100
	mu = dolfin.Constant(material_parameters["mu"])
	lmbda = dolfin.Constant(param_ratio * mu)

	kirchhoff_params = fenicsoft.materials.iso.kirchhoff.Parameters(
		lame_lambda=lmbda,
		lame_mu=mu,
	)
	kirchhoff_material = fenicsoft.materials.iso.kirchhoff.Constitutive(
		kinematics=problem.kinematics, parameters=kirchhoff_params, name="kirchoff"
	)

	problem.add_operator(
		fenicsoft.operators.hyper_elasticity.pk1.HyperElasticity(
			disp=problem.displacement_subsol.subfunc,
			disp_test=problem.displacement_subsol.dsubtest,
			material=kirchhoff_material,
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
				MaterialParameter(name="mu", initial_guess=2.00, bounds=(0, None)),
			],
			problem_constructor=initialize_problem,
			# experimental_data_path=Path("../resources/apex_pressure_JMA.csv"),
		)
	)
	fenicsoft.io.exit_now(0)
