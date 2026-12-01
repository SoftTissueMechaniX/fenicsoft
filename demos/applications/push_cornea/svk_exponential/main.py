r"""Cornea inflation test: identify the Saint Venant--Kirchhoff parameters (exponential through the thickness).

Problem (figure), data and optimisation loop: ``src``, ``README.md``.
Identified parameters: :math:`\mu_{bot}, \mu_{top}`.
Runs with ``optimize=False``: one simulation at the initial guess.

.. math::
	\Psi = \frac{\lambda}{2} \operatorname{tr}(\mathbf E)^2 + \mu \operatorname{tr}(\mathbf E^2), \qquad
	\lambda = 100\,\mu

Near-incompressible (:math:`\lambda \propto \mu`): only :math:`\mu` (not :math:`\lambda`) is identified.

Through-thickness profile with :math:`g` of :func:`~demos.applications.push_cornea.src.gradient.compute_gradient`
(:math:`g = 0` bottom, 1 top), projected on the space of :math:`g`:

.. math::
	\mu = \mu_{bot} + (\mu_{top} - \mu_{bot})\, \frac{e^{3 g} - 1}{e^3 - 1}, \qquad \lambda = 100\,\mu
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

from demos.applications.push_cornea.src.gradient import compute_gradient  # noqa: E402
from demos.applications.push_cornea.src.problem import initialize_default_problem  # noqa: E402
from demos.applications.push_cornea.src.run import run_optimization  # noqa: E402
from demos.applications.push_cornea.src.user_inputs import MaterialParameter, UserInputs  # noqa: E402


def initialize_problem(material_parameters: Dict[str, float], xdmf_base_filepath: Path, user_inputs: UserInputs):
	r"""Default problem + ``HyperElasticity`` with the SVK law, exponential profile (module docstring).

	Extra FOIs: ``MuGradient``, ``LambdaGradient``.

	Args:
	    material_parameters: Current values (``mu_bot``, ``mu_top``).
	    xdmf_base_filepath: Base path of the mesh files.
	    user_inputs: Inputs.

	Returns:
	    The problem.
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

	kirchhoff_params = fenicsoft.materials.iso.kirchhoff.Parameters(
		lame_lambda=lambda_func,
		lame_mu=mu_func,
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
	fenicsoft.io.exit_now(0)
