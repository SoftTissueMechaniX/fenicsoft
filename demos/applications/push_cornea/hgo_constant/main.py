r"""Cornea inflation test: identify the HGO-type parameters (constant through the thickness).

Problem (figure), data and optimisation loop: ``src``, ``README.md``.
Identified parameters: :math:`k_1, k_2`.
Runs with ``optimize=False``: one simulation at the initial guess.

HGO-type isotropic matrix (no fibre term) with a volumetric penalty:

.. math::
	\Psi = \frac{k_1}{2 k_2} \left(e^{k_2 (\bar I_C - 3)} - 1\right) + \frac{\kappa}{2} (J - 1)^2, \qquad
	\kappa = 10^3\, k_1

The large :math:`\kappa / k_1` keeps the volumetric term non-negligible (near-incompressibility).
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
	r"""Default problem + ``HyperElasticity`` with the HGO-type law, constant profile (module docstring).

	Args:
	    material_parameters: Current values (``k_1``, ``k_2``).
	    xdmf_base_filepath: Base path of the mesh files.
	    user_inputs: Inputs.

	Returns:
	    The problem.
	"""
	problem = initialize_default_problem(material_parameters, xdmf_base_filepath, user_inputs)

	# Big number so that the term in kappa is always non negligible compared to the term in k1
	param_ratio = 1e3

	k_1 = dolfin.Constant(material_parameters["k_1"])
	k_2 = dolfin.Constant(material_parameters["k_2"])
	kappa = dolfin.Constant(param_ratio * material_parameters["k_1"])

	iso_params = fenicsoft.materials.iso.exponential.Parameters(k1=k_1, k2=k_2)
	mat_iso = fenicsoft.materials.iso.exponential.Constitutive(
		kinematics=problem.kinematics, parameters=iso_params, name="cornea_matrix"
	)

	vol_params = fenicsoft.materials.volumetric.VolumetricPenaltyParameters(kappa=kappa)
	mat_vol = fenicsoft.materials.volumetric.QuadraticVolumetricPenalty(
		kinematics=problem.kinematics, parameters=vol_params, name="volumetric_penalty"
	)

	cornea_hgo_material = mat_iso + mat_vol

	problem.add_operator(
		fenicsoft.operators.hyper_elasticity.pk1.HyperElasticity(
			disp=problem.displacement_subsol.subfunc,
			disp_test=problem.displacement_subsol.dsubtest,
			material=cornea_hgo_material,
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
			optimize=False,
			outputs_prefix=Path(args.output_prefix),
			material_parameters=[
				MaterialParameter(name="k_1", initial_guess=2.0, bounds=(0, None)),
				MaterialParameter(name="k_2", initial_guess=1.0e3, bounds=(0, None)),
			],
			problem_constructor=initialize_problem,
			# experimental_data_path=Path("../resources/apex_pressure_JMA.csv"),
		)
	)
	fenicsoft.io.exit_now(0)
