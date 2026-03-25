"""Hyper-elastic momentum conservation using the energy."""

from typing import Any

import dolfin
from dolfin_mech.kinematics import Kinematics
from dolfin_mech.operators import Operator

from rosaly_hydrogels.materials import MaterialParameters

################################################################################


class HyperElasticity(Operator):
	r"""Operator representing the internal virtual work for hyperelastic materials.

	This class assembles the residual variational form for a hyperelastic body.

	The supported formulation is:

	- **Total Potential Energy (ener):**
		The residual is the first variation (Fréchet derivative) of the
		strain energy density :math:`\Psi` with respect to the displacement
		:math:`\mathbf{u}`.

		.. math::
			\delta \Pi_{int} = \int_{\Omega_0} \frac{\partial \Psi}{\partial
			\mathbf{u}} \cdot \delta \mathbf{u} \, d\Omega_0

	Attributes:
		measure (dolfin.Measure): Integration measure (typically ``problem.dV`` or ``dx``).
		res_form (dolfin.Form): The resulting residual variational form.

	Args:
		disp: The displacement trial function (or current solution).
		disp_test: The test function (virtual displacement).
		kinematics: Kinematics object providing F and E.
		material_model: Name of the material model (e.g., "NeoHookean").
		material_parameters: Dictionary of material properties.
		measure: Dolfin measure for domain integration.
	"""

	def __init__(
		self,
		disp: dolfin.Function,
		disp_test: Any,
		kinematics: Kinematics,
		material_model: Any,
		material_parameters: MaterialParameters,
		measure: dolfin.Measure,
	) -> None:
		"""Initializes the HyperElasticityOperator."""
		material = material_model(kinematics, material_parameters)
		self.measure = measure
		self.res_form = dolfin.derivative(material.ener, disp, disp_test) * self.measure
