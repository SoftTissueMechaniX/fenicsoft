"""Hyper-elastic momentum conservation using the PK1 stress tensor."""

from typing import Any

import dolfin
from dolfin_mech.kinematics import Kinematics
from dolfin_mech.operators import Operator

from rosaly_hydrogels.materials import MaterialParameters

################################################################################


class HyperElasticity(Operator):
	r"""Operator representing the internal virtual work for hyperelastic materials.

	This class assembles the residual variational form for a hyperelastic body.

	The supported formulations is:

	- **First Piola-Kirchhoff (PK1):**
	    The work is defined using the First Piola-Kirchhoff stress :math:`\mathbf{P}`
	    and the variation of the deformation gradient :math:`\mathbf{F}`.

	    .. math::
	        \delta \Pi_{int} = \int_{\Omega_0} \mathbf{P} : \delta \mathbf{F} \, d\Omega_0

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
		df_test = dolfin.derivative(kinematics.F, disp, disp_test)
		self.res_form = dolfin.inner(material.pk1, df_test) * self.measure
