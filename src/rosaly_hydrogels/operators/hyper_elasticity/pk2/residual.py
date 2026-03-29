"""Hyper-elastic momentum conservation using the PK2 stress tensor."""

from typing import Any

import dolfin
from dolfin_mech.operators import Operator

from ....materials import ConstitutiveLaw, MaterialParameters

################################################################################


class HyperElasticity(Operator):
	r"""Operator representing the internal virtual work for hyperelastic materials.

	This class assembles the residual variational form for a hyperelastic body.

	The supported formulations is:

	- **Second Piola-Kirchhoff (PK2):**
	    The work is defined using the Second Piola-Kirchhoff stress :math:`\mathbf{\Sigma}`
	    and the variation of the Green-Lagrange strain tensor :math:`\mathbf{E}`.

	    .. math::
	        \delta \Pi_{int} = \int_{\Omega_0} \mathbf{\Sigma} : \delta \mathbf{E} \, d\Omega_0

	Attributes:
		measure (dolfin.Measure): Integration measure (typically ``problem.dV`` or ``dx``).
		res_form (dolfin.Form): The resulting residual variational form.

	Args:
		disp: The displacement trial function (or current solution).
		disp_test: The test function (virtual displacement).
		material: MaterialConstitutiveLaw object (e.g., "NeoHookean").
		measure: Dolfin measure for domain integration.
		k_step: int = 0, optional, the step id to pass the material.
	"""

	def __init__(
		self,
		disp: dolfin.Function,
		disp_test: Any,
		material: ConstitutiveLaw[MaterialParameters],
		measure: dolfin.Measure,
		k_step: int = 0,
	) -> None:
		"""Initializes the HyperElasticityOperator."""
		self.measure = measure
		self.material = material
		self.k_step = k_step
		de_test = dolfin.derivative(material.kinematics.E, disp, disp_test)
		self.res_form = dolfin.inner(material.pk2, de_test) * self.measure

	def set_value_at_t_step(self, t_step: float) -> None:
		"""Pass the time update command to the material(s)."""
		if hasattr(self.material, "set_k_step"):
			self.material.set_k_step(self.k_step)
		elif hasattr(self.material, "components"):
			for comp in self.material.components:
				if hasattr(comp, "set_k_step"):
					comp.set_k_step(self.k_step)

		self.material.update_time(t_step)
