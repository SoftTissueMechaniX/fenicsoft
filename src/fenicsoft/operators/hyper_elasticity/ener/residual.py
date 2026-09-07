"""Hyper-elastic momentum conservation using the energy."""

from typing import Any

import dolfin
from dolfin_mech.operators import Operator

from ....materials import ConstitutiveLaw, MaterialParameters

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
		scale_factor (float): The scale factor actually used for this instance (see the
			``Args`` entry below); stored so it can be inspected or asserted against in tests.
		res_form (dolfin.Form): The resulting residual variational form.

	Args:
		disp: The displacement trial function (or current solution).
		disp_test: The test function (virtual displacement).
		material: MaterialConstitutiveLaw object (e.g., "NeoHookean").
		measure: Dolfin measure for domain integration.
		k_step: int = 0, optional, the step id to pass the material.
		scale_factor: float = 1.0, multiplies the whole residual contribution. Backward
			compatible with every existing caller.
	"""

	def __init__(
		self,
		disp: dolfin.Function,
		disp_test: Any,
		material: ConstitutiveLaw[MaterialParameters],
		measure: dolfin.Measure,
		k_step: int = 0,
		scale_factor: float = 1.0,
	) -> None:
		"""Initializes the HyperElasticityOperator."""
		self.measure = measure
		self.material = material
		self.k_step = k_step
		self.scale_factor = scale_factor
		self.res_form = scale_factor * dolfin.derivative(material.ener, disp, disp_test) * self.measure

	def set_value_at_t_step(self, t_step: float) -> None:
		"""Pass the time update command to the material(s)."""
		self.material.set_k_step(self.k_step)
		self.material.update_time(t_step)

	def set_dt(self, dt: float) -> None:
		"""Catch the dynamic dt from dolfin_mech and pass it to the material."""
		if hasattr(self.material, "set_dt"):
			self.material.set_dt(dt)
