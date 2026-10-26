"""Operator to enforce the strict incompressibility constraint."""

from typing import Any

import dolfin
import dolfin_mech
from dolfin_mech.operators import Operator


class VolumetricConstraint(Operator):
	r"""Operator to enforce the strict incompressibility constraint.

	This assembles the residual for the Lagrange multiplier (pressure)
	associated with the volumetric constraint :math:`J = 1`.

	.. math::
	    \mathcal{R}_p = \int_{\Omega_0} (J - 1) \delta p \, d\Omega_0 = 0

	Args:
	    kinematics (dolfin_mech.kinematics.Kinematics): Kinematics object containing :math:`J`.
	    p_test (Any): The test function conjugate to the pressure Lagrange multiplier.
	    measure (dolfin.Measure): The integration measure.
	    scale_factor (float): Multiplies the whole residual contribution. Defaults to ``1.0``
	        (backward compatible with every existing caller).

	Attributes:
	    measure (dolfin.Measure): The integration measure used for the form.
	    scale_factor (float): The scale factor actually used for this instance; stored so it
	        can be inspected or asserted against in tests.
	    res_form (dolfin.Form): The UFL form representing the volumetric constraint residual.
	"""

	def __init__(
		self,
		kinematics: dolfin_mech.kinematics.Kinematics,
		p_test: Any,
		measure: dolfin.Measure,
		scale_factor: float = 1.0,
	) -> None:
		"""Initializes the volumetric constraint operator."""
		self.measure = measure
		self.scale_factor = scale_factor
		self.res_form = scale_factor * (kinematics.J - 1.0) * p_test * self.measure
