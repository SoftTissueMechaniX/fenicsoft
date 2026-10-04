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
	"""

	def __init__(self, kinematics: dolfin_mech.kinematics.Kinematics, p_test: Any, measure: dolfin.Measure) -> None:
		"""Initializes the volumetric constraint operator."""
		self.measure = measure
		self.res_form = (kinematics.J - 1.0) * p_test * self.measure
