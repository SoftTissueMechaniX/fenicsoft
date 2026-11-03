r"""Incompressibility constraint :math:`R_p`: :math:`J = 1` enforced by a pressure Lagrange multiplier."""

from typing import Any

import dolfin
import dolfin_mech
from dolfin_mech.operators import Operator


class VolumetricConstraint(Operator):
	r"""Constraint row of the pressure multiplier.

	.. math::
		R_p = -s \int_{\Omega_0} (J - 1)\, \delta p \, \mathrm{d}V

	This is :math:`\partial_p` of the multiplier term :math:`-p(J - 1)` of
	:class:`~fenicsoft.materials.iso.neo_hooke.Incompressible` (same sign as ``dolfin_mech``'s
	``HyperIncompressibility``), so that the :math:`u`-:math:`p` and :math:`p`-:math:`u` blocks of the tangent are
	transposed of each other (symmetric tangent for :math:`s = 1`). The sign of a row does not change the
	converged solution.

	Args:
	    kinematics: Kinematics exposing ``J``.
	    p_test: Test function :math:`\delta p` of the multiplier.
	    measure: Integration measure.
	    scale_factor: Row scale :math:`s`.

	Attributes:
	    measure: Integration measure.
	    scale_factor: :math:`s`.
	    res_form: Residual form.
	"""

	def __init__(
		self,
		kinematics: dolfin_mech.kinematics.Kinematics,
		p_test: Any,
		measure: dolfin.Measure,
		scale_factor: float = 1.0,
	) -> None:
		r"""Build the residual form."""
		self.measure = measure
		self.scale_factor = scale_factor
		self.res_form = -scale_factor * (kinematics.J - 1.0) * p_test * self.measure
