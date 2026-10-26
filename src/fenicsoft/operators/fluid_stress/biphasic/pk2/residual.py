# coding=utf8

r"""Biphasic fluid stress in :math:`R_u`, PK2 form: pore pressure :math:`\boldsymbol\sigma_f = -p\,\mathbf{I}`."""

from typing import Any

import dolfin
from dolfin_mech import kinematics, operators

################################################################################


class FluidStress(operators.Operator):
	r"""Pressure term of the momentum row, PK2 form.

	.. math::
		\mathbf{S}_f = -p\, J\, \mathbf{C}^{-1}, \qquad
		R_u \mathrel{+}= s \int_{\Omega_0} \mathbf{S}_f : \delta\mathbf{E} \, \mathrm{d}V

	:math:`\delta\mathbf{E}` is the derivative of ``kinematics.E`` along :math:`\delta\mathbf{u}`.

	Args:
	    kinematics: Kinematics exposing ``F``, ``J``, ``C_inv``, ``E``.
	    function: Pressure :math:`p`.
	    displacement: Displacement :math:`\mathbf{u}`, the variable of the directional derivative.
	    test: Displacement test function :math:`\delta\mathbf{u}`.
	    measure: Integration measure.
	    scale_factor: Row scale :math:`s`.

	Attributes:
	    measure: Integration measure.
	    scale_factor: :math:`s`.
	    res_form: Residual form.
	"""

	def __init__(
		self,
		kinematics: kinematics.Kinematics,
		function: Any,
		displacement: Any,
		test: Any,  # type: ignore
		measure: dolfin.Measure,
		scale_factor: float = 1.0,
	) -> None:
		r"""Build the residual form."""
		self.measure = measure
		self.scale_factor = scale_factor
		# Derivative of Green-Lagrange strain E with respect to displacement
		dgreen_strain_test = dolfin.derivative(kinematics.E, displacement, test)
		self.res_form = (
			-scale_factor * dolfin.inner(function * kinematics.J * kinematics.C_inv, dgreen_strain_test) * self.measure
		)
