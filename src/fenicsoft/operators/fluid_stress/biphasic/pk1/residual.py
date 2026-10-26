# coding=utf8

r"""Biphasic fluid stress in :math:`R_u`, PK1 form: pore pressure :math:`\boldsymbol\sigma_f = -p\,\mathbf{I}`."""

from typing import Any

import dolfin
from dolfin_mech import kinematics, operators

################################################################################


class FluidStress(operators.Operator):
	r"""Pressure term of the momentum row, PK1 form.

	.. math::
		\mathbf{P}_f = -p\, J\, \mathbf{F}^{-T}, \qquad
		R_u \mathrel{+}= s \int_{\Omega_0} \mathbf{P}_f : \delta\mathbf{F} \, \mathrm{d}V, \qquad
		\delta\mathbf{F} = \nabla\delta\mathbf{u}

	Args:
	    kinematics: Kinematics exposing ``F``, ``J``.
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
		# Derivative of F with respect to displacement test function
		dgradient_transform_test = dolfin.derivative(kinematics.F, displacement, test)
		# P_fluid = -p * J * F^(-T)
		# Residual = P_fluid : dF_test
		self.res_form = (
			-scale_factor
			* dolfin.inner(function * kinematics.J * dolfin.inv(kinematics.F).T, dgradient_transform_test)
			* self.measure
		)
