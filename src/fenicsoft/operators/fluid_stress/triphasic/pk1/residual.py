# coding=utf8

# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            23-03-2026         #
# ----------------------------------- #

r"""Triphasic fluid stress in :math:`R_u`, PK1 form: pressure acting on the non-cell part, :math:`(1-\phi_c)`."""

from typing import Any

import dolfin
from dolfin_mech import kinematics, operators

################################################################################


class FluidStress(operators.Operator):
	r"""Pressure term of the momentum row with cells, PK1 form.

	.. math::
		\boldsymbol\sigma_f = -(1-\phi_c)\, p\, \mathbf{I}, \quad \phi_c = \frac{\Phi_c}{J}
		\quad\Rightarrow\quad \mathbf{P}_f = -p\,(J - \Phi_c)\, \mathbf{F}^{-T}

	.. math::
		R_u \mathrel{+}= s \int_{\Omega_0} \mathbf{P}_f : \nabla\delta\mathbf{u} \, \mathrm{d}V

	Args:
	    kinematics: Kinematics exposing ``F``, ``J``.
	    function: Pressure :math:`p`.
	    phi_c: Cell fraction :math:`\Phi_c` (reference).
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
		phi_c: Any,
		test: Any,  # type: ignore
		measure: dolfin.Measure,
		scale_factor: float = 1.0,
	) -> None:
		r"""Build the residual form."""
		self.measure = measure
		self.scale_factor = scale_factor
		# P_fluid = -p * (J-phi_c) * F^(-T)
		# Residual = P_fluid : dF_test
		self.res_form = (
			-scale_factor
			* dolfin.inner(function * (kinematics.J - phi_c) * dolfin.inv(kinematics.F).T, dolfin.grad(test))
			* self.measure
		)
