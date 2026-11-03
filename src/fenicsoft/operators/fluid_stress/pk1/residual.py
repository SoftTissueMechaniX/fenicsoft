# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            30-10-2026         #
# ----------------------------------- #

r"""Fluid stress in :math:`R_u`, PK1 form: pressure acting on the non-cell part, :math:`(1-\phi_c)`."""

from typing import Any

import dolfin
from dolfin_mech import kinematics, operators

################################################################################


class FluidStress(operators.Operator):
	r"""Pressure term of the momentum row, PK1 form.

	.. math::
		\boldsymbol\sigma_f = -(1-\phi_c)\, p\, \mathbf{I}, \quad \phi_c = \frac{\Phi_c}{J}
		\quad\Rightarrow\quad \mathbf{P}_f = -p\,(J - \Phi_c)\, \mathbf{F}^{-T}

	.. math::
		R_u \mathrel{+}= s \int_{\Omega_0} \mathbf{P}_f : \delta\mathbf{F} \, \mathrm{d}V, \qquad
		\delta\mathbf{F} = \nabla\delta\mathbf{u}

	Biphasic mixture (solid + liquid): :math:`\Phi_c = 0` (default), :math:`\mathbf{P}_f = -p\,J\,\mathbf{F}^{-T}`.

	Note:
	    :math:`\delta\mathbf{F} = \nabla\delta\mathbf{u}` holds for :math:`\mathbf{F} = \mathbf{I} + \nabla\mathbf{u}`
	    (``dolfin_mech`` kinematics). For another :math:`\mathbf{F}`, e.g. a prestrain
	    :math:`\mathbf{F} = (\mathbf{I} + \nabla\mathbf{u})\,\mathbf{F}_0`, the variation is
	    :math:`\delta\mathbf{F} = \nabla\delta\mathbf{u}\,\mathbf{F}_0` and this operator does not apply.

	Args:
	    kinematics: Kinematics exposing ``F``, ``J``.
	    function: Pressure :math:`p`.
	    test: Displacement test function :math:`\delta\mathbf{u}`.
	    measure: Integration measure.
	    phi_c: Cell fraction :math:`\Phi_c` (reference configuration); 0 for a biphasic mixture.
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
		test: Any,  # type: ignore
		measure: dolfin.Measure,
		phi_c: Any = 0.0,
		scale_factor: float = 1.0,
	) -> None:
		r"""Build the residual form."""
		self.measure = measure
		self.scale_factor = scale_factor

		p_fluid = -function * (kinematics.J - phi_c) * dolfin.inv(kinematics.F).T
		d_f = dolfin.grad(test)

		self.res_form = scale_factor * dolfin.inner(p_fluid, d_f) * self.measure
