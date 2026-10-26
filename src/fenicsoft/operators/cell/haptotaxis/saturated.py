# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            23-03-2026         #
# ----------------------------------- #

r"""Saturated cell haptotaxis :math:`R_c`: haptotactic flux switched off as :math:`\Phi_c` reaches :math:`\Phi_c^{max}`.

.. math::
	\mathbf{Q}_h = h_\phi\, \max\Big(1 - \frac{\Phi_c}{\Phi_c^{max}}, 0\Big)\,
	\Phi_c\, \mathbf{C}^{-1} \nabla(\phi_s \rho_s), \qquad
	R_c \mathrel{+}= -s \int_{\Omega_0} \mathbf{Q}_h \cdot \nabla\delta\Phi_c \, \mathrm{d}V

The clamp at 0 (``dolfin.conditional``) avoids a reversed, anti-diffusive flux when oscillations push
:math:`\Phi_c` above :math:`\Phi_c^{max}`. :class:`SaturatedHaptotaxisFlux` uses :math:`\phi_s = \phi_{s0}/J`;
:class:`SaturatedHaptotaxisFluxSmooth` uses the projection :math:`\tilde\phi_s` of
:class:`~fenicsoft.operators.cell.haptotaxis.internal_variable.SubstrateProjection`.
"""

from __future__ import annotations

from typing import Any, Union

import dolfin
import dolfin_mech


class SaturatedHaptotaxisFlux(dolfin_mech.operators.Operator):
	r"""Saturated haptotaxis term with :math:`\phi_s = \phi_{s0}/J` (module docstring).

	Args:
	    phi_c: Cell fraction :math:`\Phi_c` (reference).
	    phi_s_0: Initial solid fraction :math:`\phi_{s0}`.
	    rho_s: Solid density :math:`\rho_s`.
	    problem: Mechanics problem exposing ``kinematics.J`` and ``kinematics.C_inv``.
	    h_phi: Haptotactic sensitivity :math:`h_\phi`.
	    phi_c_max: Maximum cell fraction :math:`\Phi_c^{max}`.
	    test: Test function :math:`\delta\Phi_c`.
	    measure: Integration measure.
	    scale_factor: Row scale :math:`s`.

	Attributes:
	    measure: Integration measure.
	    scale_factor: :math:`s`.
	    Q: Flux :math:`\mathbf{Q}_h`.
	    res_form: Residual form.
	"""

	def __init__(
		self,
		phi_c: dolfin.Function,
		phi_s_0: Any,
		rho_s: Any,
		problem: Any,
		h_phi: Union[float, dolfin.Constant],
		phi_c_max: float | dolfin.Constant | dolfin.Function,
		test: Any,
		measure: dolfin.Measure,
		scale_factor: float = 1.0,
	) -> None:
		r"""Build :math:`\mathbf{Q}_h` and the residual form."""
		self.measure = measure
		self.scale_factor = scale_factor
		kin = problem.kinematics

		# Steric Saturation Term
		raw_saturation = 1.0 - (phi_c / phi_c_max)

		saturation = dolfin.conditional(phi_c > phi_c_max, 0.0, raw_saturation)

		grad_phi_s = dolfin.grad(phi_s_0 * rho_s / kin.J)

		# Q_hapt = h_phi * Phi_c * C_inv * grad_X(phi_s)
		self.Q = saturation * h_phi * phi_c * kin.C_inv * grad_phi_s

		# R_hapt = - integral( Q_hapt . grad_X(test) dV )
		self.res_form = -scale_factor * dolfin.dot(self.Q, dolfin.grad(test)) * self.measure


class SaturatedHaptotaxisFluxSmooth(dolfin_mech.operators.Operator):
	r"""Saturated haptotaxis term with the smoothed fraction :math:`\tilde\phi_s` (module docstring).

	Combines both safeguards: no :math:`\nabla(1/J)` and no negative saturation factor.

	Args:
	    phi_c: Cell fraction :math:`\Phi_c` (reference).
	    phi_s_smooth: Smoothed solid fraction :math:`\tilde\phi_s`, surrogate of :math:`\phi_{s0}/J`.
	    rho_s: Solid density :math:`\rho_s`.
	    problem: Mechanics problem exposing ``kinematics.C_inv``.
	    h_phi: Haptotactic sensitivity :math:`h_\phi`.
	    phi_c_max: Maximum cell fraction :math:`\Phi_c^{max}`.
	    test: Test function :math:`\delta\Phi_c`.
	    measure: Integration measure.
	    scale_factor: Row scale :math:`s`.

	Attributes:
	    measure: Integration measure.
	    scale_factor: :math:`s`.
	    Q: Flux :math:`\mathbf{Q}_h`.
	    res_form: Residual form.
	"""

	def __init__(
		self,
		phi_c: dolfin.Function,
		phi_s_smooth: dolfin.Function,
		rho_s: Any,
		problem: Any,
		h_phi: Union[float, dolfin.Constant],
		phi_c_max: float | dolfin.Constant | dolfin.Function,
		test: Any,
		measure: dolfin.Measure,
		scale_factor: float = 1.0,
	) -> None:
		r"""Build :math:`\mathbf{Q}_h` and the residual form."""
		self.measure = measure
		self.scale_factor = scale_factor
		kin = problem.kinematics
		# Steric Saturation Term
		raw_saturation = 1.0 - (phi_c / phi_c_max)

		saturation = dolfin.conditional(phi_c > phi_c_max, 0.0, raw_saturation)

		grad_phi_s = dolfin.grad(phi_s_smooth * rho_s)

		# Q_hapt = h_phi * Phi_c * C_inv * grad_X(phi_s)
		self.Q = saturation * h_phi * phi_c * kin.C_inv * grad_phi_s

		# R_hapt = - integral( Q_hapt . grad_X(test) dV )
		self.res_form = -scale_factor * dolfin.dot(self.Q, dolfin.grad(test)) * self.measure
