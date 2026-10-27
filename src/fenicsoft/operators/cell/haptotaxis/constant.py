# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            23-03-2026         #
# ----------------------------------- #

r"""Cell haptotaxis :math:`R_c`: cells migrate up the gradient of the solid substrate density (constant sensitivity).

.. math::
	\mathbf{Q}_h = h_\phi\, \Phi_c\, \mathbf{C}^{-1} \nabla(\phi_s \rho_s), \qquad
	R_c \mathrel{+}= -s \int_{\Omega_0} \mathbf{Q}_h \cdot \nabla\delta\Phi_c \, \mathrm{d}V

:class:`HaptotaxisFlux` uses :math:`\phi_s = \phi_{s0}/J`; :class:`HaptotaxisFluxSmooth` uses the continuous
projection :math:`\tilde\phi_s` of :class:`~fenicsoft.operators.cell.haptotaxis.internal_variable.SubstrateProjection`.
"""

from __future__ import annotations

from typing import Any, Union

import dolfin
import dolfin_mech

from ....materials.saturated_mixture import solid_fraction


class HaptotaxisFlux(dolfin_mech.operators.Operator):
	r"""Haptotaxis term with :math:`\phi_s = \phi_{s0}/J` (module docstring).

	Differentiating :math:`1/J` gives heavy UFL forms and oscillations when :math:`J` is low-order or discontinuous;
	prefer :class:`HaptotaxisFluxSmooth` then.

	Args:
	    phi_c: Cell fraction :math:`\Phi_c` (reference).
	    phi_s_0: Initial solid fraction :math:`\phi_{s0}`.
	    rho_s: Solid density :math:`\rho_s`.
	    problem: Mechanics problem exposing ``kinematics.J`` and ``kinematics.C_inv``.
	    h_phi: Haptotactic sensitivity :math:`h_\phi`.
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
		test: Any,
		measure: dolfin.Measure,
		scale_factor: float = 1.0,
	) -> None:
		r"""Build :math:`\mathbf{Q}_h` and the residual form."""
		self.measure = measure
		self.scale_factor = scale_factor
		kin = problem.kinematics

		grad_phi_s = dolfin.grad(solid_fraction(kin.J, phi_s_0) * rho_s)

		# Q_hapt = h_phi * Phi_c * C_inv * grad_X(phi_s)
		self.Q = h_phi * phi_c * kin.C_inv * grad_phi_s

		# R_hapt = - integral( Q_hapt . grad_X(test) dV )
		self.res_form = -scale_factor * dolfin.dot(self.Q, dolfin.grad(test)) * self.measure


class HaptotaxisFluxSmooth(dolfin_mech.operators.Operator):
	r"""Haptotaxis term with the smoothed substrate fraction :math:`\tilde\phi_s` (module docstring).

	The gradient acts on a continuous field instead of :math:`1/J`: lighter forms, no flux oscillations.

	Args:
	    phi_c: Cell fraction :math:`\Phi_c` (reference).
	    phi_s_smooth: Smoothed solid fraction :math:`\tilde\phi_s`, surrogate of :math:`\phi_{s0}/J`.
	    rho_s: Solid density :math:`\rho_s`.
	    problem: Mechanics problem exposing ``kinematics.C_inv``.
	    h_phi: Haptotactic sensitivity :math:`h_\phi`.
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
		test: Any,
		measure: dolfin.Measure,
		scale_factor: float = 1.0,
	) -> None:
		r"""Build :math:`\mathbf{Q}_h` and the residual form."""
		self.measure = measure
		self.scale_factor = scale_factor
		kin = problem.kinematics

		grad_phi_s = dolfin.grad(phi_s_smooth * rho_s)

		# Q_hapt = h_phi * Phi_c * C_inv * grad_X(phi_s)
		self.Q = h_phi * phi_c * kin.C_inv * grad_phi_s

		# R_hapt = - integral( Q_hapt . grad_X(test) dV )
		self.res_form = -scale_factor * dolfin.dot(self.Q, dolfin.grad(test)) * self.measure
