# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            23-03-2026         #
# ----------------------------------- #

r"""Cell diffusion :math:`R_c`: isotropic Fickian flux of :math:`\Phi_c`, pulled back to the reference configuration."""

from __future__ import annotations

from typing import Any

import dolfin
import dolfin_mech


class IsotropicDiffusion(dolfin_mech.operators.Operator):
	r"""Diffusion term of the cell row (reference configuration).

	.. math::
		\mathbf{Q} = -D_\phi\, J\, \mathbf{C}^{-1} \nabla\Big(\frac{\Phi_c}{J}\Big), \qquad
		R_c \mathrel{+}= -s \int_{\Omega_0} \mathbf{Q} \cdot \nabla\delta\Phi_c \, \mathrm{d}V

	The gradient acts on the current-configuration fraction :math:`\Phi_c / J`.

	Args:
	    phi_c: Cell fraction :math:`\Phi_c` (per unit reference volume).
	    problem: Mechanics problem exposing ``kinematics.J`` and ``kinematics.C_inv``.
	    d_phi: Diffusion coefficient :math:`D_\phi`.
	    test: Test function :math:`\delta\Phi_c`.
	    measure: Integration measure.
	    scale_factor: Row scale :math:`s`.

	Attributes:
	    measure: Integration measure.
	    scale_factor: :math:`s`.
	    Q: Flux :math:`\mathbf{Q}`.
	    res_form: Residual form.
	"""

	def __init__(
		self,
		phi_c: dolfin.Function,
		problem: Any,
		d_phi: float | dolfin.Constant,
		test: dolfin.Function,
		measure: dolfin.Measure,
		scale_factor: float = 1.0,
	) -> None:
		r"""Build :math:`\mathbf{Q}` and the residual form."""
		self.measure = measure
		self.scale_factor = scale_factor
		kin = problem.kinematics

		self.Q = -d_phi * kin.J * kin.C_inv * dolfin.grad(phi_c / kin.J)

		self.res_form = -scale_factor * dolfin.dot(self.Q, dolfin.grad(test)) * self.measure
