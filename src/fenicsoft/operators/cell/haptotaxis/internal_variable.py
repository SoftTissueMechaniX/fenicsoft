# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            23-03-2026         #
# ----------------------------------- #

r"""Smoothed substrate fraction :math:`R_{\tilde\phi_s}`: continuous L2 projection of :math:`\phi_{s0}/J`."""

from __future__ import annotations

from typing import Any, Union

import dolfin
import dolfin_mech

from ....materials.saturated_mixture import solid_fraction


class SubstrateProjection(dolfin_mech.operators.Operator):
	r"""Projection row of :math:`\tilde\phi_s`, solved monolithically with the mechanics.

	.. math::
		R_{\tilde\phi_s} = s \int_{\Omega_0} \Big(\tilde\phi_s - \frac{\phi_{s0}}{J}\Big)\,
		\delta\tilde\phi_s \, \mathrm{d}V

	With continuous Lagrange :math:`\mathbf{u}`, :math:`J` is discontinuous across elements: :math:`\nabla(1/J)` gives
	oscillations and huge UFL forms. The haptotactic flux differentiates the continuous :math:`\tilde\phi_s` instead.

	Args:
	    phi_s_func: Smoothed solid fraction :math:`\tilde\phi_s` (unknown).
	    test_phi_s: Test function :math:`\delta\tilde\phi_s`.
	    kin_j: :math:`J`.
	    phi_s0: Initial solid fraction :math:`\phi_{s0}`.
	    measure: Integration measure.
	    scale_factor: Row scale :math:`s`.

	Attributes:
	    measure: Integration measure.
	    scale_factor: :math:`s`.
	    res_form: Residual form.
	"""

	def __init__(
		self,
		phi_s_func: dolfin.Function,
		test_phi_s: Any,
		kin_j: Any,
		phi_s0: Union[float, dolfin.Constant],
		measure: dolfin.Measure,
		scale_factor: float = 1.0,
	) -> None:
		r"""Build the projection residual."""
		self.measure = measure
		self.scale_factor = scale_factor

		cible = solid_fraction(kin_j, phi_s0)

		self.res_form = scale_factor * (phi_s_func - cible) * test_phi_s * self.measure
