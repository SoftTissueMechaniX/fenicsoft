# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            23-03-2026         #
# ----------------------------------- #

"""Module for cell haptotaxis flux operators in biomechanical simulations.

This module provides the implementation of haptotactic movement, where cell
migration is driven by the gradient of an adhesive substrate concentration.
It leverages an internal smoothed variable to ensure numerical stability.
"""

from __future__ import annotations

from typing import Any, Union

import dolfin
import dolfin_mech


class SubstrateProjection(dolfin_mech.operators.Operator):
	r"""Operator for the monolithic projection of the substrate volume fraction.

	This class defines the weak form required to project the discontinuous
	Eulerian substrate concentration, defined theoretically as :math:`\phi_{s0} / J`,
	onto a continuous finite element space.

	.. note::
		**Stability Considerations:**
		In a large-strain poromechanical formulation, the Jacobian :math:`J` is
		computed from the deformation gradient :math:`\mathbf{F} = \mathbf{I} + \nabla \mathbf{u}`.
		If the displacement :math:`\mathbf{u}` is approximated using standard continuous
		Lagrange elements (e.g., P2 or P3), its gradient and consequently :math:`J` are
		discontinuous across element boundaries. Directly computing the spatial
		gradient of the inverse Jacobian, :math:`\nabla (1/J)`, to evaluate the
		haptotactic flux leads to severe numerical oscillations, Dirac impulses at
		element interfaces, and ultimately Newton solver divergence or out-of-memory
		errors due to explosive symbolic rational expressions during form compilation.

		To circumvent this, this operator introduces an internal smooth variable
		(the trial function ``phi_s_func``) that is monolithically solved alongside
		the mechanical problem via an L2-projection:
		:math:`\int (\tilde{\phi}_s - \phi_{s0}/J) \delta \phi_s dV = 0`.

	Args:
		phi_s_func (dolfin.Function): The continuous trial function representing
			the smoothed substrate volume fraction.
		test_phi_s (Any): The test function associated with the smoothed
			substrate field.
		kin_j (Any): The symbolic representation of the Jacobian :math:`J` from
			the problem kinematics.
		phi_s0 (Union[float, dolfin.Constant]): The initial, reference solid
			substrate volume fraction.
		measure (dolfin.Measure): The integration measure used for the weak form.
		scale_factor (float): Multiplies the whole residual contribution. Defaults to
			``1.0`` (backward compatible with every existing caller).

	Attributes:
		measure (dolfin.Measure): The integration measure.
		scale_factor (float): The scale factor actually used for this instance; stored so
			it can be inspected or asserted against in tests.
		res_form (dolfin.Form): The resulting residual weak form for the projection.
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
		"""Initialize the substrate projection operator."""
		self.measure = measure
		self.scale_factor = scale_factor

		cible = (phi_s0) / kin_j

		self.res_form = scale_factor * (phi_s_func - cible) * test_phi_s * self.measure
