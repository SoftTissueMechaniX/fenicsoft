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

	Attributes:
		measure (dolfin.Measure): The integration measure.
		res_form (dolfin.Form): The resulting residual weak form for the projection.
	"""

	def __init__(
		self,
		phi_s_func: dolfin.Function,
		test_phi_s: Any,
		kin_j: Any,
		phi_s0: Union[float, dolfin.Constant],
		measure: dolfin.Measure,
	) -> None:
		"""Initialize the substrate projection operator."""
		self.measure = measure

		cible = (phi_s0) / kin_j

		self.res_form = (phi_s_func - cible) * test_phi_s * self.measure


class HaptotaxisFlux(dolfin_mech.operators.Operator):
	r"""Operator representing the haptotactic flux of cells.

	This class models the directed active movement of cells toward higher gradients
	of the immobile solid substrate. The flux is formulated in the reference
	configuration by pulling back the spatial gradient using the inverse right
	Cauchy-Green tensor :math:`\mathbf{C}^{-1}`.

	The haptotactic flux is defined mathematically as:

	.. math::
		\mathbf{Q}_{hapt} = h_{\phi} \Phi_c \mathbf{C}^{-1} \nabla_X (\tilde{\phi}_s)

	where :math:`\tilde{\phi}_s` is the continuously smoothed substrate volume
	fraction (computed monolithically via :class:`SubstrateProjection`), acting as
	a stable surrogate for :math:`\phi_{s0} / J`.

	.. note::
		**Numerical Stability:**
		Notice that this operator expects a continuously smoothed functional space
		(``phi_s_smooth``) rather than computing :math:`\nabla_X (\phi_{s0} / J)`
		directly. By utilizing the auxiliary projected field, the gradient operation
		acts on a continuous space (e.g., P1 or P2 Lagrange). This breaks the
		exponential symbolic complexity in the FEniCS form compiler and completely
		prevents the non-physical flux oscillations that occur when differentiating
		the element-wise discontinuous Jacobian.

	Args:
		phi_c (dolfin.Function): The cellular volume fraction in the reference
			configuration.
		phi_s_smooth (dolfin.Function): The continuously smoothed substrate volume
			fraction, acting as the numerically stable proxy for the true
			concentration.
		problem (Any): The mechanics problem container holding the kinematic
			variables (e.g., :math:`\mathbf{C}^{-1}`) and mesh data.
		h_phi (Union[float, dolfin.Constant]): The haptotactic sensitivity
			coefficient.
		test (Any): The test function associated with the cell concentration field.
		measure (dolfin.Measure): The FEniCS integration measure.

	Attributes:
		measure (dolfin.Measure): The integration measure.
		Q (dolfin.Form): The symbolic haptotactic flux vector expression.
		res_form (dolfin.Form): The resulting residual form added to the global
			weak formulation.
	"""

	def __init__(
		self,
		phi_c: dolfin.Function,
		phi_s_smooth: dolfin.Function,
		problem: Any,
		h_phi: Union[float, dolfin.Constant],
		test: Any,
		measure: dolfin.Measure,
	) -> None:
		"""Initalise operator."""
		self.measure = measure
		kin = problem.kinematics

		grad_phi_s = dolfin.grad(phi_s_smooth)

		# Q_hapt = h_phi * Phi_c * C_inv * grad_X(phi_s)
		self.Q = h_phi * phi_c * kin.C_inv * grad_phi_s

		# R_hapt = - integral( Q_hapt . grad_X(test) dV )
		self.res_form = -dolfin.dot(self.Q, dolfin.grad(test)) * self.measure


class HaptotaxisFluxRaw(dolfin_mech.operators.Operator):
	r"""Operator representing the haptotactic flux of cells.

	This class models the directed active movement of cells toward higher gradients
	of the immobile solid substrate. The flux is formulated in the reference
	configuration by pulling back the spatial gradient using the inverse right
	Cauchy-Green tensor :math:`\mathbf{C}^{-1}`.

	The haptotactic flux is defined mathematically as:

	.. math::
		\mathbf{Q}_{hapt} = h_{\phi} \Phi_c \mathbf{C}^{-1} \nabla_X (\tilde{\phi}_s)

	where :math:`\tilde{\phi}_s` is the continuously smoothed substrate volume
	fraction (computed monolithically via :class:`SubstrateProjection`), acting as
	a stable surrogate for :math:`\phi_{s0} / J`.

	.. note::
		**Numerical Stability:**
		Notice that this operator expects a continuously smoothed functional space
		(``phi_s_smooth``) rather than computing :math:`\nabla_X (\phi_{s0} / J)`
		directly. By utilizing the auxiliary projected field, the gradient operation
		acts on a continuous space (e.g., P1 or P2 Lagrange). This breaks the
		exponential symbolic complexity in the FEniCS form compiler and completely
		prevents the non-physical flux oscillations that occur when differentiating
		the element-wise discontinuous Jacobian.

	Args:
		phi_c (dolfin.Function): The cellular volume fraction in the reference
			configuration.
		phi_s_0 (user_inputs.phi_s_0): The continuously smoothed substrate volume
			fraction, acting as the numerically stable proxy for the true
			concentration.
		problem (Any): The mechanics problem container holding the kinematic
			variables (e.g., :math:`\mathbf{C}^{-1}`) and mesh data.
		h_phi (Union[float, dolfin.Constant]): The haptotactic sensitivity
			coefficient.
		test (Any): The test function associated with the cell concentration field.
		measure (dolfin.Measure): The FEniCS integration measure.

	Attributes:
		measure (dolfin.Measure): The integration measure.
		Q (dolfin.Form): The symbolic haptotactic flux vector expression.
		res_form (dolfin.Form): The resulting residual form added to the global
			weak formulation.
	"""

	def __init__(
		self,
		phi_c: dolfin.Function,
		phi_s_0: Any,
		problem: Any,
		h_phi: Union[float, dolfin.Constant],
		test: Any,
		measure: dolfin.Measure,
	) -> None:
		"""Initalise operator."""
		self.measure = measure
		kin = problem.kinematics

		grad_phi_s = dolfin.grad(phi_s_0 / kin.J)

		# Q_hapt = h_phi * Phi_c * C_inv * grad_X(phi_s)
		self.Q = h_phi * phi_c * kin.C_inv * grad_phi_s

		# R_hapt = - integral( Q_hapt . grad_X(test) dV )
		self.res_form = -dolfin.dot(self.Q, dolfin.grad(test)) * self.measure
