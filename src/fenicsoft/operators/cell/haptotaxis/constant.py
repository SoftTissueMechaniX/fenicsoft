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


class HaptotaxisFlux(dolfin_mech.operators.Operator):
	r"""Operator representing the haptotactic flux of cells in a deformable porous medium.

	This class models the directed active movement of cells toward higher gradients
	of the solid substrate (collagen). The flux is formulated in the reference
	configuration by pulling back the spatial gradient using the inverse right
	Cauchy-Green tensor :math:`\mathbf{C}^{-1}`.

	The haptotactic flux is defined as:

	.. math::
		\mathbf{Q}_{\text{hapt}} = h_{\phi} \Phi_c \mathbf{C}^{-1} \nabla_X \left( \frac{\phi_{s0}}{J} \rho_s \right)

	where :math:`\Phi_c` is the cellular volume fraction in the reference configuration,
	:math:`h_{\phi}` is the haptotactic sensitivity, and :math:`\phi_s = \phi_{s0}/J`
	is the current solid fraction.

	.. note::
		**Numerical Performance:**
		This "Raw" version computes the gradient of the ratio :math:`\phi_{s0}/J` directly.
		In large deformation regimes, this can lead to high symbolic complexity for the
		FEniCS form compiler (UFL) and potential oscillations if the Jacobian :math:`J`
		is not sufficiently smooth (e.g., in P0 or Low-Order elements).

	Parameters:
		phi_c (dolfin.Function):The cellular volume fraction (reference).
		phi_s_0 (dolfin.Function or dolfin.Constant or float):The initial solid volume fraction.
		rho_s (dolfin.Function or dolfin.Constant or float):The solid density.
		problem (dolfin_mech.problems.MechanicsProblem): The mechanics problem container providing
		   kinematics (notably :math:`J` and :math:`\mathbf{C}^{-1}`).
		h_phi (float or dolfin.Constant): The haptotactic sensitivity coefficient.
		test (dolfin.TestFunction): The test function associated with the cell transport equation.
		measure  (dolfin.Measure): The integration measure (typically ``dx``).
		scale_factor (float): Multiplies the whole residual contribution. Defaults to
		   ``1.0`` (backward compatible with every existing caller).

	Attributes:
		Q (ufl.Form): The symbolic haptotactic flux vector.
		res_form (ufl.Form): The resulting residual contribution
		   :math:`-\int_{\Omega_0} \mathbf{Q}_{\text{hapt}} \cdot \nabla_X \psi \, dV`.
		scale_factor (float): The scale factor actually used for this instance; stored so
		   it can be inspected or asserted against in tests.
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
		"""Initalise operator."""
		self.measure = measure
		self.scale_factor = scale_factor
		kin = problem.kinematics

		grad_phi_s = dolfin.grad(phi_s_0 * rho_s / kin.J)

		# Q_hapt = h_phi * Phi_c * C_inv * grad_X(phi_s)
		self.Q = h_phi * phi_c * kin.C_inv * grad_phi_s

		# R_hapt = - integral( Q_hapt . grad_X(test) dV )
		self.res_form = -scale_factor * dolfin.dot(self.Q, dolfin.grad(test)) * self.measure


class HaptotaxisFluxSmooth(dolfin_mech.operators.Operator):
	r"""Operator representing the haptotactic flux of cells.

	This class models the directed active movement of cells toward higher gradients
	of the immobile solid substrate. The flux is formulated in the reference
	configuration by pulling back the spatial gradient using the inverse right
	Cauchy-Green tensor :math:`\mathbf{C}^{-1}`.

	The haptotactic flux is defined mathematically as:

	.. math::
		\mathbf{Q}_{hapt} = h_{\phi} \Phi_c \mathbf{C}^{-1} \nabla_X (\tilde{\phi}_s \rho_s)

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
		scale_factor (float): Multiplies the whole residual contribution. Defaults to
		   ``1.0`` (backward compatible with every existing caller).

	Attributes:
		measure (dolfin.Measure): The integration measure.
		scale_factor (float): The scale factor actually used for this instance; stored so
		   it can be inspected or asserted against in tests.
		Q (dolfin.Form): The symbolic haptotactic flux vector expression.
		res_form (dolfin.Form): The resulting residual form added to the global
			weak formulation.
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
		"""Initalise operator."""
		self.measure = measure
		self.scale_factor = scale_factor
		kin = problem.kinematics

		grad_phi_s = dolfin.grad(phi_s_smooth * rho_s)

		# Q_hapt = h_phi * Phi_c * C_inv * grad_X(phi_s)
		self.Q = h_phi * phi_c * kin.C_inv * grad_phi_s

		# R_hapt = - integral( Q_hapt . grad_X(test) dV )
		self.res_form = -scale_factor * dolfin.dot(self.Q, dolfin.grad(test)) * self.measure
