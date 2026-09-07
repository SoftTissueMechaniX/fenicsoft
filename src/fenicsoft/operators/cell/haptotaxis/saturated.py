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


class SaturatedHaptotaxisFlux(dolfin_mech.operators.Operator):
	r"""Operator representing the physically limited haptotactic flux of cells.

	This class models the directed migration of cells towards higher substrate
	gradients, while explicitly enforcing a physical limit on how closely cells
	can pack together (steric saturation).

	The haptotactic velocity is scaled down by a saturation multiplier calculated
	as (1.0 - (current_concentration / max_concentration)). As the local cellular
	density approaches the maximum allowed threshold, this multiplier smoothly
	reduces the migration speed to zero. This physically represents a fully
	congested porous matrix where cells can no longer advance.

	The haptotactic flux is defined as:

	.. math::
		\mathbf{Q}_{\text{hapt}} = h_{\phi} * sat * \Phi_c \mathbf{C}^{-1} \nabla_X () \frac{\phi_{s0}}{J} \rho_s )

	where :math:`\Phi_c` is the cellular volume fraction in the reference configuration,
	:math:`h_{\phi}` is the haptotactic sensitivity, and :math:`\phi_s = \phi_{s0}/J`
	is the current solid fraction. :math:`\left(1-\frac{\Phi_c}{\Phi_{c_{max}}}\right)`

	.. note::
		**Solver Safety & Anti-Diffusion Prevention:**
			In standard Finite Element Methods, minor numerical oscillations can
			temporarily push the concentration slightly above the maximum physical
			limit. If evaluated purely mathematically, the saturation multiplier
			would become negative. This creates a highly unstable 'anti-diffusion'
			effect (cells repelling the gradient and moving backwards), which rapidly
			causes the Newton solver to crash.

			To guarantee stability, this operator uses a FEniCS conditional statement
			to strictly clip the saturation multiplier at a minimum of 0.0. If the
			cell fraction exceeds the maximum limit, the advection flux is simply
			switched off, allowing other operators (like diffusion or apoptosis)
			to naturally dissipate the congestion.

	Parameters:
		phi_c (dolfin.Function):The cellular volume fraction (reference).
		phi_s_0 (dolfin.Function or dolfin.Constant or float):The initial solid volume fraction.
		rho_s (dolfin.Function or dolfin.Constant or float):The solid density.
		problem (dolfin_mech.problems.MechanicsProblem): The mechanics problem container providing
		   kinematics (notably :math:`J` and :math:`\mathbf{C}^{-1}`).
		h_phi (float or dolfin.Constant): The haptotactic sensitivity coefficient.
		phi_c_max: The absolute maximum allowable cellular volume fraction.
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
		phi_c_max: float | dolfin.Constant | dolfin.Function,
		test: Any,
		measure: dolfin.Measure,
		scale_factor: float = 1.0,
	) -> None:
		"""Initalise operator."""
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
	r"""Operator representing saturated haptotaxis using a smoothed substrate field.

	This class provides the same physical limits and solver safeguards as
	`SaturatedHaptotaxisFlux`, but calculates the substrate gradient using a
	continuously smoothed projection field. This avoids the disruptive gradient
	discontinuities that occur when evaluating the raw kinematics Jacobian over
	discrete finite elements.

	The haptotactic velocity is scaled by a clamped saturation multiplier to
	ensure that cells stop migrating once the local space is fully occupied,
	completely preventing numerical anti-diffusion crashes.

	.. math::
		\mathbf{Q}_{hapt} = h_{\phi} * sat * \Phi_c \mathbf{C}^{-1} \nabla_X (\tilde{\phi}_s \rho_s)

	where :math:`\tilde{\phi}_s` is the continuously smoothed substrate volume
	fraction (computed monolithically via :class:`SubstrateProjection`), acting as
	a stable surrogate for :math:`\phi_{s0} / J`. :math:`\left(1-\frac{\Phi_c}{\Phi_{c_{max}}}\right)`

	.. note::
		**Combined Stability:**
			This operator offers maximum robustness by combining two safeguards:
			1. The `phi_s_smooth` variable prevents infinite spikes caused by
			differentiating discrete Jacobian discontinuities during large strains.
			2. The conditional saturation clamp prevents negative advection fluxes
			caused by localized numerical overshoots above the maximum cell density.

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
		phi_c_max: The absolute maximum allowable cellular volume fraction.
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
		phi_c_max: float | dolfin.Constant | dolfin.Function,
		test: Any,
		measure: dolfin.Measure,
		scale_factor: float = 1.0,
	) -> None:
		"""Initalise operator."""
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
