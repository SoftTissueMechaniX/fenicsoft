r"""Monolithic 3D fiber-orientation remodeling via two coupled scalar angles :math:`(\theta, \phi)`.

The 3D generalization of ``theta_relaxation.py``: see
``orientation_factory_methods_spherical``'s module docstring for the full geometric
picture (parametrization, head/tail symmetry, direct isotropic seeding). This module
carries the alignment-potential and weak-form-residual machinery of
``theta_relaxation.build_alignment_potential``/``ThetaRelaxation`` over to the
two-angle case.

**What changes vs. the 2D operator, precisely.** :math:`Q(\theta,\phi;\mathbf{C}) =
\mathbf{f}_0(\theta,\phi)\cdot\mathbf{C}\cdot\mathbf{f}_0(\theta,\phi)` is exactly the
same Rayleigh quotient, just with the 3D :math:`\mathbf{f}_0(\theta,\phi)`. Maximizing
it now needs *both* partial derivatives to vanish,
:math:`\partial Q/\partial\theta = \partial Q/\partial\phi = 0`, so the single
backward-Euler relaxation ODE becomes a *coupled pair*:

.. math::
    \dot\theta = \frac{p_{act}}{\tau_{eff}} \frac{\partial Q}{\partial\theta}, \qquad
    \dot\phi   = \frac{p_{act}}{\tau_{eff}} \frac{\partial Q}{\partial\phi}

tested against the two subsols' own test functions :math:`\delta\theta`,
:math:`\delta\phi`, and summed into a single UFL residual form -- exactly the way a
vector-valued (rather than scalar) unknown's residual would be assembled, just written
out as two named scalar components instead of one indexed vector one. This still
requires **no** eigen-decomposition and **no** explicit unit-norm enforcement, for the
same reasons given in the 2D module's own docstring, section 1-2: :math:`\mathbf{f}_0`
stays unit-norm by construction at every :math:`(\theta,\phi)`, and :math:`Q` is a
smooth polynomial in :math:`\cos\theta,\sin\theta,\cos\phi,\sin\phi` -- no branch point
even at the near-degenerate/near-isotropic-:math:`\mathbf{C}` limit.

**Coupling structure.** Unlike a spatially-coupled PDE (e.g. this project's own
``DarcyGradient``, which has genuine ``grad(p_l)`` spatial coupling), the
:math:`(\theta,\phi)` coupling here is purely *local*: at a given element/quadrature
point, :math:`\partial Q/\partial\theta` depends on that same point's :math:`\phi` (and
vice versa) through :math:`\mathbf{f}_0(\theta,\phi)`, but never on a neighboring
element's :math:`(\theta,\phi)`. The combined residual is therefore still
block-diagonal *across elements*, only 2x2 (rather than 1x1) *within* each element's own
theta/phi block -- still much cheaper than the mechanical displacement's own genuinely
spatially-coupled block.
"""

from typing import Any, Optional, Tuple, Union

import dolfin
import ufl_legacy
from dolfin_mech import core, operators

from ....materials.orientation_factory_methods_spherical import f0_from_theta_phi

ExprType = Union[float, dolfin.Constant, ufl_legacy.core.expr.Expr, dolfin.Expression, dolfin.Function]


def build_alignment_potential_spherical(
	theta: dolfin.Function, phi: dolfin.Function, cauchy_green: Any
) -> Tuple[Any, Any, Any]:
	r"""Builds :math:`Q(\theta,\phi)` and both of its partial derivatives, as UFL expressions.

	:math:`Q = \mathbf{f}_0(\theta,\phi)\cdot\mathbf{C}\cdot\mathbf{f}_0(\theta,\phi)`. Uses
	``dolfin.variable``/``dolfin.diff`` on *both* angles simultaneously (each wrapped in
	its own ``dolfin.variable`` so the two partials are independent), exactly mirroring
	``theta_relaxation.build_alignment_potential``'s single-angle version -- including
	the automatic, symbolic propagation into ``dolfin_mech``'s own coupled Jacobian
	(now with four cross terms per element instead of one:
	:math:`d(\partial Q/\partial\theta)/d\mathbf{u}_s`,
	:math:`d(\partial Q/\partial\theta)/d\phi`,
	:math:`d(\partial Q/\partial\phi)/d\mathbf{u}_s`,
	:math:`d(\partial Q/\partial\phi)/d\theta`).

	Args:
	    theta (dolfin.Function): Current azimuthal-angle subsol iterate.
	    phi (dolfin.Function): Current polar-angle subsol iterate.
	    cauchy_green (Any): UFL expression for :math:`\mathbf{C} = \mathbf{F}^T\mathbf{F}`.

	Returns:
	    Tuple[Any, Any, Any]: ``(Q, dQ_dtheta, dQ_dphi)``, all UFL scalar expressions.
	"""
	theta_var = dolfin.variable(theta)
	phi_var = dolfin.variable(phi)
	f0_expr = f0_from_theta_phi(theta_var, phi_var)
	alignment_potential = dolfin.inner(dolfin.dot(cauchy_green, f0_expr), f0_expr)
	dq_dtheta = dolfin.diff(alignment_potential, theta_var)
	dq_dphi = dolfin.diff(alignment_potential, phi_var)
	return alignment_potential, dq_dtheta, dq_dphi


class SphericalRelaxation(operators.Operator):
	r"""Monolithic, weak-form 3D fiber-reorientation operator, coupling :math:`\theta` and :math:`\phi`.

	Contributes the backward-Euler residual of the coupled pair
	:math:`\dot\theta = (p_{act}/\tau_{eff})\,\partial Q/\partial\theta`,
	:math:`\dot\phi = (p_{act}/\tau_{eff})\,\partial Q/\partial\phi`
	(module docstring) directly to the mechanical problem's own residual, exactly the
	way ``theta_relaxation.ThetaRelaxation`` did for the single-angle case -- just with
	one extra scalar equation, and both test functions folded into a single summed
	residual form (see the ``Attributes`` entry for ``res_form`` below).

	**Weak formulation:**

	.. math::
	    R(\theta,\phi,\delta\theta,\delta\phi) = \int_{\Omega_0} \Big[
	        \Big(\frac{\theta-\theta_{old}}{\Delta t} -
	        \frac{p_{act}}{\tau_{eff}}\frac{\partial Q}{\partial\theta}\Big)\delta\theta
	        + \Big(\frac{\phi-\phi_{old}}{\Delta t} -
	        \frac{p_{act}}{\tau_{eff}}\frac{\partial Q}{\partial\phi}\Big)\delta\phi
	    \Big]\, dX

	:math:`\tau_{eff}` uses the *same* floored, stretch-scaled construction as
	``ThetaRelaxation`` (same rationale: shared, hardcoded-in-two-places floor with
	``fenicsoft.materials.cell.active.aniso.law``'s own ``inv4`` floor -- see that
	class's own docstring for the full explanation, unchanged here).

	Args:
	    theta (Any): Current ``theta`` subsol trial/solution function.
	    phi (Any): Current ``phi`` subsol trial/solution function.
	    theta_old (Any): Previous-time-step ``theta``.
	    phi_old (Any): Previous-time-step ``phi``.
	    theta_test (Any): Scalar DG0 test function conjugate to ``theta``.
	    phi_test (Any): Scalar DG0 test function conjugate to ``phi``.
	    kinematics (Any): Kinematics object exposing ``.C``.
	    tau (float): Base remodeling time constant (same meaning/value as
	        ``UserInputs.remodel_tau``; shared between both angles -- there is no
	        physical reason for :math:`\theta` and :math:`\phi` to relax at different
	        rates, since both are just coordinates of the same underlying vector
	        relaxation).
	    activation (Any): Same cellular-activation UFL expression consumed by
	        ``ThetaRelaxation``.
	    dx (Optional[dolfin.Measure]): Integration measure. Must be provided.
	    alignment_potential_floor (float): Same role/default as
	        ``ThetaRelaxation.alignment_potential_floor`` -- see that class's own
	        docstring for the full rationale (shared floor with ``law.py``'s ``inv4``).

	Attributes:
	    measure (dolfin.Measure): Integration measure.
	    tv_dt (dolfin_mech.core.TimeVaryingConstant): Time-step wrapper, updated via
	        :meth:`set_dt`.
	    res_form (dolfin.Form): The *combined* residual contribution -- the sum of the
	        theta-equation form (tested against ``theta_test``) and the phi-equation
	        form (tested against ``phi_test``). Because ``theta_test``/``phi_test`` are
	        each nonzero only on their own subsol's block of the mixed test space (they
	        come from different subsols' ``dsubtest``), summing them into one UFL form
	        and handing it to ``dolfin_mech`` as a single ``res_form`` is equivalent to
	        registering two separate operators, one per equation -- exactly the same
	        "one form, contributes to exactly the rows it should" pattern
	        ``HyperElasticity`` already relies on for its own vector-valued
	        ``disp_test``. Kept as one class (rather than two) so ``tau_eff`` (which
	        both equations share) is computed once, not twice.
	    alignment_potential_floor (float): The floor value actually used.
	"""

	ALIGNMENT_POTENTIAL_FLOOR_DEFAULT: float = 1.0e-6

	def __init__(
		self,
		theta: Any,
		phi: Any,
		theta_old: Any,
		phi_old: Any,
		theta_test: Any,
		phi_test: Any,
		kinematics: Any,
		tau: float,
		activation: Any,
		dx: Optional[dolfin.Measure] = None,
		alignment_potential_floor: float = ALIGNMENT_POTENTIAL_FLOOR_DEFAULT,
	) -> None:
		"""Initializes the monolithic (theta, phi) spherical-relaxation operator."""
		assert dx is not None, "You must provide a global measure dx."

		self.measure = dx

		self.tv_dt = core.TimeVaryingConstant(0.0)
		dt = self.tv_dt.val

		cauchy_green = kinematics.C
		alignment_potential, dq_dtheta, dq_dphi = build_alignment_potential_spherical(theta, phi, cauchy_green)

		self.alignment_potential_floor = alignment_potential_floor
		safe_alignment_potential = dolfin.conditional(
			alignment_potential > self.alignment_potential_floor, alignment_potential, self.alignment_potential_floor
		)
		stretch_along_f0 = dolfin.sqrt(safe_alignment_potential)
		tau_eff = tau / stretch_along_f0

		theta_residual = ((theta - theta_old) / dt - (activation / tau_eff) * dq_dtheta) * theta_test
		phi_residual = ((phi - phi_old) / dt - (activation / tau_eff) * dq_dphi) * phi_test

		self.res_form = (theta_residual + phi_residual) * self.measure

	def set_dt(self, dt: float) -> None:
		"""Update the time step value in the weak form without recompilation.

		Args:
		    dt (float): The new time step size.
		"""
		self.tv_dt.set_value(dt)
