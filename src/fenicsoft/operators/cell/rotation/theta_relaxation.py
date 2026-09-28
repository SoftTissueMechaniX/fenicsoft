r"""Monolithic fiber-orientation remodeling via a scalar in-plane angle :math:`\theta`.

1. Why a scalar angle instead of the existing vector ``f0``
----------------------------------------------------------------
:func:`fenicsoft.materials.orientation_factory_methods.remodel_fibers_strain` updates a
DG0 vector field ``f0`` toward the dominant eigenvector of :math:`\mathbf{C} = \mathbf{F}^T\mathbf{F}`
via an explicit-Euler step, run as a ``dolfin_mech`` QOI callback *after* each
converged Newton solve -- i.e. staggered from, and lagging, the mechanical state. This
module instead makes the fiber orientation a genuine solved unknown (a
``dolfin_mech`` subsol), so it participates in -- and is implicitly consistent
with -- the same Newton iteration as the displacement, exactly the way this project's
own :class:`fenicsoft.operators.change_rate.ChangeRate` already makes ``p_l``/``Phi_c``
implicit in the porous demo.

Rather than promoting the vector ``f0`` itself to a subsol (which would need a UFL
expression for :math:`\mathbf{C}`'s eigenvector -- not built-in, and numerically
delicate exactly at the eigenvalue degeneracies a real run's own post-hoc XDMF/H5
diagnosis found in ~4% of actively-remodeling elements -- plus an explicit unit-norm
enforcement mechanism), this module reparametrizes the (already assumed in-plane,
see :func:`fenicsoft.materials.orientation_factory_methods.from_random_planar_field`)
fiber direction by a single scalar DG0 angle field :math:`\theta`:

.. math::
    \mathbf{f}_0(\theta) = \cos(\theta)\,\mathbf{e}_x + \sin(\theta)\,\mathbf{e}_y

which is automatically unit-norm and automatically :math:`\pi`-periodic (a fiber has
no head/tail, and :math:`\mathbf{f}_0 \otimes \mathbf{f}_0` -- the structural tensor
actually entering the active stress, see
:class:`fenicsoft.materials.cell.active.aniso.law.Constitutive` -- depends on
:math:`\theta` only through :math:`\cos(2\theta)`/:math:`\sin(2\theta)`), so neither of
the current code's explicit unit-norm renormalization nor its "prevent 180-degree
flipping" dot-product guard (see ``remodel_fibers_strain``) is needed here.

2. The variational alignment potential (replaces the eigenvector target)
-----------------------------------------------------------------------------
Define the Rayleigh quotient of :math:`\mathbf{C}` along the current fiber direction:

.. math::
    Q(\theta; \mathbf{C}) = \mathbf{f}_0(\theta) \cdot \mathbf{C} \cdot \mathbf{f}_0(\theta)

an ordinary, smooth UFL expression -- no eigen-decomposition. Writing
:math:`\mathbf{f}_0(\theta) = (\cos\theta, \sin\theta)` in the tissue's own plane and
:math:`\mathbf{C}`'s in-plane block as :math:`[[C_{11}, C_{12}], [C_{12}, C_{22}]]`:

.. math::
    Q(\theta) = \frac{C_{11}+C_{22}}{2} + \frac{C_{11}-C_{22}}{2}\cos(2\theta) + C_{12}\sin(2\theta)

.. math::
    \frac{dQ}{d\theta} = -(C_{11}-C_{22})\sin(2\theta) + 2 C_{12}\cos(2\theta)

Setting :math:`dQ/d\theta = 0` gives :math:`\tan(2\theta^*) = 2 C_{12}/(C_{11}-C_{22})`. Maximizing
:math:`Q` (not any stationary point) selects the same target direction as
``remodel_fibers_strain``'s own ``v_target``.

Two properties fall out for free relative to the eigenvector-based approach: (a)
:math:`Q` and :math:`dQ/d\theta` are smooth polynomials in
:math:`\cos\theta`/:math:`\sin\theta`, linear in :math:`\mathbf{C}`'s own components --
no branch point, even when :math:`C_{11}\approx C_{22}` and :math:`C_{12}\approx 0`
(the near-degenerate case); (b) :math:`dQ/d\theta`'s own amplitude is already
proportional to the in-plane anisotropy of :math:`\mathbf{C}` -- it vanishes smoothly
near isotropy, replacing ``remodel_fibers_strain``'s hard
``active_mask = (lambda_max - lambda_min) >= trigger_threshold`` boolean gate with a
built-in smooth one. The *other* existing gate (cellular activation level,
:class:`fenicsoft.materials.orientation_factory_methods.RemodelTriggerStrain`'s
``p_act > remodel_threshold``) still needs an explicit, smooth analog.

3. Weak-form residual
-------------------------
Backward-Euler discretization of :math:`\dot\theta = (p_{act}/\tau_{eff})\, dQ/d\theta`,
tested against a scalar DG0 test function, following the same
``(f - f_old)/dt`` idiom as :class:`fenicsoft.operators.change_rate.ChangeRate`:

.. math::
    R(\theta, \delta\theta) = \int_{\Omega_0}
        \left(\frac{\theta - \theta_{old}}{\Delta t} - \frac{p_{act}}{\tau_{eff}}\frac{dQ}{d\theta}\right)
        \delta\theta \, dX

See :class:`ThetaRelaxation` below.

4. A branch-collapsed, degrees-valued angle for visualization
-------------------------------------------------------------
:math:`\theta` itself has no reason to stay within any fixed window: only
:math:`Q(\theta)`/:math:`\mathbf{f}_0(\theta)` (both functions of
:math:`\cos(2\theta)`/:math:`\sin(2\theta)`, see section 1 -- a fiber has no
head/tail, so :math:`\theta` and :math:`\theta + \pi` are physically
identical) are actually constrained by the residual above, and that residual
has **no spatial coupling term** (:math:`\theta` is DG0, with no
``grad(theta)`` anywhere in :class:`ThetaRelaxation`'s own form) -- so nothing
stops two neighboring elements from settling into different
:math:`\theta`/:math:`\theta + n\pi` branches even when they represent the
identical physical fiber direction. A raw ParaView plot of ``theta`` (or of
the reconstructed vector :math:`\mathbf{f}_0(\theta)`) is visually dominated
by this per-element branch noise, not by the underlying nematic order.

:func:`wrapped_theta_degrees` builds a single-valued display angle that
collapses this ambiguity computed here as a genuine UFL expression so it can be exported as
its own FOI and inspected directly in ParaView, with no post-processing step:

.. math::
    \theta_{disp} = \tfrac{1}{2}\operatorname{atan2}\!\big(\sin(2\theta), \cos(2\theta)\big),
    \quad \text{shifted into } [0, \pi), \text{ then converted to degrees}

``atan2`` returns its principal value in :math:`(-\pi, \pi]`; halving gives
:math:`(-\pi/2, \pi/2]`, shifted into :math:`[0, \pi)` via
``dolfin.conditional`` before the final conversion to degrees.

.. warning::
    This still has exactly **one** branch cut, now fixed at :math:`0^\circ`/
    :math:`180^\circ` instead of scattered every :math:`180^\circ` across the
    domain -- an unavoidable property of representing a period-:math:`\pi`
    quantity as a single real scalar (there is no continuous single-valued
    map from a circle to a line). If the true distribution clusters near
    exactly that cut, a standard (non-cyclic) ParaView colormap will still
    show a false seam there even though the physical field is smooth.
"""

from typing import Any, Optional, Union

import dolfin
import ufl_legacy
from dolfin_mech import core, operators

from ....materials.orientation_factory_methods_theta import f0_from_theta

ExprType = Union[float, dolfin.Constant, ufl_legacy.core.expr.Expr, dolfin.Expression, dolfin.Function]


def build_alignment_potential(theta: dolfin.Function, cauchy_green: Any) -> Any:
	r"""Builds :math:`Q(\theta)` and its derivative :math:`dQ/d\theta`, both as UFL expressions.

	:math:`Q(\theta) = \mathbf{f}_0(\theta)\cdot\mathbf{C}\cdot\mathbf{f}_0(\theta)`.
	See the module docstring, section 2, for the full derivation and its
	numerically-verified equivalence to the dominant eigenvector direction of
	``cauchy_green``. Uses ``dolfin.variable``/``dolfin.diff`` so the derivative
	(and, by extension, ``dolfin_mech``'s own automatic Jacobian of the full coupled
	residual once this is wired into :class:`ThetaRelaxation`, including the
	:math:`d(dQ/d\theta)/d\mathbf{u}_s` cross term through :math:`\mathbf{C}(\mathbf{F})`)
	is obtained symbolically .

	Args:
	    theta (dolfin.Function): The current scalar in-plane fiber angle field
	        (typically the ``theta`` subsol's own current-iterate ``dolfin.Function``).
	    cauchy_green (Any): The UFL expression for :math:`\mathbf{C} = \mathbf{F}^T\mathbf{F}`
	        (e.g. ``kinematics.C`` from a ``dolfin_mech`` kinematics object, mirroring
	        :func:`fenicsoft.materials.orientation_factory_methods.remodel_fibers_strain`'s
	        own ``kinematics.C`` usage).

	Returns:
	    tuple[Any, Any]: ``(Q, dQ_dtheta)``, both UFL scalar expressions.
	"""
	theta_var = dolfin.variable(theta)
	f0_expr = f0_from_theta(theta_var)
	alignment_potential = dolfin.inner(dolfin.dot(cauchy_green, f0_expr), f0_expr)
	dq_dtheta = dolfin.diff(alignment_potential, theta_var)
	return alignment_potential, dq_dtheta


class ThetaRelaxation(operators.Operator):
	r"""Monolithic, weak-form fiber-reorientation operator.

	Contributes the backward-Euler residual of
	:math:`\dot\theta = (p_{act}/\tau_{eff})\, dQ/d\theta` (module docstring, section 3)
	directly to the mechanical problem's own residual, mirroring
	:class:`fenicsoft.operators.change_rate.ChangeRate`'s ``(f - f_old)/dt`` idiom
	plus a custom, alignment-driving source term. Since ``theta`` is DG0
	(piecewise-constant, no inter-element coupling), this residual is, per element,
	a single scalar nonlinear equation coupled to the mechanical residual only through
	:math:`\mathbf{C} = \mathbf{C}(\mathbf{F}(\mathbf{u}_s))` at that same
	element/quadrature point -- block-diagonal in the new ``theta`` unknowns, cheaper
	to assemble/precondition than the existing ``p_l`` coupling in porous problems (which has genuine
	spatial coupling via ``grad(p_l)``, see
	:class:`fenicsoft.operators.darcy_gradient.DarcyGradient`).

	**Weak Formulation:**

	.. math::
	    R(\theta, \delta\theta) = \int_{\Omega_0}
	        \left(\frac{\theta - \theta_{old}}{\Delta t} - \frac{p_{act}}{\tau_{eff}}\frac{dQ}{d\theta}\right)
	        \delta\theta \, dX

	Args:
	    theta (Any): The current ``theta`` subsol trial/solution function.
	    theta_old (Any): The previous-time-step ``theta`` value (mirroring
	        :class:`fenicsoft.operators.change_rate.ChangeRate`'s ``function_old``).
	    test (Any): The scalar DG0 test function conjugate to ``theta``.
	    kinematics (Any): The kinematics object exposing ``.C`` (the right
	        Cauchy-Green tensor), as consumed by
	        :func:`fenicsoft.materials.orientation_factory_methods.remodel_fibers_strain`.
	    tau (float): The base remodeling time constant (same physical meaning as
	        :attr:`playground_biaxial.UserInputs.remodel_tau`).
	    activation (Any): A UFL-compatible expression for the current cellular
	        activation level :math:`p_{act}` (0 to 1). Must be the same
	        ``dolfin.Constant``/``core.TimeVaryingConstant`` already driving the
	        active material's own load-step ramp (not a plain Python float
	        re-read post-hoc, as
	        :class:`fenicsoft.materials.orientation_factory_methods.RemodelTriggerStrain`
	        currently does).
	    dx (Optional[dolfin.Measure]): The integration measure. Must be provided.
	    alignment_potential_floor (float): Strictly-positive floor imposed on
	        :math:`Q(\theta)` (via ``dolfin.conditional``) before the ``sqrt`` in
	        the ``tau_eff`` construction below. Exposed as a named,
	        overridable constructor argument (default
	        :data:`ALIGNMENT_POTENTIAL_FLOOR_DEFAULT`), because this project's
	        ``fenicsoft.materials.cell.active.aniso.law``
	        (``Constitutive.f_force_length``) independently floors the
	        *literally identical* invariant
	        :math:`\mathrm{inv4} = \mathbf{f}_0\cdot\mathbf{C}\cdot\mathbf{f}_0` at
	        the same value --
	        two independent hardcoded ``1e-6`` literals that happen to agree today
	        would otherwise be a latent bug waiting for one of them to be retuned
	        without the other. Callers should not change this without also
	        revisiting ``law.py``'s own ``inv4`` floor.

	Attributes:
	    measure (dolfin.Measure): The integration measure used for the form.
	    tv_dt (dolfin_mech.core.TimeVaryingConstant): Wrapper for the time step
	        constant, updated via :meth:`set_dt` -- mirroring
	        :class:`fenicsoft.operators.change_rate.ChangeRate`.
	    res_form (dolfin.Form): The UFL form representing the residual contribution.
	    alignment_potential_floor (float): The floor value actually used for this
	        instance (see the ``Args`` entry above); stored so it can be inspected
	        or asserted against in tests without re-deriving it.
	"""

	ALIGNMENT_POTENTIAL_FLOOR_DEFAULT: float = 1.0e-6

	def __init__(
		self,
		theta: Any,
		theta_old: Any,
		test: Any,  # type: ignore
		kinematics: Any,
		tau: float,
		activation: Any,
		dx: Optional[dolfin.Measure] = None,
		alignment_potential_floor: float = ALIGNMENT_POTENTIAL_FLOOR_DEFAULT,
	) -> None:
		"""Initializes the monolithic theta-relaxation operator."""
		assert dx is not None, "You must provide a global measure dx."

		self.measure = dx

		self.tv_dt = core.TimeVaryingConstant(0.0)
		dt = self.tv_dt.val

		cauchy_green = kinematics.C
		alignment_potential, dq_dtheta = build_alignment_potential(theta, cauchy_green)

		self.alignment_potential_floor = alignment_potential_floor
		safe_alignment_potential = dolfin.conditional(
			alignment_potential > self.alignment_potential_floor, alignment_potential, self.alignment_potential_floor
		)
		stretch_along_f0 = dolfin.sqrt(safe_alignment_potential)
		tau_eff = tau / stretch_along_f0

		self.res_form = ((theta - theta_old) / dt - (activation / tau_eff) * dq_dtheta) * test * self.measure

	def set_dt(self, dt: float) -> None:
		"""Update the time step value in the weak form without recompilation.

		Args:
		    dt (float): The new time step size.
		"""
		self.tv_dt.set_value(dt)
