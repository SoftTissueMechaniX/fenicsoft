r"""Monolithic fiber-orientation remodeling via a single scalar relaxation angle.

1. Why a scalar angle instead of the existing vector ``f0``
----------------------------------------------------------------
:func:`fenicsoft.materials.orientation.generic.remodel_fibers_strain` updates a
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
see :func:`fenicsoft.materials.orientation.generic.from_random_planar_field`)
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
:class:`fenicsoft.materials.orientation.generic.RemodelTriggerStrain`'s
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

See :class:`OrientationChange` below.

4. A branch-collapsed, degrees-valued angle for visualization
-------------------------------------------------------------
:math:`\theta` itself has no reason to stay within any fixed window: only
:math:`Q(\theta)`/:math:`\mathbf{f}_0(\theta)` (both functions of
:math:`\cos(2\theta)`/:math:`\sin(2\theta)`, see section 1 -- a fiber has no
head/tail, so :math:`\theta` and :math:`\theta + \pi` are physically
identical) are actually constrained by the residual above, and that residual
has **no spatial coupling term** (:math:`\theta` is DG0, with no
``grad(theta)`` anywhere in :class:`OrientationChange`'s own form) -- so nothing
stops two neighboring elements from settling into different
:math:`\theta`/:math:`\theta + n\pi` branches even when they represent the
identical physical fiber direction. A raw ParaView plot of ``theta`` (or of
the reconstructed vector :math:`\mathbf{f}_0(\theta)`) is visually dominated
by this per-element branch noise, not by the underlying nematic order.

:func:`fenicsoft.materials.orientation.planar.wrapped_theta_degrees` builds a
single-valued display angle that collapses this ambiguity computed as a genuine
UFL expression so it can be exported as its own FOI and inspected directly in
ParaView, with no post-processing step -- see that function's own docstring for
the exact formula and its one unavoidable branch cut.

5. The 3D case: two coupled angles, two operator instances
------------------------------------------------------------
.. warning::
    **A full 3D fiber direction needs two coupled angles, not one.** This
    class only ever solves a *single* scalar angle equation (sections 1-3
    above). The purely in-plane case
    (:func:`fenicsoft.materials.orientation.planar.f0_from_theta`, the default
    ``f0_builder`` below) needs exactly one such equation, since a 2D unit
    vector has exactly one degree of freedom. A genuine 3D fiber direction

    .. math::
        \mathbf{f}_0(\theta, \phi) = \big(\cos\theta \sin\phi,\ \sin\theta \sin\phi,\ \cos\phi\big)

    (see :mod:`fenicsoft.materials.orientation.spherical`) has *two* degrees
    of freedom instead. This project used to cover that case with a
    dedicated, monolithic ``SphericalRelaxation`` operator, duplicating this
    class's own machinery to jointly solve both angles in one coupled
    residual. That duplication has since been removed: a spherical
    relaxation is exactly the *sum* of two single-angle relaxations of the
    kind this class already implements, so it is obtained by constructing
    :class:`OrientationChange` **twice** per (marker, step) instead -- once
    with ``angle=theta`` and once with ``angle=phi`` -- rather than by a
    separate 3D-specific class.

    Precisely: with the same Rayleigh-quotient alignment potential as
    section 2 above, now over both angles,

    .. math::
        Q(\theta, \phi; \mathbf{C}) = \mathbf{f}_0(\theta,\phi) \cdot \mathbf{C} \cdot \mathbf{f}_0(\theta,\phi),

    maximizing :math:`Q` needs *both* partial derivatives to vanish,
    :math:`\partial Q/\partial\theta = \partial Q/\partial\phi = 0`, so the
    single backward-Euler relaxation ODE of section 3 becomes a *coupled
    pair*:

    .. math::
        \dot\theta = \frac{p_{act}}{\tau_{eff}} \frac{\partial Q}{\partial\theta}, \qquad
        \dot\phi   = \frac{p_{act}}{\tau_{eff}} \frac{\partial Q}{\partial\phi}.

    Each :class:`OrientationChange` instance recovers exactly one of these two
    partials, via its own ``f0_builder`` argument: ``dolfin.diff`` (inside
    :func:`build_alignment_potential`) only ever differentiates the single
    ``dolfin.variable``-wrapped ``angle`` it is handed, so

    .. code-block:: python

        from fenicsoft.materials.orientation.spherical import f0_from_theta_phi

        op_theta = OrientationChange(
            angle=theta,
            angle_old=theta_old,
            test=theta_test,
            kinematics=kinematics,
            tau=tau,
            activation=activation,
            dx=dx,
            f0_builder=lambda th: f0_from_theta_phi(th, phi),
        )
        op_phi = OrientationChange(
            angle=phi,
            angle_old=phi_old,
            test=phi_test,
            kinematics=kinematics,
            tau=tau,
            activation=activation,
            dx=dx,
            f0_builder=lambda ph: f0_from_theta_phi(theta, ph),
        )

    yields :math:`\partial Q/\partial\theta` at fixed :math:`\phi` from
    ``op_theta``, and :math:`\partial Q/\partial\phi` at fixed :math:`\theta`
    from ``op_phi`` -- ``phi``/``theta`` above are plain, undifferentiated UFL
    expressions (typically the other angle's own current subsol function),
    never wrapped in their own ``dolfin.variable``. Both residuals are tested
    against their *own* subsol's test function (``theta_test``/``phi_test``,
    living on the same mixed function space) and simply summed once
    ``dolfin_mech`` assembles every operator registered via
    ``problem.add_operator(...)`` -- exactly the "one form per equation,
    contributes to exactly the rows it should" pattern this project's own
    vector-valued ``HyperElasticity`` already relies on. Two
    ``OrientationChange`` calls per (marker, step) therefore reproduce a
    coupled 3D relaxation exactly, termwise identical to what the removed
    monolithic operator assembled -- there is no approximation introduced by
    this split, only the ordinary within-Newton-iteration lag of reading the
    *other* angle's current iterate when building each instance's own
    ``f0_builder``.
"""

from typing import Any, Callable, Optional, Union

import dolfin
import ufl_legacy
from dolfin_mech import core, operators

from ....materials.orientation.planar import f0_from_theta

ExprType = Union[float, dolfin.Constant, ufl_legacy.core.expr.Expr, dolfin.Expression, dolfin.Function]


def build_alignment_potential(
	angle: dolfin.Function,
	cauchy_green: Any,
	f0_builder: Callable[[Any], Any] = f0_from_theta,
) -> Any:
	r"""Builds the alignment potential and its derivative with respect to a single angle.

	:math:`Q = \mathbf{f}_0\cdot\mathbf{C}\cdot\mathbf{f}_0`, where :math:`\mathbf{f}_0`
	is built by ``f0_builder`` from ``angle`` alone (any other angle a 3D
	``f0_builder`` needs -- see the module docstring, section 5 -- must already be
	baked into it as a plain, undifferentiated UFL expression). See the module
	docstring, section 2, for the full derivation and its numerically-verified
	equivalence to the dominant eigenvector direction of ``cauchy_green`` in the
	default, purely in-plane case. Uses ``dolfin.variable``/``dolfin.diff`` so the
	derivative (and, by extension, ``dolfin_mech``'s own automatic Jacobian of the
	full coupled residual once this is wired into :class:`OrientationChange`,
	including the :math:`d(dQ/d\theta)/d\mathbf{u}_s` cross term through
	:math:`\mathbf{C}(\mathbf{F})`) is obtained symbolically.

	Args:
	    angle (dolfin.Function): The current scalar angle field being solved for
	        (typically a ``dolfin_mech`` subsol's own current-iterate
	        ``dolfin.Function`` -- ``theta`` or ``phi``).
	    cauchy_green (Any): The UFL expression for :math:`\mathbf{C} = \mathbf{F}^T\mathbf{F}`
	        (e.g. ``kinematics.C`` from a ``dolfin_mech`` kinematics object, mirroring
	        :func:`fenicsoft.materials.orientation.generic.remodel_fibers_strain`'s
	        own ``kinematics.C`` usage).
	    f0_builder (Callable[[Any], Any]): Builds the UFL fiber-direction vector
	        from the (``dolfin.variable``-wrapped) ``angle``. Defaults to
	        :func:`fenicsoft.materials.orientation.planar.f0_from_theta` (the purely
	        in-plane, single-angle case). Pass a closure over
	        :func:`fenicsoft.materials.orientation.spherical.f0_from_theta_phi` with
	        the *other* angle fixed to solve the 3D case -- see the module
	        docstring, section 5.

	Returns:
	    tuple[Any, Any]: ``(Q, dQ_dangle)``, both UFL scalar expressions.
	"""
	angle_var = dolfin.variable(angle)
	f0_expr = f0_builder(angle_var)
	alignment_potential = dolfin.inner(dolfin.dot(cauchy_green, f0_expr), f0_expr)
	dq_dangle = dolfin.diff(alignment_potential, angle_var)
	return alignment_potential, dq_dangle


class OrientationChange(operators.Operator):
	r"""Monolithic, weak-form fiber-reorientation operator, for a single relaxation angle.

	Contributes the backward-Euler residual of
	:math:`\dot\theta = (p_{act}/\tau_{eff})\, dQ/d\theta` (module docstring, section 3)
	directly to the mechanical problem's own residual, mirroring
	:class:`fenicsoft.operators.change_rate.ChangeRate`'s ``(f - f_old)/dt`` idiom
	plus a custom, alignment-driving source term. Since the angle is DG0
	(piecewise-constant, no inter-element coupling), this residual is, per element,
	a single scalar nonlinear equation coupled to the mechanical residual only through
	:math:`\mathbf{C} = \mathbf{C}(\mathbf{F}(\mathbf{u}_s))` at that same
	element/quadrature point -- block-diagonal in the new angle unknown, cheaper
	to assemble/precondition than the existing ``p_l`` coupling in porous problems (which has genuine
	spatial coupling via ``grad(p_l)``, see
	:class:`fenicsoft.operators.darcy_gradient.DarcyGradient`).

	.. warning::
	    A full 3D fiber direction needs **two** instances of this class, not one --
	    see the module docstring, section 5, for the full explanation, the coupled
	    :math:`(\theta,\phi)` equations this replaces a dedicated 3D operator for,
	    and the ``f0_builder`` wiring that makes each instance solve exactly one of
	    the two coupled partial derivatives.

	**Weak Formulation:**

	.. math::
	    R(\theta, \delta\theta) = \int_{\Omega_0}
	        \left(\frac{\theta - \theta_{old}}{\Delta t} - \frac{p_{act}}{\tau_{eff}}\frac{dQ}{d\theta}\right)
	        \delta\theta \, dX

	Args:
	    angle (Any): The current relaxation-angle subsol trial/solution function
	        (``theta`` or ``phi``).
	    angle_old (Any): The previous-time-step value of ``angle`` (mirroring
	        :class:`fenicsoft.operators.change_rate.ChangeRate`'s ``function_old``).
	    test (Any): The scalar DG0 test function conjugate to ``angle``.
	    kinematics (Any): The kinematics object exposing ``.C`` (the right
	        Cauchy-Green tensor), as consumed by
	        :func:`fenicsoft.materials.orientation.generic.remodel_fibers_strain`.
	    tau (float): The base remodeling time constant (same physical meaning as
	        :attr:`playground_biaxial.UserInputs.remodel_tau`). In the 3D case
	        (module docstring, section 5) the same ``tau`` should be shared by
	        both the ``theta`` and ``phi`` instances -- there is no physical
	        reason for the two angles to relax at different rates, since both
	        are just coordinates of the same underlying vector relaxation.
	    activation (Any): A UFL-compatible expression for the current cellular
	        activation level :math:`p_{act}` (0 to 1). Must be the same
	        ``dolfin.Constant``/``core.TimeVaryingConstant`` already driving the
	        active material's own load-step ramp (not a plain Python float
	        re-read post-hoc, as
	        :class:`fenicsoft.materials.orientation.generic.RemodelTriggerStrain`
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
	    f0_builder (Callable[[Any], Any]): Forwarded to
	        :func:`build_alignment_potential`. Defaults to
	        :func:`fenicsoft.materials.orientation.planar.f0_from_theta` (the
	        purely in-plane, single-angle case). See the module docstring,
	        section 5, for the 3D, two-instance usage.
	    scale_factor (float): Multiplies the whole residual contribution. Defaults to
	        ``1.0`` (backward compatible with every existing caller). Lets a caller
	        inject a block-specific normalization constant directly at the operator
	        level, e.g. to make this term's magnitude consistent with a
	        nondimensionalized problem's other residual blocks.

	Attributes:
	    measure (dolfin.Measure): The integration measure used for the form.
	    tv_dt (dolfin_mech.core.TimeVaryingConstant): Wrapper for the time step
	        constant, updated via :meth:`set_dt` -- mirroring
	        :class:`fenicsoft.operators.change_rate.ChangeRate`.
	    res_form (dolfin.Form): The UFL form representing the residual contribution.
	    alignment_potential_floor (float): The floor value actually used for this
	        instance (see the ``Args`` entry above); stored so it can be inspected
	        or asserted against in tests without re-deriving it.
	    scale_factor (float): The scale factor actually used for this instance; stored so
	        it can be inspected or asserted against in tests.
	"""

	ALIGNMENT_POTENTIAL_FLOOR_DEFAULT: float = 1.0e-6

	def __init__(
		self,
		angle: Any,
		angle_old: Any,
		test: Any,  # type: ignore
		kinematics: Any,
		tau: float,
		activation: Any,
		dx: Optional[dolfin.Measure] = None,
		alignment_potential_floor: float = ALIGNMENT_POTENTIAL_FLOOR_DEFAULT,
		f0_builder: Callable[[Any], Any] = f0_from_theta,
		scale_factor: float = 1.0,
	) -> None:
		"""Initializes the monolithic single-angle orientation-change operator."""
		assert dx is not None, "You must provide a global measure dx."

		self.measure = dx

		self.tv_dt = core.TimeVaryingConstant(0.0)
		dt = self.tv_dt.val

		cauchy_green = kinematics.C
		alignment_potential, dq_dangle = build_alignment_potential(angle, cauchy_green, f0_builder)

		self.alignment_potential_floor = alignment_potential_floor
		safe_alignment_potential = dolfin.conditional(
			alignment_potential > self.alignment_potential_floor, alignment_potential, self.alignment_potential_floor
		)
		stretch_along_f0 = dolfin.sqrt(safe_alignment_potential)
		tau_eff = tau / stretch_along_f0

		self.scale_factor = scale_factor
		self.res_form = (
			scale_factor * ((angle - angle_old) / dt - (activation / tau_eff) * dq_dangle) * test * self.measure
		)

	def set_dt(self, dt: float) -> None:
		"""Update the time step value in the weak form without recompilation.

		Args:
		    dt (float): The new time step size.
		"""
		self.tv_dt.set_value(dt)
