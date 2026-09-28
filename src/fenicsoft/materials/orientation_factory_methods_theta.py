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

import math
from typing import Any, Union

import dolfin
import ufl_legacy

ExprType = Union[float, dolfin.Constant, dolfin.Expression, dolfin.Function, ufl_legacy.core.expr.Expr]


def f0_from_theta(theta: ExprType) -> Any:
	r"""Builds the in-plane unit fiber-direction vector from a scalar angle.

	.. math::
	    \mathbf{f}_0(\theta) = \cos(\theta)\,\mathbf{e}_x + \sin(\theta)\,\mathbf{e}_y

	Automatically unit-norm and :math:`\pi`-periodic (see the module docstring,
	section 1) -- no separate normalization or 180-degree-flip guard is needed,
	unlike the vector-``f0`` approach in
	:func:`fenicsoft.materials.orientation_factory_methods.remodel_fibers_strain`.

	Args:
	    theta (ExprType): The scalar in-plane fiber angle, in radians. Typically a
	        ``dolfin_mech`` subsol's own ``dolfin.Function`` (see
	        :class:`ThetaRelaxation`), a ``dolfin.variable``-wrapped copy of one (for
	        symbolic differentiation, see :func:`build_alignment_potential`), or any
	        other UFL-compatible scalar expression.

	Returns:
	    Any: A 3-component UFL vector expression, suitable for direct use as
	    ``fenicsoft.materials.cell.active.aniso.law.Parameters.f0`` (typed
	    ``UflExpr`` there, not ``dolfin.Function`` -- so this is a drop-in
	    replacement at that interface, requiring no change to the active
	    material law itself).
	"""
	return dolfin.as_vector((dolfin.cos(theta), dolfin.sin(theta), dolfin.Constant(0.0)))


def theta_from_planar_vector(f0_vector: Any) -> Any:
	r"""Recovers the scalar in-plane angle :math:`\theta` from an existing planar unit vector field.

	For initializing the ``theta`` subsol from
	:func:`fenicsoft.materials.orientation_factory_methods.from_random_planar_field`'s
	output (or any other pre-existing planar ``f0``).

	.. math::
	    \theta = \operatorname{atan2}(f_{0,y}, f_{0,x})

	Args:
	    f0_vector (Any): A 3-component (or 2-component) UFL/``dolfin`` expression for
	        an existing, already-planar unit fiber vector.

	Returns:
	    Any: A UFL scalar expression for :math:`\theta`.

	.. note::
	    This is only meaningful for genuinely in-plane ``f0`` (z-component
	    negligible), consistent with the existing function above.

	.. note::
	    **Real-run fix**: ``dolfin`` (2019.2.0.dev0) does not re-export the
	    two-argument arctangent at its own top level -- ``dolfin.atan_2`` raises
	    ``AttributeError`` (only the one-argument ``dolfin.atan`` is re-exported).
	    The underlying symbolic package is still available directly, though:
	    dolfin's own internals import from a top-level ``ufl_legacy`` package
	    (confirmed by a real traceback going through
	    ``dolfin/fem/formmanipulations.py`` -> ``ufl_legacy.formoperators``), which
	    *does* expose the standard UFL ``atan_2`` two-argument arctangent -- used
	    directly here instead of going through ``dolfin``'s own (incomplete)
	    re-export.
	"""
	return ufl_legacy.atan_2(f0_vector[1], f0_vector[0])


def wrapped_theta_degrees(theta: ExprType) -> Any:
	r"""Collapses the ``theta`` vs. ``theta + pi`` ambiguity into a single-valued display angle, in degrees.

	See the module docstring, section 4, for the full motivation (why a raw
	``theta``/reconstructed-``f0`` ParaView plot is dominated by per-element
	branch noise rather than the true nematic order) and the exact formula
	this implements:

	.. math::
	    \theta_{disp} = \tfrac{1}{2}\operatorname{atan2}\!\big(\sin(2\theta), \cos(2\theta)\big),
	    \quad \text{shifted into } [0, \pi), \text{ then converted to degrees}

	Built from :math:`\cos(2\theta)`/:math:`\sin(2\theta)` (via ``atan2``) rather
	than from ``theta`` directly, so it is completely insensitive to which
	:math:`\theta + n\pi` branch the solved field happens to sit in at any given
	element -- two elements with identical physical fiber direction always map
	to the exact same output here, unlike a raw ``theta`` (or ``theta`` modulo an
	arbitrary fixed multiple of :math:`2\pi`) plot.

	Meant purely for visualization/diagnostics (registered as its own FOI, see
	``playground_biaxial_theta.set_weak_form_and_bcs``) -- the genuine solved
	unknown remains the raw, unwrapped ``theta`` subsol (used as-is for
	checkpointing and for every weak-form/QOI computation elsewhere in this
	demo); this function never replaces it, only adds a display-friendly
	derived quantity alongside it.

	Args:
	    theta (ExprType): The scalar in-plane fiber angle, in radians (typically
	        ``problem.theta_subsol.subfunc`` or ``problem.theta_initial`` -- any
	        UFL-compatible scalar expression works).

	Returns:
	    Any: A UFL scalar expression, in :math:`[0, 180)` degrees, with no
	    :math:`\theta` vs. :math:`\theta + \pi` ambiguity.

	.. warning::
	    Still has exactly one branch cut, at :math:`0^\circ`/:math:`180^\circ` --
	    see the module docstring, section 4, for why this is unavoidable for any
	    single-valued representation of a period-:math:`\pi` quantity, and for
	    the artifact-free ``cos(2*theta)``/``sin(2*theta)`` fallback whenever
	    the region of interest happens to sit near that cut.
	"""
	two_theta = 2.0 * theta
	half_turn = 0.5 * ufl_legacy.atan_2(dolfin.sin(two_theta), dolfin.cos(two_theta))  # in (-pi/2, pi/2] radians
	half_turn_0_to_pi = dolfin.conditional(half_turn < 0.0, half_turn + math.pi, half_turn)
	return half_turn_0_to_pi * (180.0 / math.pi)
