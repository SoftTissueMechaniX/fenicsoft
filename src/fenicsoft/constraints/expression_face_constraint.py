r"""A coordinate-continuous, ramped Dirichlet constraint for ``dolfin_mech``.

``dolfin_mech.core.constraint.Constraint`` wraps a single ``dolfin.DirichletBC``
together with a :class:`dolfin_mech.core.timevaryingconstant.TimeVaryingConstant`:
the boundary value is a plain scalar or vector ``dolfin.Constant`` that is
*spatially uniform* over the whole constrained (sub)domain and ramps linearly
in the step's normalized time :math:`\tau`,

.. math::

    v(\tau) = (1 - \tau)\, v_{ini} + \tau\, v_{fin}.

There is no public API to make that value vary continuously over the
constrained facets/subdomain as a function of the query point's coordinates
(e.g. a ``lambda x: ...``) -- ``Problem.add_constraint`` only ever forwards to
``Constraint.__init__``, which only accepts ``float``/``int`` (or plain
lists/arrays for vector constants), asserted with an exact ``type(...) in
(...)`` check.

This module provides :class:`ExpressionFaceConstraint`, a minimal duck-typed
alternative with the same public interface ``dolfin_mech``'s own time
integrator and nonlinear solver expect from anything placed directly into
``dolfin_mech.core.step.Step.constraints`` (bypassing
``Problem.add_constraint`` entirely): a ``.bc`` attribute holding a real
``dolfin.DirichletBC``, plus ``set_value_at_t_step``, ``restore_old_value``
and ``homogenize`` methods. See the class docstring's "Mechanism" section for
why these four members, specifically, are required, and how this class
reuses ``TimeVaryingConstant`` itself (rather than reimplementing its
increment bookkeeping) to stay correct.
"""

from typing import Any

import dolfin
from dolfin_mech.core.timevaryingconstant import TimeVaryingConstant

################################################################################


class ExpressionFaceConstraint:
	r"""Ramped, coordinate-continuous Dirichlet constraint for ``dolfin_mech``.

	Builds one ``dolfin.DirichletBC`` from a ``dolfin.Expression`` instead of
	a uniform ``dolfin.Constant``, so the imposed value can genuinely vary
	over the constrained facets as a function of the physical coordinates
	:math:`(x_0, x_1, x_2)`, while still ramping in time exactly like a
	normal ``Constraint`` and remaining a drop-in element of
	``dolfin_mech.core.step.Step.constraints`` / ``Problem.constraints``.

	Mechanism:
		``dolfin_mech.core.nonlinearsolver.NonlinearSolver`` solves for the
		Newton *increment* :math:`\delta\mathbf{u}`, not the absolute
		solution. Concretely, per substep, ``dolfin_mech.core.timeintegrator.
		TimeIntegrator.integrate`` calls ``constraint.set_value_at_t_step(t_step)``
		exactly once, *before* the nonlinear solve; ``NonlinearSolver.solve``
		then calls ``constraint.homogenize()`` once per substep, on the
		second and subsequent Newton iterations only (so the first iteration
		of a substep applies the actual increment, jumping the solution onto
		the new boundary value, while later iterations of the *same* substep
		correct around an already-BC-satisfying state and must not re-apply
		it); and, if the substep fails to converge,
		``constraint.restore_old_value()`` is called before a retry at a
		smaller ``dt``. Every one of ``self.constraints`` (built from
		``problem.constraints + step.constraints``) is also read through its
		``.bc`` attribute alone, directly by
		``dolfin.assemble_system(..., bcs=[c.bc for c in self.constraints], ...)``.

		A plain ``Constraint`` delegates exactly this behavior to
		``TimeVaryingConstant``, whose ``set_dvalue_at_t_step`` sets the
		wrapped ``dolfin.Constant`` to :math:`v(\tau_{cur}) - v(\tau_{old})`
		(the increment since the *last* call, not the absolute ramped
		value), and whose ``homogenize``/``restore_old_value`` operate on
		that same bookkeeping. Reimplementing this correctly for a
		genuinely position-dependent field would mean tracking, and
		correctly reverting, a full spatial "old field" -- easy to get
		subtly wrong. This class avoids that entirely: because the target
		field used by this demo is linear in the ramp (``val_ini`` is always
		the zero field, see
		:func:`~fenicsoft.analytics.beam_bending.rigid_cross_section_point_displacement`
		and its use in ``playground_hill_type_flexion.set_weak_form_and_bcs``),
		the increment of ``tau * shape(x)`` between two values of ``tau`` is
		exactly ``(tau_cur - tau_old) * shape(x)`` -- i.e. precisely the
		scalar increment a plain ``TimeVaryingConstant`` already computes for
		``tau`` alone, times the (time-invariant) spatial shape. This class
		therefore holds one internal ``TimeVaryingConstant`` purely as that
		scalar increment/homogenize/restore *calculator*, and after every
		call to it, copies its current numeric value onto the compiled
		``dolfin.Expression``'s ``dtau`` parameter via plain attribute
		assignment (``self.expression.dtau = ...``) -- the standard,
		unambiguous way to update a compiled ``Expression``'s runtime
		parameters in ``dolfin`` (the same mechanism behind the classic
		``u_D.t = t`` pattern for time-dependent expressions). This delegates
		all of the increment/rollback *bookkeeping* to already-tested
		``dolfin_mech`` code, while only the final float value is copied
		across -- no reliance on ``dolfin.Constant`` identity-sharing between
		the two objects.

	Attributes:
		bc (dolfin.DirichletBC): The underlying Dirichlet condition, built
			from the coordinate-continuous ``dolfin.Expression``. This is the
			only attribute ``dolfin_mech``'s assembly step reads.
		expression (dolfin.Expression): The live expression backing ``bc``;
			exposed mainly for debugging/inspection.

	Args:
		function_space (dolfin.FunctionSpace): The (sub)space the constraint
			applies to, e.g. ``problem.displacement_subsol.fs.sub(1)``.
		cppcode (str): Raw C++ expression code for the spatial shape,
			referencing ``x[0]``/``x[1]``/``x[2]`` and the scalar ramp
			variable ``dtau`` (bound automatically by this class -- do not
			pass ``dtau`` in ``spatial_kwargs``). For example,
			``"dtau*(w0 + x[1]*(cos(theta0) - 1.0))"``.
		spatial_kwargs (dict[str, float]): Fixed (non-ramped) scalar
			parameters referenced by ``cppcode``, e.g. ``{"w0": 0.012,
			"theta0": 0.0872}``. These are baked into the compiled expression
			at construction time; build a new instance if they change (e.g.
			between end faces, or if the analytical target itself changes).
		sub_domain (dolfin.SubDomain | None): A ``SubDomain`` identifying
			where the BC applies. Mutually exclusive with
			``sub_domains``/``sub_domain_id``. Defaults to ``None``.
		sub_domains (dolfin.MeshFunction | None): A facet ``MeshFunction``.
			Requires ``sub_domain_id``. Mutually exclusive with
			``sub_domain``. Defaults to ``None``.
		sub_domain_id (int | None): The marker value within ``sub_domains``
			identifying the facets to constrain. Defaults to ``None``.
		tau_ini (float): Ramp start value, applied at ``t_step=0`` of
			whichever step this constraint is registered on. Defaults to
			``0.0``.
		tau_fin (float): Ramp end value, applied at ``t_step=1``. Pass
			``tau_ini == tau_fin`` (e.g. both ``1.0``) for a step that holds
			the field fixed at its already-reached value, mirroring a plain
			``Constraint``'s ``val=...`` (as opposed to ``val_ini``/
			``val_fin``) behavior. Defaults to ``1.0``.
		degree (int): Interpolation/quadrature degree passed to
			``dolfin.Expression``; should match the target function space's
			degree. Defaults to ``1``.
		method (str | None): FEniCS BC search method (``"topological"``,
			``"geometric"``, ``"pointwise"``). Defaults to ``None`` (dolfin's
			own default, ``"topological"``).

	Raises:
		AssertionError: If neither, or both, of ``sub_domain`` and
			(``sub_domains``, ``sub_domain_id``) are provided.
	"""

	def __init__(
		self,
		function_space: dolfin.FunctionSpace,
		cppcode: str,
		spatial_kwargs: dict[str, float],
		sub_domain: Any | None = None,
		sub_domains: Any | None = None,
		sub_domain_id: int | None = None,
		tau_ini: float = 0.0,
		tau_fin: float = 1.0,
		degree: int = 1,
		method: str | None = None,
	) -> None:
		"""Initializes the ramp driver, the compiled Expression, and the DirichletBC."""
		assert (sub_domain is not None) != (
			sub_domains is not None and sub_domain_id is not None
		), "Must provide exactly one of `sub_domain` or (`sub_domains` and `sub_domain_id`). Aborting."

		# `TimeVaryingConstant` is reused purely as the scalar increment/
		# homogenize/restore *calculator* for `dtau` -- see the class
		# docstring's "Mechanism" section. Its own internal `dolfin.Constant`
		# (`self._tau.val`) is not shared with the Expression below; instead,
		# `dtau` starts at a plain-float placeholder (0.0) and is kept in
		# sync via ordinary attribute assignment after every call into
		# `self._tau` (see `_sync_dtau`).
		self._tau = TimeVaryingConstant(val_ini=tau_ini, val_fin=tau_fin)

		self.expression = dolfin.Expression(cppcode, degree=degree, dtau=0.0, **spatial_kwargs)

		if sub_domain is not None:
			bc_args = (function_space, self.expression, sub_domain)
		else:
			bc_args = (function_space, self.expression, sub_domains, sub_domain_id)

		self.bc = dolfin.DirichletBC(*bc_args, method) if method is not None else dolfin.DirichletBC(*bc_args)

	def _sync_dtau(self) -> None:
		"""Copies ``TimeVaryingConstant``'s current scalar value onto the compiled Expression.

		``self._tau.val`` is a ``dolfin.Constant``; ``float(...)`` reads its
		current numeric value, which is then written onto the compiled
		``dolfin.Expression``'s ``dtau`` parameter via plain attribute
		assignment -- the standard ``dolfin`` idiom for updating a compiled
		Expression's runtime parameters (e.g. the classic ``u_D.t = t``
		pattern), applied here instead of relying on ``dolfin.Constant``
		identity-sharing between the two objects.
		"""
		self.expression.dtau = float(self._tau.val)

	def set_value_at_t_step(self, t_step: float) -> None:
		r"""Updates the live increment ``dtau`` for the substep about to be attempted.

		Delegates to ``TimeVaryingConstant.set_dvalue_at_t_step``, which sets
		its wrapped ``dolfin.Constant`` to :math:`\tau(t_{step}) -
		\tau_{old}` (the increment since the previous call), not the
		absolute ramped value -- see the class docstring's "Mechanism"
		section for why this, and not the absolute value, is what
		``dolfin_mech``'s incremental Newton solve requires -- then syncs
		that value onto the compiled Expression (see :meth:`_sync_dtau`).

		Args:
			t_step (float): Normalized step progress, in :math:`[0, 1]`.
		"""
		self._tau.set_dvalue_at_t_step(t_step)
		self._sync_dtau()

	def restore_old_value(self) -> None:
		"""Rolls the increment bookkeeping back after a substep failed to converge.

		Delegates to ``TimeVaryingConstant.restore_old_value``, which only
		rewinds the internal ``val_cur``/``val_old`` bookkeeping (not
		``self._tau.val`` itself) so that the *next*
		``set_value_at_t_step`` call computes a correct increment from
		where the simulation actually is. No assembly happens between a
		failed substep and that next call, so the compiled Expression's
		current ``dtau`` is harmlessly stale in the meantime; it is synced
		again regardless, for defensive consistency.
		"""
		self._tau.restore_old_value()
		self._sync_dtau()

	def homogenize(self) -> None:
		"""Zeroes ``dtau`` so later Newton iterations of the same substep add no further increment.

		Delegates to ``TimeVaryingConstant.homogenize``, then syncs the
		resulting zero onto the compiled Expression. Called once per
		substep by ``NonlinearSolver.solve``, after the first Newton
		iteration has already applied the actual increment -- see the class
		docstring's "Mechanism" section.
		"""
		self._tau.homogenize()
		self._sync_dtau()
