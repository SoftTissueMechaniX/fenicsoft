r"""Ramped Dirichlet constraint whose value varies with the coordinates, for ``dolfin_mech`` steps.

``dolfin_mech``'s ``Constraint`` only imposes a spatially uniform ``Constant`` ramped in the normalized step time
:math:`\tau`, :math:`v(\tau) = (1-\tau) v_{ini} + \tau v_{fin}`; ``Problem.add_constraint`` accepts no
coordinate-dependent value. :class:`ExpressionFaceConstraint` is a duck-typed replacement placed directly in
``Step.constraints``: a ``.bc`` plus ``set_value_at_t_step``, ``restore_old_value`` and ``homogenize``.
"""

from typing import Any

import dolfin
from dolfin_mech.core.timevaryingconstant import TimeVaryingConstant

################################################################################


class ExpressionFaceConstraint:
	r"""Dirichlet BC :math:`\mathbf{u} = \tau\, \mathrm{shape}(\mathbf{x})` from a ``dolfin.Expression``.

	The imposed field must be linear in :math:`\tau` and zero at :math:`\tau = 0`. The Newton solve of
	``dolfin_mech`` is incremental, so the Expression carries the increment ``dtau`` (not :math:`\tau`). An internal
	``TimeVaryingConstant`` computes the increment, homogenization and rollback; its value is copied onto ``dtau``.

	Args:
	    function_space: (Sub)space constrained, e.g. ``problem.displacement_subsol.fs.sub(1)``.
	    cppcode: C++ code of the field using ``x[i]`` and ``dtau`` (bound here, not in ``spatial_kwargs``), e.g.
	        ``"dtau*(w0 + x[1]*(cos(theta0) - 1.0))"``.
	    spatial_kwargs: Fixed scalar parameters of ``cppcode``, compiled once (new instance if they change).
	    sub_domain: ``SubDomain`` where the BC applies (exclusive with ``sub_domains``/``sub_domain_id``).
	    sub_domains: Facet ``MeshFunction``; requires ``sub_domain_id``.
	    sub_domain_id: Marker of the constrained facets in ``sub_domains``.
	    tau_ini: :math:`\tau` at ``t_step = 0`` of the step.
	    tau_fin: :math:`\tau` at ``t_step = 1``; ``tau_ini == tau_fin`` holds the field fixed.
	    degree: Degree of the Expression (match the function space).
	    method: BC search method (``"topological"``, ``"geometric"``, ``"pointwise"``); ``None``: dolfin default.

	Attributes:
	    bc: The ``dolfin.DirichletBC`` read by ``dolfin_mech``.
	    expression: The ``dolfin.Expression`` behind ``bc`` (inspection).

	Raises:
	    AssertionError: If not exactly one of ``sub_domain`` or (``sub_domains``, ``sub_domain_id``) is given.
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
		r"""Build the ramp driver, the compiled Expression (``dtau = 0``) and the BC."""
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
		r"""Copy the current ``TimeVaryingConstant`` value onto ``expression.dtau``."""
		self.expression.dtau = float(self._tau.val)

	def set_value_at_t_step(self, t_step: float) -> None:
		r"""Set ``dtau`` to the increment :math:`\tau(t_{step}) - \tau_{old}` of the substep to attempt.

		Args:
		    t_step: Normalized step time in :math:`[0, 1]`.
		"""
		self._tau.set_dvalue_at_t_step(t_step)
		self._sync_dtau()

	def restore_old_value(self) -> None:
		r"""Roll back the increment bookkeeping after a substep failed to converge."""
		self._tau.restore_old_value()
		self._sync_dtau()

	def homogenize(self) -> None:
		r"""Set ``dtau = 0`` after the first Newton iteration (called by ``NonlinearSolver.solve``)."""
		self._tau.homogenize()
		self._sync_dtau()
