r"""Ramped Dirichlet constraint whose value varies with the coordinates, for ``dolfin_mech`` steps.

``dolfin_mech``'s ``Constraint`` only imposes a spatially uniform ``Constant`` ramped in the normalized step time
:math:`\tau`, :math:`v(\tau) = (1-\tau) v_{ini} + \tau v_{fin}`; ``Problem.add_constraint`` accepts no
coordinate-dependent value. :class:`ExpressionFaceConstraint` is a duck-typed replacement placed directly in
``Step.constraints``: a ``.bc`` plus ``set_value_at_t_step``, ``restore_old_value`` and ``homogenize``.
:func:`add_expression_constraint` is its ``Problem.add_constraint`` counterpart for a facet marker.
Example of use: ``demos/beam_flexion`` (rigid rotation of a beam end).
"""

from typing import Any

import dolfin
from dolfin_mech.core.timevaryingconstant import TimeVaryingConstant

################################################################################


class ExpressionFaceConstraint:
	r"""Dirichlet BC :math:`\mathbf{u} = \tau\, \mathrm{shape}(\mathbf{x})` driven by a ``TimeVaryingConstant``.

	The imposed field must be linear in :math:`\tau` and zero at :math:`\tau = 0`. The Newton solve of
	``dolfin_mech`` is incremental, so the Expression carries the increment ``dtau`` (not :math:`\tau`):
	``tau`` computes the increment, homogenization and rollback, and its value is copied onto ``expression.dtau``.
	For a facet marker, :func:`add_expression_constraint` builds and registers it in one call.

	Example:
	    .. code-block:: python

	        expression = dolfin.Expression("dtau*x[1]", degree=1, dtau=0.0)
	        bc = dolfin.DirichletBC(V.sub(1), expression, boundaries_mf, marker_id)
	        tau = TimeVaryingConstant(val_ini=0.0, val_fin=1.0)
	        problem.steps[k_step].constraints.append(ExpressionFaceConstraint(expression, bc, tau))

	Args:
	    expression: Field :math:`\mathrm{d}\tau\, \mathrm{shape}(\mathbf{x})`, with a ``dtau`` parameter
	        (initialized to ``0.0``).
	    bc: ``dolfin.DirichletBC`` built from ``expression``.
	    tau: Ramp :math:`\tau_{ini} \to \tau_{fin}` of the step; ``val_ini == val_fin`` holds the field fixed.
	        One instance per constraint (not shared: each call advances it).

	Attributes:
	    expression: The ``dolfin.Expression`` behind ``bc``.
	    bc: The ``dolfin.DirichletBC`` read by ``dolfin_mech``.
	    tau: The ramp driving ``expression.dtau``.
	"""

	def __init__(self, expression: dolfin.Expression, bc: dolfin.DirichletBC, tau: TimeVaryingConstant) -> None:
		r"""Store the Expression, its BC and the ramp."""
		self.expression = expression
		self.bc = bc
		self.tau = tau

	def _sync_dtau(self) -> None:
		r"""Copy the current ``tau`` value onto ``expression.dtau``."""
		self.expression.dtau = float(self.tau.val)

	def set_value_at_t_step(self, t_step: float) -> None:
		r"""Set ``dtau`` to the increment :math:`\tau(t_{step}) - \tau_{old}` of the substep to attempt.

		Args:
		    t_step: Normalized step time in :math:`[0, 1]`.
		"""
		self.tau.set_dvalue_at_t_step(t_step)
		self._sync_dtau()

	def restore_old_value(self) -> None:
		r"""Roll back the increment bookkeeping after a substep failed to converge."""
		self.tau.restore_old_value()
		self._sync_dtau()

	def homogenize(self) -> None:
		r"""Set ``dtau = 0`` after the first Newton iteration (called by ``NonlinearSolver.solve``)."""
		self.tau.homogenize()
		self._sync_dtau()


def add_expression_constraint(
	problem: Any,
	function_space: dolfin.FunctionSpace,
	cppcode: str,
	sub_domains: dolfin.MeshFunction,
	sub_domain_id: int,
	k_step: int,
	parameters: dict[str, float] | None = None,
	val: float | None = None,
	val_ini: float | None = None,
	val_fin: float | None = None,
	degree: int = 1,
) -> ExpressionFaceConstraint:
	r"""Impose :math:`u = \tau\, \mathrm{shape}(\mathbf{x})` on the facets ``sub_domain_id`` during step ``k_step``.

	Same call as ``Problem.add_constraint(V=, sub_domains=, sub_domain_id=, val= | val_ini=, val_fin=, k_step=)``,
	with ``function_space`` for ``V`` and ``cppcode`` for the shape. Builds the Expression (``dtau = 0``), its
	``DirichletBC`` and a new ``TimeVaryingConstant`` for :math:`\tau`, then appends the
	:class:`ExpressionFaceConstraint` to ``problem.steps[k_step].constraints``. For another BC form, build an
	:class:`ExpressionFaceConstraint` directly.

	Args:
	    problem: ``dolfin_mech`` problem holding ``steps``.
	    function_space: (Sub)space constrained, e.g. ``problem.displacement_subsol.fs.sub(1)``.
	    cppcode: C++ code of :math:`\mathrm{d}\tau\, \mathrm{shape}(\mathbf{x})` using ``x[i]`` and ``dtau``, e.g.
	        ``"dtau*(w0 + x[1]*(cos(theta0) - 1.0))"``.
	    sub_domains: Facet ``MeshFunction``.
	    sub_domain_id: Marker of the constrained facets.
	    k_step: Index of the step in ``problem.steps``.
	    parameters: Fixed scalar parameters of ``cppcode`` (``dtau`` excluded), e.g. ``{"w0": 0.1}``.
	    val: :math:`\tau` held fixed over the step (exclusive with ``val_ini``/``val_fin``).
	    val_ini: :math:`\tau` at ``t_step = 0``.
	    val_fin: :math:`\tau` at ``t_step = 1``.
	    degree: Degree of the Expression (match ``function_space``).

	Returns:
	    The constraint appended to the step.
	"""
	expression = dolfin.Expression(cppcode, degree=degree, dtau=0.0, **(parameters or {}))
	bc = dolfin.DirichletBC(function_space, expression, sub_domains, sub_domain_id)
	tau = TimeVaryingConstant(val=val, val_ini=val_ini, val_fin=val_fin)
	constraint = ExpressionFaceConstraint(expression, bc, tau)
	problem.steps[k_step].constraints.append(constraint)
	return constraint
