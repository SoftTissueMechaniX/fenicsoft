r"""Fiber reorientation :math:`R_\theta`: an angle relaxing toward the main stretch direction.

The fiber angle :math:`\theta` (DG0) is solved with the mechanics. The alignment potential is the Rayleigh
quotient of :math:`\mathbf{C}`, maximal along its dominant eigenvector (no eigen-decomposition needed):

.. math::
	Q(\theta) = \mathbf{f}_0(\theta) \cdot \mathbf{C}\,\mathbf{f}_0(\theta), \qquad
	\dot\theta = \frac{p_{act}}{\tau_{eff}} \frac{\partial Q}{\partial\theta}, \qquad
	\tau_{eff} = \frac{\tau}{\sqrt{\max(Q, Q_{floor})}}

Backward Euler, with the row scale :math:`s`:

.. math::
	R_\theta = s \int_{\Omega_0} \Big(\frac{\theta - \theta^n}{\Delta t}
	- \frac{p_{act}}{\tau_{eff}} \frac{\partial Q}{\partial\theta}\Big)\, \delta\theta \, \mathrm{d}V

:math:`\partial Q / \partial\theta` vanishes smoothly when :math:`\mathbf{C}` is isotropic in the plane.

3D, :math:`\mathbf{f}_0(\theta, \phi)`: one instance per angle; each ``f0_builder`` holds the other angle
fixed (not differentiated), and the two residuals sum to the coupled relaxation.

.. code-block:: python

	op_theta = OrientationChange(angle=theta, ..., f0_builder=lambda th: f0_from_theta_phi(th, phi))
	op_phi = OrientationChange(angle=phi, ..., f0_builder=lambda ph: f0_from_theta_phi(theta, ph))
"""

from typing import Any, Callable, Optional, Union

import dolfin
import ufl_legacy
from dolfin_mech import core, operators

from ....materials.orientation.planar import f0_from_theta
from ....ufl_functions import floored

ExprType = Union[float, dolfin.Constant, ufl_legacy.core.expr.Expr, dolfin.Expression, dolfin.Function]


def build_alignment_potential(
	angle: dolfin.Function,
	cauchy_green: Any,
	f0_builder: Callable[[Any], Any] = f0_from_theta,
) -> Any:
	r"""Return :math:`(Q, \partial Q / \partial\alpha)`.

	:math:`Q = \mathbf{f}_0(\alpha) \cdot \mathbf{C}\,\mathbf{f}_0(\alpha)`.

	The derivative is symbolic (``dolfin.diff``), so the Jacobian keeps the :math:`\mathbf{u}` cross term.

	Args:
	    angle: Angle :math:`\alpha` solved for (``theta`` or ``phi``).
	    cauchy_green: :math:`\mathbf{C}`.
	    f0_builder: :math:`\alpha \mapsto \mathbf{f}_0`; any other angle enters as a plain expression.

	Returns:
	    ``(Q, dQ_dangle)`` UFL expressions.
	"""
	angle_var = dolfin.variable(angle)
	f0_expr = f0_builder(angle_var)
	alignment_potential = dolfin.inner(dolfin.dot(cauchy_green, f0_expr), f0_expr)
	dq_dangle = dolfin.diff(alignment_potential, angle_var)
	return alignment_potential, dq_dangle


class OrientationChange(operators.Operator):
	r"""Residual :math:`R_\theta` of one fiber angle (module docstring).

	Register it per step (``problem.add_operator(op, k_step=k)``): ``dolfin_mech`` calls :meth:`set_dt` on step
	operators only. Registered globally, it keeps :math:`\Delta t = 0` and the rate term
	:math:`(\theta - \theta^n)/\Delta t` divides by zero.

	On a 2D mesh, pass ``f0_builder=functools.partial(f0_from_theta, dim=2)`` (the default builds a 3-vector).

	Args:
	    angle: Angle :math:`\theta` (current iterate).
	    angle_old: :math:`\theta^n`.
	    test: DG0 test function :math:`\delta\theta`.
	    kinematics: Kinematics exposing ``C``.
	    tau: Remodeling time :math:`\tau` (shared by both angles in 3D).
	    activation: :math:`p_{act}`, the constant that drives the active law.
	    dx: Integration measure (required).
	    alignment_potential_floor: :math:`Q_{floor}`; keep it equal to the :math:`I_4` floor of the active law.
	    f0_builder: :math:`\theta \mapsto \mathbf{f}_0`; default: in-plane
	        :func:`~fenicsoft.materials.orientation.planar.f0_from_theta`.
	    scale_factor: Row scale :math:`s`.

	Attributes:
	    measure: Integration measure.
	    tv_dt: :math:`\Delta t`, updated by :meth:`set_dt` (0 until then).
	    res_form: Residual form.
	    alignment_potential_floor: :math:`Q_{floor}`.
	    scale_factor: :math:`s`.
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
		r"""Build the residual form (:math:`\Delta t = 0` until :meth:`set_dt`)."""
		assert dx is not None, "You must provide a global measure dx."

		self.measure = dx

		self.tv_dt = core.TimeVaryingConstant(0.0)
		dt = self.tv_dt.val

		cauchy_green = kinematics.C
		alignment_potential, dq_dangle = build_alignment_potential(angle, cauchy_green, f0_builder)

		self.alignment_potential_floor = alignment_potential_floor
		safe_alignment_potential = floored(alignment_potential, self.alignment_potential_floor)
		stretch_along_f0 = dolfin.sqrt(safe_alignment_potential)
		tau_eff = tau / stretch_along_f0

		self.scale_factor = scale_factor
		self.res_form = (
			scale_factor * ((angle - angle_old) / dt - (activation / tau_eff) * dq_dangle) * test * self.measure
		)

	def set_dt(self, dt: float) -> None:
		r"""Update :math:`\Delta t` in the form without recompilation.

		Args:
		    dt: Time step.
		"""
		self.tv_dt.set_value(dt)
