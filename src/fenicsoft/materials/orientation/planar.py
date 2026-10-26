r"""In-plane fiber direction parametrized by one angle :math:`\theta`.

.. math::
	\mathbf{f}_0(\theta) = \cos\theta\,\mathbf{e}_x + \sin\theta\,\mathbf{e}_y

Unit norm by construction; :math:`\mathbf{f}_0 \otimes \mathbf{f}_0` is :math:`\pi`-periodic in :math:`\theta`
(a fiber has no head or tail). :math:`\theta` is a DG0 unknown solved by
:class:`~fenicsoft.operators.cell.rotation.orientation_change.OrientationChange`.
"""

import math
from typing import Any, Union

import dolfin
import ufl_legacy

ExprType = Union[float, dolfin.Constant, dolfin.Expression, dolfin.Function, ufl_legacy.core.expr.Expr]


def f0_from_theta(theta: ExprType) -> Any:
	r"""Return :math:`\mathbf{f}_0(\theta) = \cos\theta\,\mathbf{e}_x + \sin\theta\,\mathbf{e}_y`.

	Args:
	    theta: In-plane angle (rad).

	Returns:
	    3-component UFL vector, usable as the ``f0`` of an active law.
	"""
	return dolfin.as_vector((dolfin.cos(theta), dolfin.sin(theta), dolfin.Constant(0.0)))


def theta_from_planar_vector(f0_vector: Any) -> Any:
	r"""Return :math:`\theta = \operatorname{atan2}(f_{0,y}, f_{0,x})` for an in-plane ``f0``.

	Uses ``ufl_legacy.atan_2``: ``dolfin`` does not re-export it.

	Args:
	    f0_vector: In-plane unit fiber vector.

	Returns:
	    UFL expression of :math:`\theta`.
	"""
	return ufl_legacy.atan_2(f0_vector[1], f0_vector[0])


def wrapped_theta_degrees(theta: ExprType) -> Any:
	r"""Display angle without the :math:`\theta \equiv \theta + n\pi` branch noise between DG0 cells.

	.. math::
		\theta_{disp} = \tfrac{1}{2}\operatorname{atan2}(\sin 2\theta, \cos 2\theta) \in [0, \pi), \text{ in degrees}

	Display only: the solved :math:`\theta` is not wrapped. One cut remains at :math:`0^\circ / 180^\circ`.

	Args:
	    theta: Raw angle (rad).

	Returns:
	    UFL expression in :math:`[0, 180)` degrees.
	"""
	two_theta = 2.0 * theta
	half_turn = 0.5 * ufl_legacy.atan_2(dolfin.sin(two_theta), dolfin.cos(two_theta))  # in (-pi/2, pi/2] radians
	half_turn_0_to_pi = dolfin.conditional(half_turn < 0.0, half_turn + math.pi, half_turn)
	return half_turn_0_to_pi * (180.0 / math.pi)
