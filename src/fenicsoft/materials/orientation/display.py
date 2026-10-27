# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            27-10-2026         #
# ----------------------------------- #

r"""Orientation diagnostics for ParaView: current fiber, tilt out of a plane, order parameter.

Complements :mod:`.spherical` (``canonical_theta_phi_degrees``, ``wrapped_theta_degrees``), which describe the
*reference* angles :math:`(\theta, \varphi)`. The angle to an axis :math:`\mathbf a` is
:func:`~.generic.fiber_reorientation_angle` (``f_reference=a``, ``in_degrees=True``). All are head/tail symmetric
(:math:`\mathbf f \to -\mathbf f` invariant) and use ``atan2`` (no ``acos``/``asin`` domain issue):

.. math::
	\mathbf f = \frac{\mathbf F \mathbf f_0}{\|\mathbf F \mathbf f_0\|}, \qquad
	\gamma_{\mathbf a} = \operatorname{atan2}\big(\|\mathbf f - (\mathbf f\cdot\mathbf a)\mathbf a\|,\
	|\mathbf f\cdot\mathbf a|\big), \qquad
	\beta_{\mathbf n} = 90° - \gamma_{\mathbf n}, \qquad
	S_{\mathbf a} = \tfrac{3}{2}(\mathbf f\cdot\mathbf a)^2 - \tfrac{1}{2}

:math:`\gamma_{\mathbf a} \in [0, 90°]`: angle to the axis :math:`\mathbf a` (0: aligned).
:math:`\beta_{\mathbf n} \in [0, 90°]`: tilt out of the plane of normal :math:`\mathbf n` (0: fiber in the plane).
:math:`S_{\mathbf a} \in [-\frac12, 1]`, averaged over a region: 1 all aligned with :math:`\mathbf a`, 0 isotropic,
:math:`-\frac12` all orthogonal to :math:`\mathbf a` (with :math:`\mathbf a = \mathbf n`: all in the plane).
"""

from typing import Any

import dolfin

from .generic import fiber_reorientation_angle, from_vector


def current_direction(kinematics: Any, f0: Any) -> Any:
	r""":math:`\mathbf f = \mathbf F\mathbf f_0 / \|\mathbf F\mathbf f_0\|` (fiber pushed to the current configuration).

	Args:
	    kinematics: Object exposing ``F``.
	    f0: Unit reference direction (UFL vector).

	Returns:
	    UFL unit vector (:func:`~.generic.from_vector`).
	"""
	return from_vector(kinematics.F * f0)


def tilt_degrees(direction: Any, normal: Any) -> Any:
	r"""Tilt :math:`\beta_{\mathbf n} = 90° - \gamma_{\mathbf n}` out of the plane of unit normal :math:`\mathbf n`.

	Args:
	    direction: Unit vector :math:`\mathbf f`.
	    normal: Unit normal :math:`\mathbf n` (e.g. ``dolfin.Constant((0, 0, 1))``).

	Returns:
	    UFL scalar in :math:`[0, 90]` degrees.
	"""
	return 90.0 - fiber_reorientation_angle(direction, normal, in_degrees=True)


def order_parameter(direction: Any, axis: Any) -> Any:
	r""":math:`S_{\mathbf a} = \frac32(\mathbf f\cdot\mathbf a)^2 - \frac12` (average it for the regional order).

	Args:
	    direction: Unit vector :math:`\mathbf f`.
	    axis: Unit vector :math:`\mathbf a`.

	Returns:
	    UFL scalar in :math:`[-1/2, 1]`.
	"""
	return 1.5 * dolfin.inner(direction, axis) ** 2 - 0.5
