r"""3D fiber direction parametrized by two angles :math:`(\theta, \phi)`.

.. math::
	\mathbf{f}_0(\theta, \phi) = (\cos\theta \sin\phi,\ \sin\theta \sin\phi,\ \cos\phi)

:math:`\theta`: azimuth; :math:`\phi`: polar angle from :math:`\mathbf{e}_z`. Unit norm by construction.
Head/tail symmetry: :math:`\mathbf{f}_0(\theta, \phi) = -\mathbf{f}_0(\theta + \pi, \pi - \phi)`;
:math:`\theta` is undefined at the poles.

.. warning::
	Convention opposite to :func:`fenicsoft.materials.orientation.generic.from_spherical_angles`, where
	:math:`\theta` is the *polar* angle and :math:`\phi` the azimuth. Here :math:`\theta` is the azimuth (it
	extends the in-plane angle of :mod:`~fenicsoft.materials.orientation.planar`: ``f0_from_theta_phi(theta, pi/2)``
	is ``planar.f0_from_theta(theta)``). Equivalence (radians):
	``f0_from_theta_phi(theta, phi) == generic.from_spherical_angles(phi, theta, in_degrees=False)``.

Each angle is solved by its own
:class:`~fenicsoft.operators.cell.rotation.orientation_change.OrientationChange` instance (see that module).
"""

import math
from typing import Any, Tuple, Union

import dolfin
import numpy as np
import ufl_legacy

from fenicsoft.materials.orientation import planar as planar_mod

ExprType = Union[float, dolfin.Constant, dolfin.Expression, dolfin.Function, ufl_legacy.core.expr.Expr]


def f0_from_theta_phi(theta: ExprType, phi: ExprType) -> Any:
	r"""Return :math:`\mathbf{f}_0(\theta, \phi)` (module docstring).

	Args:
	    theta: Azimuth :math:`\theta` (rad).
	    phi: Polar angle :math:`\phi` (rad).

	Returns:
	    3-component UFL vector, usable as the ``f0`` of an active law.
	"""
	return dolfin.as_vector(
		(
			dolfin.cos(theta) * dolfin.sin(phi),
			dolfin.sin(theta) * dolfin.sin(phi),
			dolfin.cos(phi),
		)
	)


def theta_phi_from_vector(f0_vector: Any) -> Tuple[Any, Any]:
	r"""Return :math:`\theta = \operatorname{atan2}(f_{0,y}, f_{0,x})`, :math:`\phi = \arccos f_{0,z}` (unit ``f0``).

	Args:
	    f0_vector: Unit fiber vector.

	Returns:
	    ``(theta, phi)`` UFL expressions.
	"""
	theta = ufl_legacy.atan_2(f0_vector[1], f0_vector[0])
	phi = dolfin.acos(f0_vector[2])
	return theta, phi


def sample_isotropic_theta_phi_dg0(
	mesh: dolfin.Mesh, seed: int = 0, family: str = "DG", degree: int = 0
) -> Tuple[dolfin.Function, dolfin.Function]:
	r"""Per-cell isotropic draw of :math:`(\theta, \phi)`, uniform on the sphere.

	.. math::
		\theta \sim \mathcal{U}[0, 2\pi), \qquad \phi = \arccos u, \quad u \sim \mathcal{U}[-1, 1]

	(a uniform :math:`\phi` would cluster at the poles). Each cell draws from ``seed + global cell index``,
	so the field does not depend on the MPI partition. All local cells (ghosts included) are visited and only
	the owned dofs are written; the unowned ones are set by ``apply``.

	Args:
	    mesh: Mesh.
	    seed: Base seed.
	    family: Cell-wise constant family (``"DG"``).
	    degree: Must be 0.

	Returns:
	    ``(theta, phi)`` DG0 functions.

	Raises:
	    ValueError: If ``degree != 0``.
	"""
	if degree != 0:
		raise ValueError(f"sample_isotropic_theta_phi_dg0 only supports degree=0 (cell-wise constant), got {degree}.")

	space = dolfin.FunctionSpace(mesh, family, degree)
	theta_fun = dolfin.Function(space)
	phi_fun = dolfin.Function(space)

	theta_vec = theta_fun.vector()
	phi_vec = phi_fun.vector()
	full_theta = theta_vec.get_local()
	full_phi = phi_vec.get_local()
	dofmap = space.dofmap()
	# Loop over all local cells, ghosts included: ``dolfin.cells(mesh)`` only visits the regular ones, while
	# a DG0 dof may be owned by the process that only ghosts its cell. Dofs past the local vector are unowned.
	cell_dofs = np.array([dofmap.cell_dofs(local_i)[0] for local_i in range(mesh.num_cells())])  # one dof per cell
	for local_i in np.flatnonzero(cell_dofs < full_theta.size):
		rng = np.random.default_rng(seed + int(dolfin.Cell(mesh, int(local_i)).global_index()))
		full_theta[cell_dofs[local_i]] = rng.uniform(0.0, 2.0 * math.pi)
		full_phi[cell_dofs[local_i]] = math.acos(rng.uniform(-1.0, 1.0))
	theta_vec.set_local(full_theta)
	phi_vec.set_local(full_phi)
	theta_vec.apply("insert")
	phi_vec.apply("insert")

	return theta_fun, phi_fun


def _wrap_to_0_2pi(angle: ExprType) -> Any:
	r"""Wrap an angle into :math:`[0, 2\pi)` with :math:`\operatorname{atan2}(\sin, \cos)` (UFL has no ``floor``).

	Args:
	    angle: Angle (rad).

	Returns:
	    UFL expression in :math:`[0, 2\pi)`.
	"""
	principal = ufl_legacy.atan_2(dolfin.sin(angle), dolfin.cos(angle))  # in (-pi, pi]
	return dolfin.conditional(principal < 0.0, principal + 2.0 * math.pi, principal)


def canonical_theta_phi(theta: ExprType, phi: ExprType) -> Tuple[Any, Any]:
	r"""Display representative of :math:`\pm\mathbf{f}_0`, upper hemisphere.

	:math:`\phi_{disp} \in [0, \pi/2]`, :math:`\theta_{disp} \in [0, 2\pi)`.

	Maps :math:`(\theta, \phi) \to (\theta + \pi, \pi - \phi)` in the lower hemisphere. Display only: the solved
	angles are not wrapped. A cut remains at the equator, plus the :math:`\theta = 0` coordinate cut.

	Args:
	    theta: Raw azimuth (rad).
	    phi: Raw polar angle (rad).

	Returns:
	    ``(theta_disp, phi_disp)`` in radians.
	"""
	two_pi = 2.0 * math.pi

	phi_mod = _wrap_to_0_2pi(phi)  # in [0, 2*pi)
	phi_needs_reflection = phi_mod > math.pi
	phi_principal = dolfin.conditional(phi_needs_reflection, two_pi - phi_mod, phi_mod)  # in [0, pi]

	theta_mod = _wrap_to_0_2pi(theta)  # in [0, 2*pi)
	theta_principal = dolfin.conditional(phi_needs_reflection, theta_mod + math.pi, theta_mod)

	in_lower_hemisphere = phi_principal > (math.pi / 2.0)
	phi_disp = dolfin.conditional(in_lower_hemisphere, math.pi - phi_principal, phi_principal)
	theta_shifted = dolfin.conditional(in_lower_hemisphere, theta_principal + math.pi, theta_principal)
	theta_disp = _wrap_to_0_2pi(theta_shifted)  # re-wrap into [0, 2*pi)

	return theta_disp, phi_disp


def canonical_theta_phi_degrees(theta: ExprType, phi: ExprType) -> Tuple[Any, Any]:
	r""":func:`canonical_theta_phi` in degrees, in :math:`[0, 360) \times [0, 90]`.

	Args:
	    theta: Raw azimuth (rad).
	    phi: Raw polar angle (rad).

	Returns:
	    ``(theta_disp_deg, phi_disp_deg)``.
	"""
	theta_disp, phi_disp = canonical_theta_phi(theta, phi)
	to_deg = 180.0 / math.pi
	return theta_disp * to_deg, phi_disp * to_deg


def wrapped_theta_degrees(theta: ExprType) -> Any:
	r"""In-plane axis angle in :math:`[0, 180)` degrees, ignoring :math:`\phi`.

	:func:`fenicsoft.materials.orientation.planar.wrapped_theta_degrees` applied to :math:`\theta`; meant for a slice
	of a nearly planar region. The sign of the out-of-plane tilt is lost.

	Args:
	    theta: Raw azimuth (rad).

	Returns:
	    UFL expression in degrees.
	"""
	return planar_mod.wrapped_theta_degrees(theta)
