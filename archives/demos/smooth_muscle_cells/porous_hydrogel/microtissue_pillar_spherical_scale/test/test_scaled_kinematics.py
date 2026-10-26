"""Unit tests for :class:`ScaledKinematics`.

Status:
	Provisional -- see ``src/characteristic_scales.py``'s own module docstring. Run explicitly,
	e.g. ``pytest demos/smooth_muscle_cells/porous_hydrogel/microtissue_pillar_spherical_scale/test``,
	since this folder is outside the project's own ``testpaths = ["tests"]``.

Mirrors ``test_pillar_interior_identity_scale_factor.py``'s own fixture/assembly style. The
reference deformation gradient is always built by hand (``dolfin.Identity(3) + dolfin.grad(U)``)
rather than by importing ``dolfin_mech.kinematics.Kinematics``, so this test file has no
dependency on ``dolfin_mech`` itself.
"""

import dolfin
import pytest
from scaled_kinematics import ScaledKinematics


@pytest.fixture
def cube_vector_space() -> tuple:  # type: ignore
	"""Provide a minimal 3D FEniCS setup for kinematics testing.

	Returns:
	    tuple: (mesh, vector_function_space)
	"""
	mesh = dolfin.UnitCubeMesh(2, 2, 2)
	space = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	return mesh, space


@pytest.mark.parametrize("bad_length_scale", [0.0, -1.0, -1e-6])
def test_length_scale_must_be_strictly_positive(cube_vector_space: tuple, bad_length_scale: float) -> None:  # type: ignore
	"""length_scale <= 0 raises ValueError -- a non-positive characteristic length is nonsensical.

	Args:
	    cube_vector_space: Fixture providing the mesh/space.
	    bad_length_scale: A non-positive value that must be rejected.
	"""
	_, space = cube_vector_space
	u = dolfin.Function(space)

	with pytest.raises(ValueError):
		ScaledKinematics(U=u, length_scale=bad_length_scale)


def test_default_length_scale_matches_the_unscaled_deformation_gradient(cube_vector_space: tuple) -> None:  # type: ignore
	"""length_scale=1.0 (the default) reproduces F = I + grad(U) exactly.

	This is the backward-compatibility guarantee: with no ``length_scale`` argument, this class
	must be numerically indistinguishable from ``dolfin_mech.kinematics.Kinematics`` itself.

	Args:
	    cube_vector_space: Fixture providing the mesh/space.
	"""
	mesh, space = cube_vector_space
	u = dolfin.interpolate(dolfin.Expression(("0.01*x[0]", "0.02*x[1]", "0.0"), degree=1), space)

	kin = ScaledKinematics(U=u)
	assert kin.length_scale == pytest.approx(1.0)

	identity = dolfin.Identity(3)
	f_reference = identity + dolfin.grad(u)

	dx = dolfin.Measure("dx", domain=mesh)
	discrepancy = dolfin.assemble(dolfin.inner(kin.F - f_reference, kin.F - f_reference) * dx)
	assert discrepancy == pytest.approx(0.0, abs=1e-14)


def test_length_scale_reproduces_the_physical_deformation_gradient(cube_vector_space: tuple) -> None:  # type: ignore
	"""R = N * R_hat equivalence for the deformation gradient itself.

	Building ``ScaledKinematics`` from the dimensionless field ``u_hat = u_phys / L0`` with
	``length_scale = L0`` must reproduce *exactly* the same ``F`` (hence ``J``, ``C``, ...) as
	building it directly from the physical displacement ``u_phys`` with the default
	``length_scale = 1.0`` -- the value-preserving property this class exists for (see its own
	module docstring): swapping which subsol carries the dimensionless field changes nothing about
	the assembled physics.

	Args:
	    cube_vector_space: Fixture providing the mesh/space.
	"""
	mesh, space = cube_vector_space
	length_scale = 5e-5  # L0, a representative characteristic length, metres

	u_physical = dolfin.interpolate(dolfin.Expression(("0.01*x[0]", "0.0", "-0.005*x[2]"), degree=1), space)
	u_hat = dolfin.Function(space)
	u_hat.vector()[:] = u_physical.vector()[:] / length_scale

	kin_physical = ScaledKinematics(U=u_physical)  # length_scale=1.0 (default)
	kin_hat = ScaledKinematics(U=u_hat, length_scale=length_scale)

	dx = dolfin.Measure("dx", domain=mesh)
	f_discrepancy = dolfin.assemble(dolfin.inner(kin_hat.F - kin_physical.F, kin_hat.F - kin_physical.F) * dx)
	assert f_discrepancy == pytest.approx(0.0, abs=1e-14)

	j_discrepancy = dolfin.assemble((kin_hat.J - kin_physical.J) ** 2 * dx)
	assert j_discrepancy == pytest.approx(0.0, abs=1e-14)


def test_u_old_branch_is_also_value_preserving(cube_vector_space: tuple) -> None:  # type: ignore
	"""The same R = N * R_hat equivalence holds for every U_old-derived quantity (F_old, J_mid, ...).

	Args:
	    cube_vector_space: Fixture providing the mesh/space.
	"""
	mesh, space = cube_vector_space
	length_scale = 2.5e-5

	u_physical = dolfin.interpolate(dolfin.Expression(("0.01*x[0]", "0.0", "0.0"), degree=1), space)
	u_old_physical = dolfin.interpolate(dolfin.Expression(("0.004*x[0]", "0.0", "0.0"), degree=1), space)
	u_hat = dolfin.Function(space)
	u_hat.vector()[:] = u_physical.vector()[:] / length_scale
	u_old_hat = dolfin.Function(space)
	u_old_hat.vector()[:] = u_old_physical.vector()[:] / length_scale

	kin_physical = ScaledKinematics(U=u_physical, U_old=u_old_physical)
	kin_hat = ScaledKinematics(U=u_hat, U_old=u_old_hat, length_scale=length_scale)

	dx = dolfin.Measure("dx", domain=mesh)
	for hat_attr, physical_attr in (
		(kin_hat.F_old, kin_physical.F_old),
		(kin_hat.F_mid, kin_physical.F_mid),
	):
		discrepancy = dolfin.assemble(dolfin.inner(hat_attr - physical_attr, hat_attr - physical_attr) * dx)
		assert discrepancy == pytest.approx(0.0, abs=1e-14)

	j_old_discrepancy = dolfin.assemble((kin_hat.J_old - kin_physical.J_old) ** 2 * dx)
	assert j_old_discrepancy == pytest.approx(0.0, abs=1e-14)
