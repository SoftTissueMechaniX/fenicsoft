r"""Tests for ``fenicsoft.materials.orientation.spherical``.

Requires a working ``dolfin``/``ufl_legacy`` install (this project's usual FEniCS
environment) -- unlike ``test_nematic_measures_3d.py``, which is dolfin-free by
design. Follows this project's existing convention for numerically evaluating a
bare UFL scalar expression in a unit test: project it onto a single-cell mesh's
``"Real"`` (space of constants) function space and pull out the one dof, via the
:func:`_eval_scalar` helper below -- avoids needing a throwaway
:class:`dolfin.Function` (with its own function space) for every literal-valued
test expression built directly from Python floats.
"""

import math
from typing import Any, Tuple

import dolfin
import numpy as np
import pytest

from fenicsoft.materials.orientation import planar as planar_mod
from fenicsoft.materials.orientation.spherical import (
	canonical_theta_phi,
	canonical_theta_phi_degrees,
	f0_from_theta_phi,
	sample_isotropic_theta_phi_dg0,
	theta_phi_from_vector,
	wrapped_theta_degrees,
)

_MESH = dolfin.UnitIntervalMesh(1)  # trivial single-cell mesh, only ever used for "Real"-space evaluation
_REAL_SPACE = dolfin.FunctionSpace(_MESH, "Real", 0)


def _eval_scalar(expr: Any) -> float:
	"""Numerically evaluates a bare UFL scalar expression (no mesh-dependent fields inside).

	Args:
	    expr: A UFL scalar expression built purely from Python floats/``dolfin.Constant``s
	    (no :class:`dolfin.Function`, which would need its own, matching mesh).

	Returns:
	    float: The expression's value.
	"""
	return float(dolfin.project(expr, _REAL_SPACE)(0.0))  # type: ignore


def _eval_vector(expr: Any, size: int = 3) -> np.ndarray:  # type: ignore
	"""Vector counterpart of :func:`_eval_scalar`."""
	real_vector_space = dolfin.VectorFunctionSpace(_MESH, "Real", 0, dim=size)
	projected = dolfin.project(expr, real_vector_space)
	return np.array([projected(0.0)[i] for i in range(size)])  # type: ignore


# ---------------------------------------------------------------------------
# f0_from_theta_phi
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
	"theta, phi, expected",
	[
		(0.0, math.pi / 2.0, (1.0, 0.0, 0.0)),
		(math.pi / 2.0, math.pi / 2.0, (0.0, 1.0, 0.0)),
		(math.pi, math.pi / 2.0, (-1.0, 0.0, 0.0)),
		(0.0, 0.0, (0.0, 0.0, 1.0)),
		(0.0, math.pi, (0.0, 0.0, -1.0)),
	],
)
def test_f0_from_theta_phi_known_angles(theta: float, phi: float, expected: Tuple[float, float, float]) -> None:
	"""Evaluates the construction of the 3D unit direction vector from known spherical coordinates."""
	f0_expr = f0_from_theta_phi(dolfin.Constant(theta), dolfin.Constant(phi))
	np.testing.assert_allclose(_eval_vector(f0_expr), expected, atol=1e-10)


def test_f0_from_theta_phi_unit_norm() -> None:
	"""Ensures the generated fiber vector maintains a unit norm (magnitude of 1.0)."""
	rng = np.random.default_rng(0)
	for theta_val, phi_val in zip(rng.uniform(-10.0, 10.0, 20), rng.uniform(-10.0, 10.0, 20)):
		f0_expr = f0_from_theta_phi(dolfin.Constant(theta_val), dolfin.Constant(phi_val))
		f0_vec = _eval_vector(f0_expr)
		assert np.linalg.norm(f0_vec) == pytest.approx(1.0, abs=1e-10)


def test_f0_from_theta_phi_accepts_dolfin_function() -> None:
	r"""Sanity check that the typical call site (a subsol's own ``dolfin.Function``) works."""
	mesh = dolfin.UnitIntervalMesh(1)
	space = dolfin.FunctionSpace(mesh, "DG", 0)
	theta_fun = dolfin.Function(space)
	phi_fun = dolfin.Function(space)
	theta_fun.vector()[:] = 0.4
	phi_fun.vector()[:] = 1.1
	f0_expr = f0_from_theta_phi(theta_fun, phi_fun)
	# NOTE: on a 1D mesh, dolfin.VectorFunctionSpace defaults its value dimension to
	# the mesh's geometric dimension (1 here), not 3 -- f0_expr is a genuine 3-vector
	# regardless of the mesh it's evaluated on, so dim=3 must be requested explicitly
	# or projection fails with a UFL shape mismatch.
	vector_space = dolfin.VectorFunctionSpace(mesh, "DG", 0, dim=3)
	f0_projected = dolfin.project(f0_expr, vector_space)
	expected = np.array([math.cos(0.4) * math.sin(1.1), math.sin(0.4) * math.sin(1.1), math.cos(1.1)])
	np.testing.assert_allclose(f0_projected.vector().get_local()[:3], expected, atol=1e-8)


# ---------------------------------------------------------------------------
# theta_phi_from_vector (round trip with f0_from_theta_phi)
# ---------------------------------------------------------------------------


def test_theta_phi_from_vector_round_trip_away_from_poles() -> None:
	"""Verifies recovery of original angles from a unit vector outside pole singularities."""
	rng = np.random.default_rng(1)
	for theta_val in rng.uniform(0.0, 2.0 * math.pi, 20):
		for phi_val in [0.3, 1.0, 1.8, 2.8]:  # away from the phi=0/pi pole singularities
			f0_expr = f0_from_theta_phi(dolfin.Constant(theta_val), dolfin.Constant(phi_val))
			theta_rec_expr, phi_rec_expr = theta_phi_from_vector(f0_expr)
			theta_rec = _eval_scalar(theta_rec_expr)
			phi_rec = _eval_scalar(phi_rec_expr)
			# theta_from_vector uses atan2 -> principal value in (-pi, pi]; compare mod 2*pi.
			assert math.cos(theta_rec) == pytest.approx(math.cos(theta_val), abs=1e-8)
			assert math.sin(theta_rec) == pytest.approx(math.sin(theta_val), abs=1e-8)
			assert phi_rec == pytest.approx(phi_val, abs=1e-8)


def test_theta_phi_from_vector_rebuilds_same_f0() -> None:
	r"""Weaker, pole-safe round-trip check.

	f0(theta_phi_from_vector(f0)) == f0 for ANY f0,
	including at/near the poles where theta itself is ill-defined.
	"""
	rng = np.random.default_rng(2)
	for theta_val, phi_val in zip(rng.uniform(0.0, 2.0 * math.pi, 10), rng.uniform(0.0, math.pi, 10)):
		f0_expr = f0_from_theta_phi(dolfin.Constant(theta_val), dolfin.Constant(phi_val))
		f0_original = _eval_vector(f0_expr)
		theta_rec_expr, phi_rec_expr = theta_phi_from_vector(f0_expr)
		f0_rebuilt_expr = f0_from_theta_phi(
			dolfin.Constant(_eval_scalar(theta_rec_expr)), dolfin.Constant(_eval_scalar(phi_rec_expr))
		)
		np.testing.assert_allclose(_eval_vector(f0_rebuilt_expr), f0_original, atol=1e-8)


# ---------------------------------------------------------------------------
# sample_isotropic_theta_phi_dg0
# ---------------------------------------------------------------------------


def _make_test_mesh(n: int = 8) -> dolfin.Mesh:
	return dolfin.UnitCubeMesh(n, n, n)


def test_sample_isotropic_theta_phi_dg0_returns_dg0_functions() -> None:
	"""Confirms the sampler constructs variables in the Discontinuous Lagrange degree 0 family."""
	mesh = _make_test_mesh(3)
	theta_fun, phi_fun = sample_isotropic_theta_phi_dg0(mesh, seed=0)
	assert theta_fun.function_space().ufl_element().family() == "Discontinuous Lagrange"
	assert theta_fun.function_space().ufl_element().degree() == 0
	assert theta_fun.vector().size() == mesh.num_cells()
	assert phi_fun.vector().size() == mesh.num_cells()


def test_sample_isotropic_theta_phi_dg0_rejects_nonzero_degree() -> None:
	"""Ensures a ValueError is raised when requesting a degree higher than 0."""
	mesh = _make_test_mesh(2)
	with pytest.raises(ValueError):
		sample_isotropic_theta_phi_dg0(mesh, degree=1)


def test_sample_isotropic_theta_phi_dg0_reproducible_with_same_seed() -> None:
	"""Checks that seeding with identical seeds leads to perfectly identical sampled fields."""
	mesh = _make_test_mesh(4)
	theta_a, phi_a = sample_isotropic_theta_phi_dg0(mesh, seed=123)
	theta_b, phi_b = sample_isotropic_theta_phi_dg0(mesh, seed=123)
	np.testing.assert_array_equal(theta_a.vector().get_local(), theta_b.vector().get_local())
	np.testing.assert_array_equal(phi_a.vector().get_local(), phi_b.vector().get_local())


def test_sample_isotropic_theta_phi_dg0_different_seeds_differ() -> None:
	"""Validates that distinct random seeds produce non-matching angular fields."""
	mesh = _make_test_mesh(4)
	theta_a, _ = sample_isotropic_theta_phi_dg0(mesh, seed=1)
	theta_b, _ = sample_isotropic_theta_phi_dg0(mesh, seed=2)
	assert not np.allclose(theta_a.vector().get_local(), theta_b.vector().get_local())


def test_sample_isotropic_theta_phi_dg0_ranges() -> None:
	"""Tests the angular limits of the isotropic output, enforcing bounds for both theta and phi."""
	mesh = _make_test_mesh(6)
	theta_fun, phi_fun = sample_isotropic_theta_phi_dg0(mesh, seed=7)
	theta_vals = theta_fun.vector().get_local()
	phi_vals = phi_fun.vector().get_local()
	assert np.all(theta_vals >= 0.0) and np.all(theta_vals < 2.0 * math.pi)
	assert np.all(phi_vals >= 0.0) and np.all(phi_vals <= math.pi)


def test_sample_isotropic_theta_phi_dg0_partition_independent_by_construction() -> None:
	r"""Regression test for the "partition-independent.

	reproducible seeding" claim in
	the function's own docstring: each cell's draw is keyed on its GLOBAL index, so
	recomputing that cell's own value independently (outside the loop the function
	itself uses) must reproduce exactly what ended up in the assembled ``Function``,
	for every cell -- this is what makes the result independent of how the mesh
	happens to be partitioned across MPI ranks (verified here in serial, where local
	index == global index, but the seeding logic itself never uses local order to
	derive the random values, only to place them).
	"""
	mesh = _make_test_mesh(3)
	theta_fun, phi_fun = sample_isotropic_theta_phi_dg0(mesh, seed=99)
	space = theta_fun.function_space()
	dofmap = space.dofmap()
	for cell in dolfin.cells(mesh):
		rng = np.random.default_rng(99 + int(cell.global_index()))
		expected_theta = rng.uniform(0.0, 2.0 * math.pi)
		u = rng.uniform(-1.0, 1.0)
		expected_phi = math.acos(u)
		dof = dofmap.cell_dofs(cell.index())[0]
		assert theta_fun.vector()[dof] == pytest.approx(expected_theta, abs=1e-12)
		assert phi_fun.vector()[dof] == pytest.approx(expected_phi, abs=1e-12)


def test_sample_isotropic_theta_phi_dg0_is_statistically_isotropic() -> None:
	r"""Coarse statistical check that this is truly isotropic-on-the-sphere sampling.

	not (e.g.) the pole-clustering trap of uniform-phi sampling flagged in the module
	docstring: mean(cos(phi)) should be ~0 (uniform on [-1,1]) and mean(cos(2*theta)),
	mean(sin(2*theta)) should both be ~0.
	"""
	mesh = _make_test_mesh(20)  # 8000 cells: enough for a coarse statistical check
	theta_fun, phi_fun = sample_isotropic_theta_phi_dg0(mesh, seed=0)
	theta_vals = theta_fun.vector().get_local()
	phi_vals = phi_fun.vector().get_local()

	n = theta_vals.size
	std_err = 1.0 / math.sqrt(n)  # order-of-magnitude tolerance for a uniform-distributed mean

	assert abs(np.mean(np.cos(phi_vals))) < 5.0 * std_err
	assert abs(np.mean(np.cos(2.0 * theta_vals))) < 5.0 * std_err
	assert abs(np.mean(np.sin(2.0 * theta_vals))) < 5.0 * std_err


# ---------------------------------------------------------------------------
# canonical_theta_phi / canonical_theta_phi_degrees
# ---------------------------------------------------------------------------


def test_canonical_theta_phi_output_ranges() -> None:
	"""Validates the canonical transformer restricts output domain exclusively to [0, 2pi) and [0, pi/2]."""
	rng = np.random.default_rng(3)
	for theta_val, phi_val in zip(rng.uniform(-20.0, 20.0, 30), rng.uniform(-20.0, 20.0, 30)):
		theta_disp_expr, phi_disp_expr = canonical_theta_phi(dolfin.Constant(theta_val), dolfin.Constant(phi_val))
		theta_disp = _eval_scalar(theta_disp_expr)
		phi_disp = _eval_scalar(phi_disp_expr)
		assert -1e-9 <= theta_disp < 2.0 * math.pi + 1e-9
		assert -1e-9 <= phi_disp <= math.pi / 2.0 + 1e-9


def test_canonical_theta_phi_resolves_head_tail_symmetry() -> None:
	r"""canonical_theta_phi(theta, phi) == canonical_theta_phi(theta + pi, pi - phi).

	the exact symmetry documented in the module under test.
	"""
	rng = np.random.default_rng(4)
	for theta_val, phi_val in zip(rng.uniform(0.0, 2.0 * math.pi, 20), rng.uniform(0.0, math.pi, 20)):
		theta_a, phi_a = canonical_theta_phi(dolfin.Constant(theta_val), dolfin.Constant(phi_val))
		theta_b, phi_b = canonical_theta_phi(dolfin.Constant(theta_val + math.pi), dolfin.Constant(math.pi - phi_val))
		assert _eval_scalar(theta_a) == pytest.approx(_eval_scalar(theta_b), abs=1e-8)
		assert _eval_scalar(phi_a) == pytest.approx(_eval_scalar(phi_b), abs=1e-8)


def test_canonical_theta_phi_matches_f0_up_to_sign() -> None:
	r"""The canonicalized (theta_disp, phi_disp).

	must reconstruct the same physical
	director as the original (theta, phi) -- i.e. f0(theta_disp, phi_disp) == +/- f0(theta, phi).
	"""
	rng = np.random.default_rng(5)
	for theta_val, phi_val in zip(rng.uniform(-15.0, 15.0, 20), rng.uniform(-15.0, 15.0, 20)):
		f0_original = _eval_vector(f0_from_theta_phi(dolfin.Constant(theta_val), dolfin.Constant(phi_val)))
		theta_disp_expr, phi_disp_expr = canonical_theta_phi(dolfin.Constant(theta_val), dolfin.Constant(phi_val))
		f0_disp = _eval_vector(
			f0_from_theta_phi(
				dolfin.Constant(_eval_scalar(theta_disp_expr)), dolfin.Constant(_eval_scalar(phi_disp_expr))
			)
		)
		assert min(np.linalg.norm(f0_disp - f0_original), np.linalg.norm(f0_disp + f0_original)) < 1e-6


def test_canonical_theta_phi_already_canonical_is_a_fixed_point() -> None:
	"""Verifies that angles natively inside the bounds of upper hemisphere are unaltered."""
	theta_val, phi_val = 1.234, 0.789  # already in [0, 2*pi) x [0, pi/2]
	theta_disp_expr, phi_disp_expr = canonical_theta_phi(dolfin.Constant(theta_val), dolfin.Constant(phi_val))
	assert _eval_scalar(theta_disp_expr) == pytest.approx(theta_val, abs=1e-8)
	assert _eval_scalar(phi_disp_expr) == pytest.approx(phi_val, abs=1e-8)


def test_canonical_theta_phi_degrees_conversion() -> None:
	"""Ensures accurate translation from radians bounds into normalized [0, 360) and [0, 90] degrees."""
	theta_val, phi_val = 1.234, 0.789
	theta_disp_rad, phi_disp_rad = canonical_theta_phi(dolfin.Constant(theta_val), dolfin.Constant(phi_val))
	theta_disp_deg, phi_disp_deg = canonical_theta_phi_degrees(dolfin.Constant(theta_val), dolfin.Constant(phi_val))
	assert _eval_scalar(theta_disp_deg) == pytest.approx(math.degrees(_eval_scalar(theta_disp_rad)), abs=1e-8)
	assert _eval_scalar(phi_disp_deg) == pytest.approx(math.degrees(_eval_scalar(phi_disp_rad)), abs=1e-8)
	# and the well-known range check in degrees:
	assert 0.0 <= _eval_scalar(theta_disp_deg) < 360.0
	assert 0.0 <= _eval_scalar(phi_disp_deg) <= 90.0 + 1e-6


# ---------------------------------------------------------------------------
# wrapped_theta_degrees
# ---------------------------------------------------------------------------


def test_wrapped_theta_degrees_matches_planar_implementation() -> None:
	"""spherical.wrapped_theta_degrees is a pure delegation to planar.wrapped_theta_degrees.

	Numerically confirms the two produce identical values for the same raw theta -- the
	spherical module adds no logic of its own, only a domain-appropriate name/docstring
	(see the module docstring, section 5).
	"""
	rng = np.random.default_rng(6)
	for theta_val in rng.uniform(-15.0, 15.0, 20):
		spherical_out = _eval_scalar(wrapped_theta_degrees(dolfin.Constant(theta_val)))
		planar_out = _eval_scalar(planar_mod.wrapped_theta_degrees(dolfin.Constant(theta_val)))
		assert spherical_out == pytest.approx(planar_out, abs=1e-8)


@pytest.mark.parametrize(
	"theta_rad, expected_deg",
	[
		(0.0, 0.0),
		(math.pi / 4.0, 45.0),
		(math.pi / 2.0, 90.0),
		(3.0 * math.pi / 4.0, 135.0),
		(math.pi, 0.0),  # pi-periodic branch
		(-math.pi / 4.0, 135.0),
		(5.0 * math.pi / 4.0, 45.0),
		(2.0 * math.pi, 0.0),
	],
)
def test_wrapped_theta_degrees_collapses_pi_branches(theta_rad: float, expected_deg: float) -> None:
	"""wrapped_theta_degrees maps theta and theta + n*pi to the same [0, 180) value."""
	result = _eval_scalar(wrapped_theta_degrees(dolfin.Constant(theta_rad)))
	diff = abs(result - expected_deg) % 180.0
	diff = min(diff, 180.0 - diff)
	assert diff < 1e-6


def test_wrapped_theta_degrees_is_phi_independent_unlike_canonical_theta_phi_degrees() -> None:
	"""wrapped_theta_degrees ignores phi entirely, avoiding canonical_theta_phi_degrees's own equator branch cut.

	For a fixed theta, nudging phi across the pi/2 equator flips
	``canonical_theta_phi_degrees``'s hemisphere convention and shifts its theta_disp by
	~180 degrees (see the module docstring, section 5) -- but ``wrapped_theta_degrees``
	(no phi argument at all) is unaffected, which is exactly why it is the safer choice
	for a single ParaView plane/slice straddling that equator.
	"""
	theta_val = 0.3
	phi_just_below = math.pi / 2.0 - 1e-3
	phi_just_above = math.pi / 2.0 + 1e-3

	canonical_theta_below, _ = canonical_theta_phi_degrees(dolfin.Constant(theta_val), dolfin.Constant(phi_just_below))
	canonical_theta_above, _ = canonical_theta_phi_degrees(dolfin.Constant(theta_val), dolfin.Constant(phi_just_above))
	# canonical_theta_phi_degrees's theta jumps by ~180 degrees across the equator:
	assert abs(_eval_scalar(canonical_theta_below) - _eval_scalar(canonical_theta_above)) == pytest.approx(
		180.0, abs=1e-2
	)

	# wrapped_theta_degrees, fed the exact same raw theta, does not depend on phi at all:
	wrapped_theta = _eval_scalar(wrapped_theta_degrees(dolfin.Constant(theta_val)))
	assert wrapped_theta == pytest.approx(math.degrees(theta_val), abs=1e-8)
