r"""Unit tests for :mod:`fenicsoft.materials.orientation.spherical`. Requires ``dolfin``.

Bare UFL expressions are evaluated by projection on a ``"Real"`` space of a one-cell mesh.
"""

import math
from pathlib import Path
from typing import Any, Callable, Tuple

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
	r"""Value of a UFL scalar built only from floats and ``dolfin.Constant``.

	Args:
	    expr: UFL scalar expression (no :class:`dolfin.Function`).

	Returns:
	    The value.
	"""
	return float(dolfin.project(expr, _REAL_SPACE)(0.0))  # type: ignore


def _eval_vector(expr: Any, size: int = 3) -> np.ndarray:  # type: ignore
	r"""Vector counterpart of :func:`_eval_scalar`."""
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
	r"""f0(theta, phi) gives the expected axis vectors."""
	f0_expr = f0_from_theta_phi(dolfin.Constant(theta), dolfin.Constant(phi))
	np.testing.assert_allclose(_eval_vector(f0_expr), expected, atol=1e-10, rtol=0.0)


def test_f0_from_theta_phi_unit_norm() -> None:
	r"""f0(theta, phi) is unit-norm for random angles."""
	rng = np.random.default_rng(0)
	for theta_val, phi_val in zip(rng.uniform(-10.0, 10.0, 20), rng.uniform(-10.0, 10.0, 20)):
		f0_expr = f0_from_theta_phi(dolfin.Constant(theta_val), dolfin.Constant(phi_val))
		f0_vec = _eval_vector(f0_expr)
		assert np.linalg.norm(f0_vec) == pytest.approx(1.0, abs=1e-10)


def test_f0_from_theta_phi_accepts_dolfin_function() -> None:
	r"""DG0 theta, phi Functions give :math:`(\cos\theta\sin\phi, \sin\theta\sin\phi, \cos\phi)`."""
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
	np.testing.assert_allclose(f0_projected.vector().get_local()[:3], expected, atol=1e-8, rtol=0.0)


# ---------------------------------------------------------------------------
# theta_phi_from_vector (round trip with f0_from_theta_phi)
# ---------------------------------------------------------------------------


def test_theta_phi_from_vector_round_trip_away_from_poles() -> None:
	r"""theta_phi_from_vector recovers (theta mod 2 pi, phi) away from the poles."""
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
	r"""f0(theta_phi_from_vector(f0)) = f0, poles included."""
	rng = np.random.default_rng(2)
	for theta_val, phi_val in zip(rng.uniform(0.0, 2.0 * math.pi, 10), rng.uniform(0.0, math.pi, 10)):
		f0_expr = f0_from_theta_phi(dolfin.Constant(theta_val), dolfin.Constant(phi_val))
		f0_original = _eval_vector(f0_expr)
		theta_rec_expr, phi_rec_expr = theta_phi_from_vector(f0_expr)
		f0_rebuilt_expr = f0_from_theta_phi(
			dolfin.Constant(_eval_scalar(theta_rec_expr)), dolfin.Constant(_eval_scalar(phi_rec_expr))
		)
		np.testing.assert_allclose(_eval_vector(f0_rebuilt_expr), f0_original, atol=1e-8, rtol=0.0)


# ---------------------------------------------------------------------------
# sample_isotropic_theta_phi_dg0
# ---------------------------------------------------------------------------


def _make_test_mesh(n: int = 8) -> dolfin.Mesh:
	return dolfin.UnitCubeMesh(n, n, n)


def test_sample_isotropic_theta_phi_dg0_returns_dg0_functions() -> None:
	r"""The sampler returns DG0 Functions with one value per cell."""
	mesh = _make_test_mesh(3)
	theta_fun, phi_fun = sample_isotropic_theta_phi_dg0(mesh, seed=0)
	assert theta_fun.function_space().ufl_element().family() == "Discontinuous Lagrange"
	assert theta_fun.function_space().ufl_element().degree() == 0
	assert theta_fun.vector().size() == mesh.num_cells()
	assert phi_fun.vector().size() == mesh.num_cells()


def test_sample_isotropic_theta_phi_dg0_rejects_nonzero_degree() -> None:
	r"""``degree=1`` raises ValueError."""
	mesh = _make_test_mesh(2)
	with pytest.raises(ValueError):
		sample_isotropic_theta_phi_dg0(mesh, degree=1)


def test_sample_isotropic_theta_phi_dg0_reproducible_with_same_seed() -> None:
	r"""The same seed gives identical fields."""
	mesh = _make_test_mesh(4)
	theta_a, phi_a = sample_isotropic_theta_phi_dg0(mesh, seed=123)
	theta_b, phi_b = sample_isotropic_theta_phi_dg0(mesh, seed=123)
	np.testing.assert_array_equal(theta_a.vector().get_local(), theta_b.vector().get_local())
	np.testing.assert_array_equal(phi_a.vector().get_local(), phi_b.vector().get_local())


def test_sample_isotropic_theta_phi_dg0_different_seeds_differ() -> None:
	r"""Different seeds give different fields."""
	mesh = _make_test_mesh(4)
	theta_a, _ = sample_isotropic_theta_phi_dg0(mesh, seed=1)
	theta_b, _ = sample_isotropic_theta_phi_dg0(mesh, seed=2)
	assert not np.allclose(theta_a.vector().get_local(), theta_b.vector().get_local(), rtol=1e-05, atol=1e-08)


def test_sample_isotropic_theta_phi_dg0_ranges() -> None:
	r""":math:`\theta \in [0, 2\pi)` and :math:`\phi \in [0, \pi]`."""
	mesh = _make_test_mesh(6)
	theta_fun, phi_fun = sample_isotropic_theta_phi_dg0(mesh, seed=7)
	theta_vals = theta_fun.vector().get_local()
	phi_vals = phi_fun.vector().get_local()
	assert np.all(theta_vals >= 0.0) and np.all(theta_vals < 2.0 * math.pi)
	assert np.all(phi_vals >= 0.0) and np.all(phi_vals <= math.pi)


def test_sample_isotropic_theta_phi_dg0_partition_independent_by_construction() -> None:
	r"""Each cell value is drawn from ``seed + global cell index`` (partition-independent)."""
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
	r"""On 8000 cells the means of :math:`\cos\phi`, :math:`\cos 2\theta`, :math:`\sin 2\theta` are ~0."""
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
	r"""canonical_theta_phi returns :math:`\theta \in [0, 2\pi)`, :math:`\phi \in [0, \pi/2]`."""
	rng = np.random.default_rng(3)
	for theta_val, phi_val in zip(rng.uniform(-20.0, 20.0, 30), rng.uniform(-20.0, 20.0, 30)):
		theta_disp_expr, phi_disp_expr = canonical_theta_phi(dolfin.Constant(theta_val), dolfin.Constant(phi_val))
		theta_disp = _eval_scalar(theta_disp_expr)
		phi_disp = _eval_scalar(phi_disp_expr)
		assert -1e-9 <= theta_disp < 2.0 * math.pi + 1e-9
		assert -1e-9 <= phi_disp <= math.pi / 2.0 + 1e-9


def test_canonical_theta_phi_resolves_head_tail_symmetry() -> None:
	r"""canonical(theta, phi) = canonical(theta + pi, pi - phi)."""
	rng = np.random.default_rng(4)
	for theta_val, phi_val in zip(rng.uniform(0.0, 2.0 * math.pi, 20), rng.uniform(0.0, math.pi, 20)):
		theta_a, phi_a = canonical_theta_phi(dolfin.Constant(theta_val), dolfin.Constant(phi_val))
		theta_b, phi_b = canonical_theta_phi(dolfin.Constant(theta_val + math.pi), dolfin.Constant(math.pi - phi_val))
		assert _eval_scalar(theta_a) == pytest.approx(_eval_scalar(theta_b), abs=1e-8)
		assert _eval_scalar(phi_a) == pytest.approx(_eval_scalar(phi_b), abs=1e-8)


def test_canonical_theta_phi_matches_f0_up_to_sign() -> None:
	r"""The canonical angles rebuild :math:`\pm\mathbf{f}_0`."""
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
	r"""Angles already in :math:`[0, 2\pi) \times [0, \pi/2]` are unchanged."""
	theta_val, phi_val = 1.234, 0.789  # already in [0, 2*pi) x [0, pi/2]
	theta_disp_expr, phi_disp_expr = canonical_theta_phi(dolfin.Constant(theta_val), dolfin.Constant(phi_val))
	assert _eval_scalar(theta_disp_expr) == pytest.approx(theta_val, abs=1e-8)
	assert _eval_scalar(phi_disp_expr) == pytest.approx(phi_val, abs=1e-8)


def test_canonical_theta_phi_degrees_conversion() -> None:
	r"""canonical_theta_phi_degrees is the degree version, in [0, 360) x [0, 90]."""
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
	r"""spherical.wrapped_theta_degrees equals planar.wrapped_theta_degrees."""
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
	r"""Theta and theta + n pi map to the same value in [0, 180)."""
	result = _eval_scalar(wrapped_theta_degrees(dolfin.Constant(theta_rad)))
	diff = abs(result - expected_deg) % 180.0
	diff = min(diff, 180.0 - diff)
	assert diff < 1e-6


def test_wrapped_theta_degrees_is_phi_independent_unlike_canonical_theta_phi_degrees() -> None:
	r"""Across the equator canonical theta jumps by 180 deg; wrapped_theta_degrees does not depend on phi."""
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


_MPI_GHOST_SCRIPT = """
import math
import dolfin
import numpy as np
from fenicsoft.materials.orientation.spherical import sample_isotropic_theta_phi_dg0

dolfin.parameters["ghost_mode"] = "shared_facet"
mesh = dolfin.UnitCubeMesh(4, 4, 4)
theta, phi = sample_isotropic_theta_phi_dg0(mesh, seed=3)
values_theta = theta.vector().get_local()
values_phi = phi.vector().get_local()
dofmap = theta.function_space().dofmap()
comm = mesh.mpi_comm()
n_checked, n_wrong = 0, 0
# No assert before the collectives: a failing rank would leave the other one blocked in MPI.sum.
for local_i in range(mesh.num_cells()):  # ghost cells included
    dof = dofmap.cell_dofs(local_i)[0]
    if dof >= values_theta.size:
        continue  # dof owned by the other rank
    rng = np.random.default_rng(3 + int(dolfin.Cell(mesh, local_i).global_index()))
    n_wrong += abs(values_theta[dof] - rng.uniform(0.0, 2.0 * math.pi)) > 1e-14
    n_wrong += abs(values_phi[dof] - math.acos(rng.uniform(-1.0, 1.0))) > 1e-14
    n_checked += 1
n_total = dolfin.MPI.sum(comm, float(n_checked))
n_wrong_total = dolfin.MPI.sum(comm, float(n_wrong))
assert n_wrong_total == 0, n_wrong_total
assert n_total == mesh.num_entities_global(3), (n_total, mesh.num_entities_global(3))
print("GHOST_OK", flush=True)
"""


def test_sample_isotropic_theta_phi_dg0_with_ghost_cells(tmp_path: Path, run_mpi: Callable) -> None:
	r"""Under ``mpirun -n 2`` with ``ghost_mode = "shared_facet"``: every owned dof holds its cell's draw.

	The draw is that of ``seed + global cell index``, and the owned dofs cover the whole mesh once (ghost cells
	included, since a DG0 dof may be owned by the rank that only ghosts its cell).
	"""
	script = tmp_path / "ghost_case.py"
	script.write_text(_MPI_GHOST_SCRIPT, encoding="utf-8")

	result = run_mpi(script, timeout=120.0)

	assert result.returncode == 0, result.stderr[-2000:]
	assert result.stdout.count("GHOST_OK") == 2
