"""Unit tests for the debug.mesh module.

This module verifies the correctness of mesh statistics and quality checks
using standard FEniCS geometries.
"""

import math
from pathlib import Path

import dolfin
import pytest

from rosaly_hydrogels.debug.mesh import (
	check_mesh_quality,
	get_mesh_object_size_stats,
	tagging_sanity_check,
)


@pytest.fixture
def simple_mesh() -> dolfin.Mesh:
	"""Create a basic 2x2 unit square mesh for testing."""
	return dolfin.UnitSquareMesh(2, 2)


def test_get_mesh_object_size_stats_values(simple_mesh: dolfin.Mesh) -> None:
	"""Verify that size statistics return expected numeric types and ranges.

	Args:
	    simple_mesh: A fixture providing a dolfin Mesh.
	"""
	mean_h, std_h = get_mesh_object_size_stats(simple_mesh)

	assert isinstance(mean_h, float)
	assert isinstance(std_h, float)
	assert mean_h > 0.0
	assert std_h >= 0.0


def test_get_mesh_object_size_stats_zero_vol() -> None:
	"""Verify statistics handle empty meshes gracefully."""
	mesh = dolfin.Mesh()
	mean_h, std_h = get_mesh_object_size_stats(mesh)

	assert math.isnan(mean_h)
	assert math.isnan(std_h)


def test_tagging_sanity_check_logic(simple_mesh: dolfin.Mesh) -> None:
	"""Verify that the check catches both missing and unexpected tags."""
	dim = simple_mesh.topology().dim()
	domains_mf = dolfin.MeshFunction("size_t", simple_mesh, dim, 1)
	boundaries_mf = dolfin.MeshFunction("size_t", simple_mesh, dim - 1, 1)

	tagging_sanity_check(domains_mf, boundaries_mf, [1])  # type: ignore

	with pytest.raises(Exception):
		tagging_sanity_check(domains_mf, boundaries_mf, [1, 2])  # type: ignore

	with pytest.raises(Exception):
		tagging_sanity_check(domains_mf, boundaries_mf, [2])  # type: ignore


def test_tagging_sanity_check_fails_missing(simple_mesh: dolfin.Mesh) -> None:
	"""Verify ValueError is raised when an expected tag is missing.

	Args:
	    simple_mesh: A fixture providing a dolfin Mesh.
	"""
	dim = simple_mesh.topology().dim()
	domains_mf = dolfin.MeshFunction("size_t", simple_mesh, dim, 1)
	boundaries_mf = dolfin.MeshFunction("size_t", simple_mesh, dim - 1, 2)

	with pytest.raises(RuntimeError, match="Missing expected tags"):
		tagging_sanity_check(domains_mf, boundaries_mf, [1, 2, 3])  # type: ignore


def test_check_mesh_quality_export(simple_mesh: dolfin.Mesh, tmp_path: Path) -> None:
	"""Verify mesh quality check calculates ratios and handles file export.

	Args:
	    simple_mesh: A fixture providing a dolfin Mesh.
	    tmp_path: Pytest fixture for a temporary directory.
	"""
	# Force a "bad" threshold to trigger export logic
	min_q = check_mesh_quality(simple_mesh, threshold=2.0, output_dir=tmp_path)

	assert 0.0 <= min_q <= 1.0
	assert (tmp_path / "bad_elements.pvd").exists()


def test_tagging_sanity_check_fails_unexpected(simple_mesh: dolfin.Mesh) -> None:
	"""Verify ValueError is raised when an unlisted/unexpected tag is found."""
	dim = simple_mesh.topology().dim()
	# Tag with 99, but only tell the checker to expect [1, 2]
	domains_mf = dolfin.MeshFunction("size_t", simple_mesh, dim, 99)
	boundaries_mf = dolfin.MeshFunction("size_t", simple_mesh, dim - 1, 2)

	with pytest.raises(RuntimeError, match="Found unexpected/undefined tags"):
		tagging_sanity_check(domains_mf, boundaries_mf, [1, 2])  # type: ignore


def test_get_mesh_object_size_stats_tiny_volume() -> None:
	"""Verify statistics handle meshes with near-zero volume."""
	# Create a 1D-like mesh in 2D space that has zero area/volume
	mesh = dolfin.UnitSquareMesh(1, 1)
	# Move all vertices to 0 to collapse the volume
	mesh.coordinates()[:] = 0.0

	mean_h, std_h = get_mesh_object_size_stats(mesh)

	assert mean_h == 0.0
	assert std_h == 0.0


def test_check_mesh_quality_trigger_warning_branch(simple_mesh, tmp_path):  # type: ignore
	"""Force the execution of the 'bad elements' export branch.

	By setting threshold to 1.1, we ensure min_q < threshold is True.
	"""
	output_dir = tmp_path / "mesh_quality_report"

	min_q = check_mesh_quality(simple_mesh, threshold=1.1, output_dir=output_dir)

	pvd_file = output_dir / "bad_elements.pvd"
	assert pvd_file.exists()
	with open(pvd_file, "r") as f:
		content = f.read()
		assert "Collection" in content

	assert 0.0 <= min_q <= 1.0


def test_check_mesh_quality_high_quality_no_export(simple_mesh: dolfin.Mesh, tmp_path: Path) -> None:
	"""Verify that high-quality meshes do not trigger the export logic.

	By setting the threshold to a very small value (e.g., 1e-9), the
	if-branch will be skipped.
	"""
	output_dir = tmp_path / "high_quality_test"

	# Execution with a very low threshold
	min_q = check_mesh_quality(simple_mesh, threshold=1e-9, output_dir=output_dir)

	# Verification: The directory and file should NOT be created
	assert not (output_dir / "bad_elements.pvd").exists()
	assert min_q > 1e-9


def test_exact_quality_value():
	"""Test mesh quality for a known geometry.

	For a right isosceles triangle:

	- Pure r_in / r_out = sqrt(2) - 1
	- FEniCS normalized ratio (2D) = 2 * (sqrt(2) - 1) ≈ 0.8284
	"""
	mesh = dolfin.UnitSquareMesh(1, 1)
	min_q = check_mesh_quality(mesh)

	expected = 2 * (math.sqrt(2) - 1)
	assert min_q == pytest.approx(expected, abs=1e-7)


def test_pathological_mesh_detection(tmp_path: Path):
	r"""Verify that a manually constructed sliver is accurately measured and exported.

	For an isosceles triangle with base :math:`b` and height :math:`h`, the
	inradius :math:`r` and circumradius :math:`R` result in a FEniCS
	normalized quality :math:`q` defined as:

	.. math::
	    q = 2 \frac{r}{R} = 2 \frac{h(b + \sqrt{b^2 + 4h^2})}{2b + 2\sqrt{b^2 + 4h^2}} \dots

	In the limit where :math:`h \ll b`, the ratio simplifies to:

	.. math::
	    q \approx \frac{8h^2}{b^2}

	With :math:`b=1.0` and :math:`h=10^{-6}`, we expect :math:`q \approx 8 \times 10^{-12}`.
	"""
	h_geom = 1e-6
	mesh = dolfin.Mesh()
	editor = dolfin.MeshEditor()
	editor.open(mesh, "triangle", 2, 2)
	editor.init_vertices(3)
	editor.init_cells(1)
	editor.add_vertex(0, [0, 0])
	editor.add_vertex(1, [1, 0])
	editor.add_vertex(2, [0.5, h_geom])
	editor.add_cell(0, [0, 1, 2])
	editor.close()

	output_dir = tmp_path / "pathology_report"

	min_q = check_mesh_quality(mesh, threshold=0.1, output_dir=output_dir)
	expected_q = 8.0 * (h_geom**2)
	assert min_q == pytest.approx(expected_q, rel=1e-3)
	assert (output_dir / "bad_elements.pvd").exists()


def test_mpi_tagging_consistency() -> None:
	"""Verify that tagging_sanity_check works across MPI ranks.

	This test simulates a scenario where different ranks might see different
	parts of the mesh, ensuring the 'allgather' logic works correctly.
	"""
	mesh = dolfin.UnitCubeMesh(4, 4, 4)
	_comm = mesh.mpi_comm()

	domains_mf = dolfin.MeshFunction("size_t", mesh, 3, 10)  # All cells tagged 10
	boundaries_mf = dolfin.MeshFunction("size_t", mesh, 2, 20)  # All facets tagged 20

	# Every rank contributes its local tags, check if global set matches [10, 20]
	try:
		tagging_sanity_check(domains_mf, boundaries_mf, [10, 20])  # type: ignore
	except Exception as e:
		pytest.fail(f"MPI Tagging check failed: {e}")
