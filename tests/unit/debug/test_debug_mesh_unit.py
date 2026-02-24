"""Unit tests for the debug.mesh module.

This module verifies the correctness of mesh statistics and quality checks
using standard FEniCS geometries.
"""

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
	"""Verify statistics handle empty or zero-volume meshes gracefully."""
	mesh = dolfin.Mesh()
	mean_h, std_h = get_mesh_object_size_stats(mesh)

	assert mean_h == 0.0
	assert std_h == 0.0


def test_tagging_sanity_check_success(simple_mesh: dolfin.Mesh) -> None:
	"""Verify that consistent tagging does not raise errors.

	Args:
	    simple_mesh: A fixture providing a dolfin Mesh.
	"""
	dim = simple_mesh.topology().dim()
	domains_mf = dolfin.MeshFunction("size_t", simple_mesh, dim, 1)
	boundaries_mf = dolfin.MeshFunction("size_t", simple_mesh, dim - 1, 2)

	# Should not raise
	tagging_sanity_check(domains_mf, boundaries_mf, [1, 2])  # type: ignore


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
	"""Verify ValueError is raised when an unlisted/unexpected tag is found.

	This targets Line 73 and 78 of debug/mesh.py.
	"""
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
