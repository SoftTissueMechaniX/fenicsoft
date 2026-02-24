"""Integration tests for debug.mesh MPI and I/O operations.

This module tests the coordination of mesh functions across ranks and
the end-to-end quality reporting flow.
"""

from pathlib import Path

import dolfin
import pytest

from rosaly_hydrogels.debug.mesh import check_mesh_quality, tagging_sanity_check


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


def test_mesh_quality_and_io_integration(tmp_path: Path) -> None:
	"""Test the full cycle of quality checking and PVD file generation.

	Args:
	    tmp_path: Path to a temporary directory.
	"""
	mesh = dolfin.UnitSquareMesh(10, 10)
	output_dir = tmp_path / "mesh_diagnostics"

	# Execution
	min_q = check_mesh_quality(mesh, threshold=1.0, output_dir=output_dir)

	# Verification
	assert min_q > 0
	assert output_dir.exists()

	# Check if the FEniCS .pvd and the associated .vtu (data) files were created
	pvd_file = output_dir / "bad_elements.pvd"
	assert pvd_file.exists()

	# FEniCS creates XML-based PVDs; check for content
	with open(pvd_file, "r") as f:
		content = f.read()
		assert "Collection" in content
