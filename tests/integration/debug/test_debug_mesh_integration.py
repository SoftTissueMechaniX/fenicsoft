"""Integration tests for debug.mesh MPI and I/O operations.

This module tests the coordination of mesh functions across ranks and
the end-to-end quality reporting flow.
"""

import dolfin
import pytest

from rosaly_hydrogels.debug.mesh import tagging_sanity_check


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
