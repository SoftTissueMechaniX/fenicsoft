r"""Unit tests for :mod:`fenicsoft.mesh.query` (requires ``dolfin``)."""

import dolfin
import numpy as np
import pytest
from dolfin_mech.core import PinpointSubDomain

from fenicsoft.mesh import closest_vertex


def test_closest_vertex_returns_exact_vertex() -> None:
	r"""A point that is a vertex is returned unchanged."""
	mesh = dolfin.UnitCubeMesh(2, 2, 2)

	x = closest_vertex(mesh, [0.5, 0.5, 0.0])

	np.testing.assert_allclose(x, [0.5, 0.5, 0.0], rtol=0.0, atol=1e-14)


def test_closest_vertex_snaps_off_grid_point() -> None:
	r"""An off-grid point snaps onto the nearest vertex (grid spacing 0.5)."""
	mesh = dolfin.UnitCubeMesh(2, 2, 2)

	x = closest_vertex(mesh, [0.4, 0.6, 0.1])

	np.testing.assert_allclose(x, [0.5, 0.5, 0.0], rtol=0.0, atol=1e-14)


def test_closest_vertex_is_a_mesh_vertex() -> None:
	r"""The result is one of the mesh vertices (2D)."""
	mesh = dolfin.UnitSquareMesh(3, 3)

	x = closest_vertex(mesh, [0.123, 0.987])

	distances = np.linalg.norm(mesh.coordinates() - x, axis=1)
	assert distances.min() < 1e-14


def test_closest_vertex_pointwise_bc_is_not_empty() -> None:
	r"""A pointwise BC on ``PinpointSubDomain`` at the snapped point is not empty (P1 scalar)."""
	mesh = dolfin.UnitSquareMesh(3, 3)
	x = closest_vertex(mesh, [0.5, 0.5])
	point = PinpointSubDomain(coords=x, tol=1e-10)
	space = dolfin.FunctionSpace(mesh, "CG", 1)

	bc = dolfin.DirichletBC(space, dolfin.Constant(0.0), point, method="pointwise")

	n_local = len(bc.get_boundary_values())
	assert dolfin.MPI.sum(mesh.mpi_comm(), n_local) >= 1


def test_closest_vertex_rejects_wrong_dimension() -> None:
	r"""A point of the wrong dimension raises ``ValueError``."""
	mesh = dolfin.UnitSquareMesh(2, 2)

	with pytest.raises(ValueError, match="shape"):
		closest_vertex(mesh, [0.0, 0.0, 0.0])


def test_closest_vertex_empty_mesh_returns_nan() -> None:
	r"""A mesh without vertices (empty partition on every rank) has no candidate: the result is NaN."""
	mesh = dolfin.Mesh()
	editor = dolfin.MeshEditor()
	editor.open(mesh, "triangle", 2, 2)
	editor.init_vertices(0)
	editor.init_cells(0)
	editor.close()

	x = closest_vertex(mesh, [0.5, 0.5])

	assert x.shape == (2,)
	assert np.isnan(x).all()
