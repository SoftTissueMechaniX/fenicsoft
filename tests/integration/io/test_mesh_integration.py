"""Integration tests for the GMSH to DOLFIN workflow.

Verifies the end-to-end viability of converting a mesh and loading it
into dolfin structures while preserving physical markers.
"""

from pathlib import Path

import dolfin
import meshio
import numpy as np

from rosaly_hydrogels.io.mesh import convert_msh_to_xdmf, load_mesh_data


def test_mesh_round_trip_integration(tmp_path: Path) -> None:
	"""Test the complete flow from .msh creation to DOLFIN object loading.

	This ensures that physical tags (markers) are preserved through the
	meshio-to-dolfin transition.

	Args:
	    tmp_path: Pytest fixture for a temporary directory.
	"""
	msh_path = tmp_path / "integration.msh"

	# 1. Create a 2D mesh with specific physical tags
	points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
	cells = [("triangle", np.array([[0, 1, 2], [1, 3, 2]])), ("line", np.array([[0, 1]]))]
	# Physical tags: 11 for Triangles, 22 for Lines
	cell_data = {"gmsh:physical": [np.array([11, 11]), np.array([22])]}
	mesh_obj = meshio.Mesh(points, cells, cell_data=cell_data)  # type: ignore
	meshio.write(str(msh_path), mesh_obj, file_format="gmsh22", binary=False)

	# 2. Convert to XDMF
	convert_msh_to_xdmf(msh_path, prune_z=False)

	# 3. Load into DOLFIN
	base_name = msh_path.parent / msh_path.stem
	mesh, domains, boundaries, points_mf = load_mesh_data(base_name)

	# 4. Assertions
	assert isinstance(mesh, dolfin.Mesh)
	assert mesh.num_cells() == 2

	# Check if the domain tags (11) were preserved
	# We check a single cell value
	assert domains.array()[0] == 11

	# Check if the boundary tags (22) were preserved
	# Note: Boundary MF is indexed by facets
	assert 22 in boundaries.array()

	# Check the auto-generated points_mf
	assert points_mf.size() == mesh.num_vertices()
	assert all(val == 0 for val in points_mf.array())


def test_load_mesh_data_missing_boundary_warning(tmp_path: Path) -> None:
	"""Trigger dolfin.warning when boundary file is missing (Line 190)."""
	# 1. Create a valid .msh file first
	msh_path = tmp_path / "test_missing_b.msh"
	points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
	cells = [("triangle", np.array([[0, 1, 2]]))]
	cell_data = {"gmsh:physical": [np.array([1])]}
	msh = meshio.Mesh(points, cells, cell_data=cell_data)  # type: ignore
	meshio.write(str(msh_path), msh, file_format="gmsh22")

	# 2. Use our conversion utility to create valid XDMFs
	convert_msh_to_xdmf(msh_path)

	# 3. Delete the boundary file to simulate the missing file condition
	boundary_path = tmp_path / "test_missing_b_boundaries.xdmf"
	boundary_h5 = tmp_path / "test_missing_b_boundaries.h5"
	if boundary_path.exists():
		boundary_path.unlink()
	if boundary_h5.exists():
		boundary_h5.unlink()

	# 4. Load using the base name
	base_name = tmp_path / "test_missing_b"
	mesh, _domains, boundaries, _points_mf = load_mesh_data(base_name)

	# 5. Assertions
	assert isinstance(mesh, dolfin.Mesh)
	assert boundaries.size() == mesh.num_facets()
	# Check that the values are NOT the physical tags we expected (which were 1 or 22)
	# Most uninitialized MeshFunctions in FEniCS return very large numbers
	assert all(val > 1000 for val in boundaries.array())
