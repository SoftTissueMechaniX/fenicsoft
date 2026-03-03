"""Unit tests for the mesh processing module.

This module validates the conversion of GMSH files to XDMF format and
ensures dimensionality detection and point pruning logic functions correctly.
"""

from pathlib import Path
from unittest.mock import patch

import dolfin
import meshio
import numpy as np
import pytest

from rosaly_hydrogels.io.mesh import convert_msh_to_xdmf, load_mesh_data


@pytest.fixture
def dummy_msh_2d(tmp_path: Path) -> Path:
	"""Create a temporary 2D .msh file (Triangle + Line)."""
	points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
	cells = [("triangle", np.array([[0, 1, 2]])), ("line", np.array([[0, 1]]))]
	cell_data = {"gmsh:physical": [np.array([1]), np.array([2])]}
	mesh = meshio.Mesh(points, cells, cell_data=cell_data)  # type:ignore

	msh_path = tmp_path / "test_2d.msh"
	meshio.write(str(msh_path), mesh, file_format="gmsh22", binary=False)
	return msh_path


def test_convert_msh_to_xdmf_2d_creation(dummy_msh_2d: Path) -> None:
	"""Verify that a 2D msh creates both domain and boundary XDMF files."""
	convert_msh_to_xdmf(dummy_msh_2d, prune_z=True)

	assert (dummy_msh_2d.parent / "test_2d_domain.xdmf").exists()
	assert (dummy_msh_2d.parent / "test_2d_boundaries.xdmf").exists()


def test_convert_msh_to_xdmf_pruning(dummy_msh_2d: Path) -> None:
	"""Verify that prune_z actually removes the third coordinate."""
	convert_msh_to_xdmf(dummy_msh_2d, prune_z=True)

	domain_mesh = meshio.read(str(dummy_msh_2d.parent / "test_2d_domain.xdmf"))
	assert domain_mesh.points.shape[1] == 2


def test_convert_msh_to_xdmf_missing_file() -> None:
	"""Verify FileNotFoundError is raised for non-existent paths."""
	with pytest.raises(FileNotFoundError):
		convert_msh_to_xdmf(Path("non_existent.msh"))


def test_convert_msh_to_xdmf_3d_with_pruning_warning(tmp_path: Path, caplog) -> None:  # type: ignore
	"""Trigger warning when prune_z is attempted on a 3D mesh."""
	caplog.set_level("WARNING", logger="rosaly_hydrogels.io.mesh")
	points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
	cells = [("tetra", np.array([[0, 1, 2, 3]]))]
	msh = meshio.Mesh(points, cells)  # type: ignore
	msh_path = tmp_path / "test_3d.msh"
	meshio.write(str(msh_path), msh, file_format="gmsh22")

	convert_msh_to_xdmf(msh_path, prune_z=True)
	assert "Argument 'prune_z=True' ignored for 3D mesh" in caplog.text


def test_convert_msh_to_xdmf_mixed_elements_naming(tmp_path: Path) -> None:
	"""Trigger mixed-element naming logic."""
	points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 1.5, 0]])
	cells = [("triangle", np.array([[2, 3, 4]])), ("quad", np.array([[0, 1, 2, 3]]))]
	msh = meshio.Mesh(points, cells)  # type: ignore
	msh_path = tmp_path / "mixed.msh"
	meshio.write(str(msh_path), msh, file_format="gmsh22")

	convert_msh_to_xdmf(msh_path)
	assert (tmp_path / "mixed_domain_triangle.xdmf").exists()
	assert (tmp_path / "mixed_domain_quad.xdmf").exists()


def test_convert_msh_to_xdmf_mixed_elements_content(tmp_path: Path) -> None:
	"""Verify that mixed-element conversion preserves connectivity and coordinates."""
	expected_points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 1.5, 0]])
	expected_tri = np.array([[2, 3, 4]])
	expected_quad = np.array([[0, 1, 2, 3]])

	cells = [("triangle", expected_tri), ("quad", expected_quad)]
	msh = meshio.Mesh(expected_points, cells)  # type: ignore
	msh_path = tmp_path / "mixed.msh"
	meshio.write(str(msh_path), msh, file_format="gmsh22")

	convert_msh_to_xdmf(msh_path)

	tri_mesh = meshio.read(tmp_path / "mixed_domain_triangle.xdmf")
	np.testing.assert_allclose(tri_mesh.points, expected_points, atol=1e-10)
	assert tri_mesh.cells[0].type == "triangle"
	np.testing.assert_array_equal(tri_mesh.cells[0].data, expected_tri)

	quad_mesh = meshio.read(tmp_path / "mixed_domain_quad.xdmf")
	np.testing.assert_allclose(quad_mesh.points, expected_points, atol=1e-10)
	assert quad_mesh.cells[0].type == "quad"
	np.testing.assert_array_equal(quad_mesh.cells[0].data, expected_quad)


def test_convert_msh_to_xdmf_missing_physical_tags(tmp_path: Path, caplog) -> None:  # type: ignore
	"""Trigger warning for missing physical tags."""
	points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
	cells = [("triangle", np.array([[0, 1, 2]]))]
	# Intentionally omitted cell_data (no gmsh:physical)
	msh = meshio.Mesh(points, cells)  # type: ignore
	msh_path = tmp_path / "no_tags.msh"
	meshio.write(str(msh_path), msh, file_format="gmsh22")

	convert_msh_to_xdmf(msh_path)


def test_convert_msh_to_xdmf_cell_extraction_error(dummy_msh_2d: Path) -> None:
	"""Trigger the 'except ValueError: continue' block."""
	with patch("meshio.Mesh.get_cells_type", side_effect=ValueError("Mock Error")):
		convert_msh_to_xdmf(dummy_msh_2d)


def test_convert_msh_to_xdmf_physical_tag_error(tmp_path: Path, caplog) -> None:  # type: ignore
	"""Trigger the 'Could not extract physical tags' warning."""
	msh_path = tmp_path / "tag_error.msh"
	points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
	cells = [("triangle", np.array([[0, 1, 2]]))]
	cell_data = {"gmsh:physical": [np.array([1])]}
	msh = meshio.Mesh(points, cells, cell_data=cell_data)  # type: ignore
	meshio.write(str(msh_path), msh, file_format="gmsh22")

	with caplog.at_level("WARNING", logger="rosaly_hydrogels.io.mesh"):
		with patch("meshio.Mesh.get_cell_data", side_effect=ValueError("Tag Error")):
			convert_msh_to_xdmf(msh_path)

	assert "Could not extract physical tags" in caplog.text


def test_load_mesh_data_missing_domain_exact(tmp_path: Path) -> None:
	"""Trigger the FileNotFoundError for missing domain file."""
	base_path = tmp_path / "completely_missing"
	with pytest.raises(FileNotFoundError, match="Domain mesh not found"):
		load_mesh_data(base_path)


def test_mesh_round_trip_integration(tmp_path: Path) -> None:
	"""Test the complete flow from .msh creation to DOLFIN object loading.

	This ensures that physical tags (markers) are preserved through the
	meshio-to-dolfin transition.

	Args:
	    tmp_path: Pytest fixture for a temporary directory.
	"""
	msh_path = tmp_path / "integration.msh"

	points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
	cells = [("triangle", np.array([[0, 1, 2], [1, 3, 2]])), ("line", np.array([[0, 1]]))]
	# Physical tags: 11 for Triangles, 22 for Lines
	cell_data = {"gmsh:physical": [np.array([11, 11]), np.array([22])]}
	mesh_obj = meshio.Mesh(points, cells, cell_data=cell_data)  # type: ignore
	meshio.write(str(msh_path), mesh_obj, file_format="gmsh22", binary=False)

	convert_msh_to_xdmf(msh_path, prune_z=False)

	base_name = msh_path.parent / msh_path.stem
	mesh, domains, boundaries, points_mf = load_mesh_data(base_name)

	actual_coords = mesh.coordinates()
	assert actual_coords == pytest.approx(points, rel=1e-6, abs=1e-9)

	cell_vertices = mesh.cells()[0]
	assert set(cell_vertices) == {0, 1, 2}

	assert isinstance(mesh, dolfin.Mesh)
	assert mesh.num_cells() == 2

	assert domains.array()[0] == 11

	assert 22 in boundaries.array()

	assert points_mf.size() == mesh.num_vertices()
	assert all(val == 0 for val in points_mf.array())


def test_load_mesh_data_missing_boundary_warning(tmp_path: Path) -> None:
	"""Trigger dolfin.warning when boundary file is missing."""
	msh_path = tmp_path / "test_missing_b.msh"
	points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
	cells = [("triangle", np.array([[0, 1, 2]]))]
	expected_tag = 1
	cell_data = {"gmsh:physical": [np.array([expected_tag])]}
	msh = meshio.Mesh(points, cells, cell_data=cell_data)  # type: ignore
	meshio.write(str(msh_path), msh, file_format="gmsh22")

	convert_msh_to_xdmf(msh_path)

	base_name = tmp_path / "test_missing_b"
	(tmp_path / "test_missing_b_boundaries.xdmf").unlink(missing_ok=True)
	(tmp_path / "test_missing_b_boundaries.h5").unlink(missing_ok=True)

	mesh, _domains, boundaries, _points_mf = load_mesh_data(base_name)

	assert isinstance(mesh, dolfin.Mesh)

	found_tags = set(boundaries.array())
	assert expected_tag not in found_tags

	assert len(found_tags) == 1


def test_mesh_geometric_integrity(tmp_path: Path):
	"""Verify that vertex coordinates and cell-vertex mapping are preserved.

	This addresses the requirement to verify point positions and vertex
	indices for both primitives (cells) and boundaries (facets).
	"""
	msh_path = tmp_path / "integrity.msh"

	points = np.array([[0.1, 0.2, 0.0], [1.1, 0.2, 0.0], [0.1, 1.2, 0.0]])
	cells = [
		("triangle", np.array([[0, 1, 2]])),
		("line", np.array([[1, 2]])),  # Hypotenuse
	]
	cell_data = {"gmsh:physical": [np.array([101]), np.array([202])]}
	msh = meshio.Mesh(points, cells, cell_data=cell_data)  # type: ignore
	meshio.write(str(msh_path), msh, file_format="gmsh22")

	convert_msh_to_xdmf(msh_path, prune_z=True)
	base_name = msh_path.parent / msh_path.stem
	mesh, _domains, boundaries, _ = load_mesh_data(base_name)

	actual_coords = mesh.coordinates()
	expected_coords = points[:, :2]  # Pruned Z
	for p_exp in expected_coords:
		assert any(np.allclose(p_exp, p_act, atol=1e-10) for p_act in actual_coords)

	found_cell = mesh.cells()[0]
	assert set(found_cell) == {0, 1, 2}

	facet_found = False
	for facet in dolfin.facets(mesh):
		facet_vertices = set(facet.entities(0))
		if facet_vertices == {1, 2}:
			assert boundaries.array()[facet.index()] == 202
			facet_found = True

	assert facet_found, "The tagged boundary edge [1, 2] was not found in the loaded mesh."
