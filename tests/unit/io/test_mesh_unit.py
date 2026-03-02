"""Unit tests for the mesh processing module.

This module validates the conversion of GMSH files to XDMF format and
ensures dimensionality detection and point pruning logic functions correctly.
"""

from pathlib import Path
from unittest.mock import patch

import meshio
import numpy as np
import pytest

from rosaly_hydrogels.io.mesh import convert_msh_to_xdmf, load_mesh_data


@pytest.fixture
def dummy_msh_2d(tmp_path: Path) -> Path:
	"""Create a temporary 2D .msh file (Triangle + Line)."""
	points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
	cells = [("triangle", np.array([[0, 1, 2]])), ("line", np.array([[0, 1]]))]
	# Physical tags: 1 for triangle, 2 for line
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

	# Read back the converted domain to check points
	domain_mesh = meshio.read(str(dummy_msh_2d.parent / "test_2d_domain.xdmf"))
	assert domain_mesh.points.shape[1] == 2


def test_convert_msh_to_xdmf_missing_file() -> None:
	"""Verify FileNotFoundError is raised for non-existent paths."""
	with pytest.raises(FileNotFoundError):
		convert_msh_to_xdmf(Path("non_existent.msh"))


def test_convert_msh_to_xdmf_3d_with_pruning_warning(tmp_path: Path, caplog) -> None:  # type: ignore
	"""Trigger warning when prune_z is attempted on a 3D mesh."""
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
	# Triangle + Quad in the same domain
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
	# Mock get_cells_type to raise ValueError
	with patch("meshio.Mesh.get_cells_type", side_effect=ValueError("Mock Error")):
		# This should now hit 'continue' and finish without raising an error
		convert_msh_to_xdmf(dummy_msh_2d)


def test_convert_msh_to_xdmf_physical_tag_error(tmp_path: Path, caplog) -> None:  # type: ignore
	"""Trigger the 'Could not extract physical tags' warning."""
	msh_path = tmp_path / "tag_error.msh"
	points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
	cells = [("triangle", np.array([[0, 1, 2]]))]
	# Provide the key, but we will mock the failure of data retrieval
	cell_data = {"gmsh:physical": [np.array([1])]}
	msh = meshio.Mesh(points, cells, cell_data=cell_data)  # type: ignore
	meshio.write(str(msh_path), msh, file_format="gmsh22")

	with patch("meshio.Mesh.get_cell_data", side_effect=ValueError("Tag Error")):
		convert_msh_to_xdmf(msh_path)

	assert "Could not extract physical tags" in caplog.text


def test_load_mesh_data_missing_domain_exact(tmp_path: Path) -> None:
	"""Trigger the FileNotFoundError for missing domain file."""
	# Use a path that definitely does not have a '_domain.xdmf' suffix
	base_path = tmp_path / "completely_missing"
	with pytest.raises(FileNotFoundError, match="Domain mesh not found"):
		load_mesh_data(base_path)
