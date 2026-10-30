r"""Unit tests for :func:`~fenicsoft.io.mesh.convert_msh_to_xdmf` and :func:`~fenicsoft.io.mesh.load_mesh_data`.

Requires ``dolfin`` and ``meshio``.
"""

from pathlib import Path

import dolfin
import meshio
import numpy as np
import pytest

from fenicsoft.io.mesh import convert_msh_to_xdmf, load_mesh_data


@pytest.fixture
def dummy_msh_2d(tmp_path: Path) -> Path:
	r"""2D ``.msh`` file: one triangle (tag 1) and one line (tag 2)."""
	points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
	cells = [("triangle", np.array([[0, 1, 2]])), ("line", np.array([[0, 1]]))]
	cell_data = {"gmsh:physical": [np.array([1]), np.array([2])]}
	mesh = meshio.Mesh(points, cells, cell_data=cell_data)  # type:ignore

	msh_path = tmp_path / "test_2d.msh"
	meshio.write(str(msh_path), mesh, file_format="gmsh22", binary=False)
	return msh_path


def test_convert_msh_to_xdmf_2d_creation(dummy_msh_2d: Path) -> None:
	r"""A 2D mesh produces ``*_domain.xdmf`` and ``*_boundaries.xdmf``."""
	convert_msh_to_xdmf(dummy_msh_2d, prune_z=True)

	assert (dummy_msh_2d.parent / "test_2d_domain.xdmf").exists()
	assert (dummy_msh_2d.parent / "test_2d_boundaries.xdmf").exists()


def test_convert_msh_to_xdmf_pruning(dummy_msh_2d: Path) -> None:
	r"""prune_z=True leaves 2D points."""
	convert_msh_to_xdmf(dummy_msh_2d, prune_z=True)

	domain_mesh = meshio.read(str(dummy_msh_2d.parent / "test_2d_domain.xdmf"))
	assert domain_mesh.points.shape[1] == 2


def test_convert_msh_to_xdmf_missing_file() -> None:
	r"""A missing ``.msh`` raises FileNotFoundError."""
	with pytest.raises(FileNotFoundError):
		convert_msh_to_xdmf(Path("non_existent.msh"))


def test_convert_msh_to_xdmf_3d_with_pruning_warning(tmp_path: Path, caplog) -> None:  # type: ignore
	r"""prune_z=True on a 3D mesh is ignored with a warning."""
	caplog.set_level("WARNING", logger="fenicsoft.io.mesh")
	points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
	cells = [("tetra", np.array([[0, 1, 2, 3]]))]
	msh = meshio.Mesh(points, cells)  # type: ignore
	msh_path = tmp_path / "test_3d.msh"
	meshio.write(str(msh_path), msh, file_format="gmsh22")

	convert_msh_to_xdmf(msh_path, prune_z=True)
	assert "Argument 'prune_z=True' ignored for 3D mesh" in caplog.text


def test_convert_msh_to_xdmf_mixed_elements_naming(tmp_path: Path) -> None:
	r"""Mixed triangle/quad meshes give one ``*_domain_<type>.xdmf`` per cell type."""
	points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 1.5, 0]])
	cells = [("triangle", np.array([[2, 3, 4]])), ("quad", np.array([[0, 1, 2, 3]]))]
	msh = meshio.Mesh(points, cells)  # type: ignore
	msh_path = tmp_path / "mixed.msh"
	meshio.write(str(msh_path), msh, file_format="gmsh22")

	convert_msh_to_xdmf(msh_path)
	assert (tmp_path / "mixed_domain_triangle.xdmf").exists()
	assert (tmp_path / "mixed_domain_quad.xdmf").exists()


def test_convert_msh_to_xdmf_mixed_elements_content(tmp_path: Path) -> None:
	r"""Each per-type file keeps the points and the cell connectivity."""
	expected_points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 1.5, 0]])
	expected_tri = np.array([[2, 3, 4]])
	expected_quad = np.array([[0, 1, 2, 3]])

	cells = [("triangle", expected_tri), ("quad", expected_quad)]
	msh = meshio.Mesh(expected_points, cells)  # type: ignore
	msh_path = tmp_path / "mixed.msh"
	meshio.write(str(msh_path), msh, file_format="gmsh22")

	convert_msh_to_xdmf(msh_path)

	tri_mesh = meshio.read(tmp_path / "mixed_domain_triangle.xdmf")
	np.testing.assert_allclose(tri_mesh.points, expected_points, atol=1e-10, rtol=0.0)
	assert tri_mesh.cells[0].type == "triangle"
	np.testing.assert_array_equal(tri_mesh.cells[0].data, expected_tri)

	quad_mesh = meshio.read(tmp_path / "mixed_domain_quad.xdmf")
	np.testing.assert_allclose(quad_mesh.points, expected_points, atol=1e-10, rtol=0.0)
	assert quad_mesh.cells[0].type == "quad"
	np.testing.assert_array_equal(quad_mesh.cells[0].data, expected_quad)


def test_convert_msh_to_xdmf_missing_physical_tags(tmp_path: Path) -> None:
	r"""A mesh without ``gmsh:physical`` tags still converts: same points and triangle, no boundary file."""
	points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
	triangles = np.array([[0, 1, 2]])
	# Intentionally omitted cell_data (no gmsh:physical)
	msh = meshio.Mesh(points, [("triangle", triangles)])  # type: ignore
	msh_path = tmp_path / "no_tags.msh"
	meshio.write(str(msh_path), msh, file_format="gmsh22")

	convert_msh_to_xdmf(msh_path)

	domain = meshio.read(tmp_path / "no_tags_domain.xdmf")
	np.testing.assert_allclose(domain.points, points, rtol=0.0, atol=1e-12)
	assert domain.cells[0].type == "triangle"
	np.testing.assert_array_equal(domain.cells[0].data, triangles)
	assert not (tmp_path / "no_tags_boundaries.xdmf").exists()  # no line cells


def test_load_mesh_data_missing_domain_exact(tmp_path: Path) -> None:
	r"""A missing domain file raises FileNotFoundError ("Domain mesh not found")."""
	base_path = tmp_path / "completely_missing"
	with pytest.raises(FileNotFoundError, match="Domain mesh not found"):
		load_mesh_data(base_path)


def test_mesh_round_trip_integration(tmp_path: Path) -> None:
	r"""``.msh`` to dolfin keeps coordinates, cells, domain tag 11, boundary tag 22 and zero point tags."""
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
	r"""Without a boundary file, load_mesh_data returns a mesh and a single-valued boundary function."""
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
	r"""Pruned coordinates, cell vertices and the tagged facet (tag 202) are preserved."""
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
		assert any(np.allclose(p_exp, p_act, atol=1e-10, rtol=0.0) for p_act in actual_coords)

	found_cell = mesh.cells()[0]
	assert set(found_cell) == {0, 1, 2}

	facet_found = False
	for facet in dolfin.facets(mesh):
		facet_vertices = set(facet.entities(0))
		if facet_vertices == {1, 2}:
			assert boundaries.array()[facet.index()] == 202
			facet_found = True

	assert facet_found, "The tagged boundary edge [1, 2] was not found in the loaded mesh."
