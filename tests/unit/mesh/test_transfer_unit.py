r"""Unit tests for :mod:`fenicsoft.mesh.transfer`: parent mesh to submesh tags and fields.

``UnitCubeMesh(4, 4, 4)`` split at ``x = 0.5`` (stand-in for a full / core mesh pair). Requires ``dolfin``.
"""

import dolfin
import numpy as np
import pytest

from fenicsoft.mesh.transfer import (
	build_dg0_gather_map,
	build_indicator_meshfunction,
	build_p1_gather_map,
	extract_submesh_by_tags,
	project_facet_tags,
	transfer_dg0_field,
	transfer_field_by_interpolation,
	transfer_p1_field,
)

LEFT_TAG = 1
RIGHT_TAG = 2


@pytest.fixture
def half_tagged_mesh():
	r"""UnitCubeMesh with cells tagged 1 (``x_mid <= 0.5``) or 2 (``x_mid > 0.5``)."""
	mesh = dolfin.UnitCubeMesh(4, 4, 4)
	domains_mf = dolfin.MeshFunction("size_t", mesh, mesh.topology().dim())
	for cell in dolfin.cells(mesh):
		domains_mf[cell] = LEFT_TAG if cell.midpoint().x() <= 0.5 else RIGHT_TAG
	return mesh, domains_mf


def test_build_indicator_meshfunction_marks_only_selected_tags(half_tagged_mesh) -> None:
	r"""The indicator is 1 on cells of the requested tag and 0 elsewhere."""
	mesh, domains_mf = half_tagged_mesh

	indicator = build_indicator_meshfunction(mesh, domains_mf, tags=[LEFT_TAG])

	for cell in dolfin.cells(mesh):
		expected = 1 if domains_mf[cell] == LEFT_TAG else 0
		assert indicator[cell] == expected


def test_build_indicator_meshfunction_multiple_tags(half_tagged_mesh) -> None:
	r"""Several tags combine into one indicator."""
	mesh, domains_mf = half_tagged_mesh

	indicator = build_indicator_meshfunction(mesh, domains_mf, tags=[LEFT_TAG, RIGHT_TAG])

	assert all(indicator[cell] == 1 for cell in dolfin.cells(mesh))


def test_extract_submesh_by_tags_keeps_only_selected_region(half_tagged_mesh) -> None:
	r"""The submesh holds only the requested tag's cells (all at ``x <= 0.5``)."""
	mesh, domains_mf = half_tagged_mesh
	n_left_cells = sum(1 for cell in dolfin.cells(mesh) if domains_mf[cell] == LEFT_TAG)

	submesh, sub_domains_mf = extract_submesh_by_tags(mesh, domains_mf, tags=[LEFT_TAG])

	assert submesh.num_cells() == n_left_cells
	assert all(coord[0] <= 0.5 + 1e-9 for coord in submesh.coordinates())
	assert all(val == LEFT_TAG for val in sub_domains_mf.array())


def test_extract_submesh_by_tags_preserves_fine_grained_tags() -> None:
	r"""A submesh extracted from two tags keeps both tags distinct and drops the excluded one."""
	mesh = dolfin.UnitCubeMesh(4, 4, 4)
	domains_mf = dolfin.MeshFunction("size_t", mesh, mesh.topology().dim())
	for cell in dolfin.cells(mesh):
		if cell.midpoint().x() > 0.5:
			domains_mf[cell] = 99  # excluded region
		elif cell.midpoint().y() <= 0.5:
			domains_mf[cell] = LEFT_TAG
		else:
			domains_mf[cell] = RIGHT_TAG

	submesh, sub_domains_mf = extract_submesh_by_tags(mesh, domains_mf, tags=[LEFT_TAG, RIGHT_TAG])

	found_tags = set(sub_domains_mf.array().tolist())
	assert found_tags == {LEFT_TAG, RIGHT_TAG}
	assert 99 not in found_tags


def test_p1_gather_map_transfers_field_exactly(half_tagged_mesh) -> None:
	r"""The P1 gather map reproduces a linear parent field on the submesh to 1e-12."""
	mesh, domains_mf = half_tagged_mesh
	submesh, _ = extract_submesh_by_tags(mesh, domains_mf, tags=[LEFT_TAG])

	parent_space = dolfin.FunctionSpace(mesh, "CG", 1)
	sub_space = dolfin.FunctionSpace(submesh, "CG", 1)

	parent_function = dolfin.interpolate(dolfin.Expression("1.0 + 2*x[0] - 3*x[1] + 0.5*x[2]", degree=1), parent_space)
	sub_function = dolfin.Function(sub_space)

	gather_map = build_p1_gather_map(submesh, parent_space, sub_space)
	transfer_p1_field(parent_function, sub_function, gather_map)

	expected = dolfin.interpolate(dolfin.Expression("1.0 + 2*x[0] - 3*x[1] + 0.5*x[2]", degree=1), sub_space)

	np.testing.assert_allclose(sub_function.vector().get_local(), expected.vector().get_local(), atol=1e-12, rtol=0.0)


def test_p1_gather_map_rejects_non_p1_spaces(half_tagged_mesh) -> None:
	r"""build_p1_gather_map raises ValueError for P2 or vector spaces."""
	mesh, domains_mf = half_tagged_mesh
	submesh, _ = extract_submesh_by_tags(mesh, domains_mf, tags=[LEFT_TAG])

	parent_p2 = dolfin.FunctionSpace(mesh, "CG", 2)
	sub_p2 = dolfin.FunctionSpace(submesh, "CG", 2)
	with pytest.raises(ValueError):
		build_p1_gather_map(submesh, parent_p2, sub_p2)

	parent_vector = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	sub_vector = dolfin.VectorFunctionSpace(submesh, "CG", 1)
	with pytest.raises(ValueError):
		build_p1_gather_map(submesh, parent_vector, sub_vector)


def test_dg0_gather_map_transfers_scalar_field_exactly(half_tagged_mesh) -> None:
	r"""The DG0 gather map reproduces a scalar DG0 field to 1e-10."""
	mesh, domains_mf = half_tagged_mesh
	submesh, _ = extract_submesh_by_tags(mesh, domains_mf, tags=[LEFT_TAG])

	parent_space = dolfin.FunctionSpace(mesh, "DG", 0)
	sub_space = dolfin.FunctionSpace(submesh, "DG", 0)

	expr = dolfin.Expression("1.0 + 2*x[0] - 3*x[1] + 0.5*x[2]", degree=1)
	parent_function = dolfin.project(expr, parent_space)
	sub_function = dolfin.Function(sub_space)

	gather_map = build_dg0_gather_map(submesh, parent_space, sub_space)
	transfer_dg0_field(parent_function, sub_function, gather_map)

	expected = dolfin.project(expr, sub_space)

	np.testing.assert_allclose(sub_function.vector().get_local(), expected.vector().get_local(), atol=1e-10, rtol=0.0)


def test_dg0_gather_map_transfers_vector_field_exactly(half_tagged_mesh) -> None:
	r"""The DG0 gather map reproduces a vector DG0 field (e.g. ``f0``) to 1e-10."""
	mesh, domains_mf = half_tagged_mesh
	submesh, _ = extract_submesh_by_tags(mesh, domains_mf, tags=[LEFT_TAG])

	parent_space = dolfin.VectorFunctionSpace(mesh, "DG", 0)
	sub_space = dolfin.VectorFunctionSpace(submesh, "DG", 0)

	expr = dolfin.Expression(("x[0]", "x[1] + 1.0", "x[2] - 0.5"), degree=1)
	parent_function = dolfin.project(expr, parent_space)
	sub_function = dolfin.Function(sub_space)

	gather_map = build_dg0_gather_map(submesh, parent_space, sub_space)
	transfer_dg0_field(parent_function, sub_function, gather_map)

	expected = dolfin.project(expr, sub_space)

	np.testing.assert_allclose(sub_function.vector().get_local(), expected.vector().get_local(), atol=1e-10, rtol=0.0)


def test_dg0_gather_map_rejects_non_degree_zero_spaces(half_tagged_mesh) -> None:
	r"""build_dg0_gather_map raises ValueError for a CG1 space."""
	mesh, domains_mf = half_tagged_mesh
	submesh, _ = extract_submesh_by_tags(mesh, domains_mf, tags=[LEFT_TAG])

	parent_p1 = dolfin.FunctionSpace(mesh, "CG", 1)
	sub_p1 = dolfin.FunctionSpace(submesh, "CG", 1)
	with pytest.raises(ValueError):
		build_dg0_gather_map(submesh, parent_p1, sub_p1)


def test_dg0_gather_map_rejects_mismatched_value_shape(half_tagged_mesh) -> None:
	r"""build_dg0_gather_map raises ValueError for scalar vs vector spaces."""
	mesh, domains_mf = half_tagged_mesh
	submesh, _ = extract_submesh_by_tags(mesh, domains_mf, tags=[LEFT_TAG])

	parent_scalar = dolfin.FunctionSpace(mesh, "DG", 0)
	sub_vector = dolfin.VectorFunctionSpace(submesh, "DG", 0)
	with pytest.raises(ValueError):
		build_dg0_gather_map(submesh, parent_scalar, sub_vector)


def test_project_facet_tags_preserves_boundary_marker(half_tagged_mesh) -> None:
	r"""A facet tag on the ``x = 0`` face survives submesh extraction on the same face."""
	mesh, domains_mf = half_tagged_mesh
	# ``Facet.exterior()`` reports False for every facet until facet-cell
	# connectivity has been built -- ``mesh.init()`` (with no arguments,
	# building all entity/connectivity data) must run before relying on it.
	mesh.init()
	boundaries_mf = dolfin.MeshFunction("size_t", mesh, mesh.topology().dim() - 1)
	boundaries_mf.set_all(0)
	clamp_tag = 42
	for facet in dolfin.facets(mesh):
		if facet.exterior() and abs(facet.midpoint().x()) < 1e-9:
			boundaries_mf[facet] = clamp_tag

	submesh, _ = extract_submesh_by_tags(mesh, domains_mf, tags=[LEFT_TAG])
	sub_boundaries_mf = project_facet_tags(submesh, boundaries_mf)

	tagged_sub_facets = [f for f in dolfin.facets(submesh) if sub_boundaries_mf[f] == clamp_tag]
	assert len(tagged_sub_facets) > 0
	for facet in tagged_sub_facets:
		assert abs(facet.midpoint().x()) < 1e-9


def test_transfer_field_by_interpolation_matches_p2_field(half_tagged_mesh) -> None:
	r"""The interpolation fallback transfers a quadratic P2 field to 1e-10."""
	mesh, domains_mf = half_tagged_mesh
	submesh, _ = extract_submesh_by_tags(mesh, domains_mf, tags=[LEFT_TAG])

	parent_space = dolfin.FunctionSpace(mesh, "CG", 2)
	sub_space = dolfin.FunctionSpace(submesh, "CG", 2)

	expr = dolfin.Expression("x[0]*x[0] + x[1] - 0.5*x[2]*x[2]", degree=2)
	parent_function = dolfin.interpolate(expr, parent_space)
	sub_function = dolfin.Function(sub_space)

	transfer_field_by_interpolation(parent_function, sub_function)

	expected = dolfin.interpolate(expr, sub_space)
	np.testing.assert_allclose(sub_function.vector().get_local(), expected.vector().get_local(), atol=1e-10, rtol=0.0)
