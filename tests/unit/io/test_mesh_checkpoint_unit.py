"""Unit tests for the file-based, MPI-safe submesh/field checkpoint utilities.

Uses the same ``dolfin.UnitCubeMesh`` split by ``x <= 0.5`` / ``x > 0.5`` as
``test_mesh_transfer_unit.py`` to build a small submesh in-memory (via
``fenicsoft.io.mesh_transfer.extract_submesh_by_tags`` /
``project_facet_tags``, exactly as a rank-0-only Stage A -> Stage B cut
would), then round-trips it and a couple of fields through
``fenicsoft.io.mesh_checkpoint`` and checks the reloaded mesh/tags/fields are
identical to the in-memory originals.

These tests exercise the write/read pair in isolation, in serial, on a
throwaway directory, *before* any demo pipeline is wired around it -- per the
project's established practice of validating new mesh-I/O utilities against
a small, controlled case before trusting them against a real (and, for
mesh/MPI code, expensive-to-debug) simulation.
"""

from pathlib import Path

import dolfin
import numpy as np
import pytest

from fenicsoft.io.mesh import load_mesh_data
from fenicsoft.io.mesh_checkpoint import (
	read_function_checkpoint,
	write_function_checkpoint,
	write_submesh_to_xdmf,
)
from fenicsoft.io.mesh_transfer import extract_submesh_by_tags, project_facet_tags

LEFT_TAG = 1
RIGHT_TAG = 2
CLAMP_TAG = 42


@pytest.fixture
def cut_submesh():
	"""A small submesh with both cell and facet tags, mirroring a Stage A cut.

	Returns:
		Tuple[dolfin.Mesh, dolfin.MeshFunction, dolfin.MeshFunction]:
		``(submesh, sub_domains_mf, sub_boundaries_mf)``.
	"""
	mesh = dolfin.UnitCubeMesh(4, 4, 4)
	mesh.init()

	domains_mf = dolfin.MeshFunction("size_t", mesh, mesh.topology().dim())
	for cell in dolfin.cells(mesh):
		domains_mf[cell] = LEFT_TAG if cell.midpoint().x() <= 0.5 else RIGHT_TAG

	boundaries_mf = dolfin.MeshFunction("size_t", mesh, mesh.topology().dim() - 1)
	boundaries_mf.set_all(0)
	for facet in dolfin.facets(mesh):
		if facet.exterior() and abs(facet.midpoint().x()) < 1e-9:
			boundaries_mf[facet] = CLAMP_TAG

	submesh, sub_domains_mf = extract_submesh_by_tags(mesh, domains_mf, tags=[LEFT_TAG])
	sub_boundaries_mf = project_facet_tags(submesh, boundaries_mf)

	return submesh, sub_domains_mf, sub_boundaries_mf


def test_write_submesh_to_xdmf_round_trips_geometry_and_tags(cut_submesh, tmp_path: Path) -> None:
	"""Verify a written-then-reloaded submesh has the same cell count, cell tags, and facet tags."""
	submesh, sub_domains_mf, sub_boundaries_mf = cut_submesh
	base_path = tmp_path / "cut_mesh"

	write_submesh_to_xdmf(submesh, sub_domains_mf, sub_boundaries_mf, base_path)

	reloaded_mesh, reloaded_domains_mf, reloaded_boundaries_mf, _ = load_mesh_data(base_path)

	assert reloaded_mesh.num_cells() == submesh.num_cells()
	assert reloaded_mesh.num_vertices() == submesh.num_vertices()

	assert sorted(reloaded_domains_mf.array().tolist()) == sorted(sub_domains_mf.array().tolist())
	assert set(reloaded_domains_mf.array().tolist()) == {LEFT_TAG}

	n_clamp_original = int((sub_boundaries_mf.array() == CLAMP_TAG).sum())
	n_clamp_reloaded = int((reloaded_boundaries_mf.array() == CLAMP_TAG).sum())
	assert n_clamp_original > 0
	assert n_clamp_reloaded == n_clamp_original

	reloaded_mesh.init()
	for facet in dolfin.facets(reloaded_mesh):
		if reloaded_boundaries_mf[facet] == CLAMP_TAG:
			assert abs(facet.midpoint().x()) < 1e-9


def test_function_checkpoint_round_trips_scalar_field(cut_submesh, tmp_path: Path) -> None:
	"""Verify a scalar CG1 field survives a write_function_checkpoint/read_function_checkpoint round-trip."""
	submesh, sub_domains_mf, sub_boundaries_mf = cut_submesh
	base_path = tmp_path / "cut_mesh"
	write_submesh_to_xdmf(submesh, sub_domains_mf, sub_boundaries_mf, base_path)
	reloaded_mesh, _, _, _ = load_mesh_data(base_path)

	space_on_submesh = dolfin.FunctionSpace(submesh, "CG", 1)
	expr = dolfin.Expression("1.0 + 2*x[0] - 3*x[1] + 0.5*x[2]", degree=1)
	original = dolfin.interpolate(expr, space_on_submesh)

	checkpoint_path = tmp_path / "u_s.xdmf"
	write_function_checkpoint(original, checkpoint_path, name="u_s")

	space_on_reloaded = dolfin.FunctionSpace(reloaded_mesh, "CG", 1)
	restored = dolfin.Function(space_on_reloaded)
	read_function_checkpoint(restored, checkpoint_path, name="u_s")

	expected = dolfin.interpolate(expr, space_on_reloaded)
	np.testing.assert_allclose(restored.vector().get_local(), expected.vector().get_local(), atol=1e-10)


def test_function_checkpoint_round_trips_vector_dg0_field(cut_submesh, tmp_path: Path) -> None:
	"""Verify a vector DG0 field (e.g. the fiber orientation ``f0``) survives the checkpoint round-trip."""
	submesh, sub_domains_mf, sub_boundaries_mf = cut_submesh
	base_path = tmp_path / "cut_mesh"
	write_submesh_to_xdmf(submesh, sub_domains_mf, sub_boundaries_mf, base_path)
	reloaded_mesh, _, _, _ = load_mesh_data(base_path)

	space_on_submesh = dolfin.VectorFunctionSpace(submesh, "DG", 0)
	expr = dolfin.Expression(("x[0]", "x[1] + 1.0", "x[2] - 0.5"), degree=1)
	original = dolfin.project(expr, space_on_submesh)

	checkpoint_path = tmp_path / "f0.xdmf"
	write_function_checkpoint(original, checkpoint_path, name="f0")

	space_on_reloaded = dolfin.VectorFunctionSpace(reloaded_mesh, "DG", 0)
	restored = dolfin.Function(space_on_reloaded)
	read_function_checkpoint(restored, checkpoint_path, name="f0")

	expected = dolfin.project(expr, space_on_reloaded)
	np.testing.assert_allclose(restored.vector().get_local(), expected.vector().get_local(), atol=1e-10)


def test_read_function_checkpoint_rejects_wrong_name(cut_submesh, tmp_path: Path) -> None:
	"""Verify reading back under a wrong name raises, rather than silently returning zeros."""
	submesh, sub_domains_mf, sub_boundaries_mf = cut_submesh
	base_path = tmp_path / "cut_mesh"
	write_submesh_to_xdmf(submesh, sub_domains_mf, sub_boundaries_mf, base_path)
	reloaded_mesh, _, _, _ = load_mesh_data(base_path)

	space_on_submesh = dolfin.FunctionSpace(submesh, "CG", 1)
	original = dolfin.interpolate(dolfin.Expression("1.0 + x[0]", degree=1), space_on_submesh)

	checkpoint_path = tmp_path / "mislabeled.xdmf"
	write_function_checkpoint(original, checkpoint_path, name="u_s")

	space_on_reloaded = dolfin.FunctionSpace(reloaded_mesh, "CG", 1)
	restored = dolfin.Function(space_on_reloaded)
	with pytest.raises(RuntimeError):
		read_function_checkpoint(restored, checkpoint_path, name="wrong_name")
