"""Unit tests of the subdomain indicators (DG0 cell indicator, CG1 interior-vertex indicator)."""

from pathlib import Path
from typing import Callable

import dolfin
import numpy as np
import pytest

from fenicsoft.materials import domain_fields

INSIDE, OUTSIDE, N = 1, 2, 4


@pytest.fixture(name="tagged")
def fixture_tagged() -> tuple[dolfin.Mesh, dolfin.MeshFunction]:
	"""Unit cube, cells with x_mid < 1/2 tagged INSIDE, the others OUTSIDE."""
	mesh = dolfin.UnitCubeMesh(N, N, N)
	domains = dolfin.MeshFunction("size_t", mesh, 3, OUTSIDE)
	for cell in dolfin.cells(mesh):
		if cell.midpoint().x() < 0.5:
			domains.set_value(cell.index(), INSIDE)
	return mesh, domains


def test_cell_indicator_measures_the_tagged_volume(tagged: tuple[dolfin.Mesh, dolfin.MeshFunction]) -> None:
	"""The integral of chi_T is the tagged volume 1/2; values in {0, 1}."""
	mesh, domains = tagged
	chi = domain_fields.cell_indicator(mesh, domains, [INSIDE])
	assert dolfin.assemble(chi * dolfin.dx(domain=mesh)) == pytest.approx(0.5, rel=1e-12)
	assert set(np.unique(chi.vector().get_local())) <= {0.0, 1.0}
	assert chi(0.1, 0.5, 0.5) == pytest.approx(1.0, abs=1e-12)
	assert chi(0.9, 0.5, 0.5) == pytest.approx(0.0, abs=1e-12)


def test_interior_vertex_indicator_is_zero_on_the_interface(tagged: tuple[dolfin.Mesh, dolfin.MeshFunction]) -> None:
	"""chi_T^int = 1 for x < 1/2, 0 on the interface x = 1/2 and beyond."""
	mesh, domains = tagged
	chi = domain_fields.interior_vertex_indicator(mesh, domains, [INSIDE])
	x = chi.function_space().tabulate_dof_coordinates()[:, 0]
	values = chi.vector().get_local()
	np.testing.assert_allclose(values, (x < 0.5 - 1e-12).astype(float), rtol=0.0, atol=1e-12)


def test_cell_indicator_without_tags_is_zero(tagged: tuple[dolfin.Mesh, dolfin.MeshFunction]) -> None:
	"""An empty tag set gives chi_T = 0."""
	mesh, domains = tagged
	chi = domain_fields.cell_indicator(mesh, domains, [])
	assert not np.any(chi.vector().get_local())


_MPI_GHOST_SCRIPT = """
import dolfin
from fenicsoft.materials import domain_fields

dolfin.parameters["ghost_mode"] = "shared_facet"
mesh = dolfin.UnitCubeMesh(4, 4, 4)
domains = dolfin.MeshFunction("size_t", mesh, 3, 2)
for cell in dolfin.cells(mesh):  # regular cells only: the ghost tags stay at 2 (as with SubDomain.mark)
    if cell.midpoint().x() < 0.5:
        domains.set_value(cell.index(), 1)
chi = domain_fields.cell_indicator(mesh, domains, [1])
values = chi.vector().get_local()
dofmap = chi.function_space().dofmap()
n_wrong = 0
# No assert before the collectives: a failing rank would leave the other one blocked in MPI.sum.
for local_i in range(mesh.num_cells()):  # ghost cells included
    dof = dofmap.cell_dofs(local_i)[0]
    if dof < values.size:  # owned dof
        n_wrong += values[dof] != float(dolfin.Cell(mesh, local_i).midpoint().x() < 0.5)
n_wrong_total = dolfin.MPI.sum(mesh.mpi_comm(), float(n_wrong))
volume = dolfin.assemble(chi * dolfin.dx(domain=mesh))
assert n_wrong_total == 0, n_wrong_total
assert abs(volume - 0.5) < 1e-12, volume
print("GHOST_OK", flush=True)
"""


def test_cell_indicator_with_ghost_cells(tmp_path: Path, run_mpi: Callable) -> None:
	"""Under ``mpirun -n 2`` with ``ghost_mode = "shared_facet"`` and untagged ghost cells: chi_T is exact.

	Every owned dof (on a regular or a ghost cell) holds its cell indicator, and the tagged volume is 1/2.
	"""
	script = tmp_path / "ghost_case.py"
	script.write_text(_MPI_GHOST_SCRIPT, encoding="utf-8")

	result = run_mpi(script, timeout=120.0)

	assert result.returncode == 0, result.stderr[-2000:]
	assert result.stdout.count("GHOST_OK") == 2
