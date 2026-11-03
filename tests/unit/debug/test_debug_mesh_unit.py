r"""Unit tests for :mod:`fenicsoft.debug.mesh`: size statistics, tag checks, quality check (requires ``dolfin``)."""

import math
from pathlib import Path
from typing import Callable

import dolfin
import pytest

from fenicsoft.debug.mesh import (
	check_mesh_quality,
	get_mesh_object_size_stats,
	tagging_sanity_check,
)


@pytest.fixture
def simple_mesh() -> dolfin.Mesh:
	r"""2x2 unit square mesh."""
	return dolfin.UnitSquareMesh(2, 2)


def test_get_mesh_object_size_stats_values(simple_mesh: dolfin.Mesh) -> None:
	r"""Size statistics are floats with mean > 0 and std >= 0."""
	mean_h, std_h = get_mesh_object_size_stats(simple_mesh)

	assert isinstance(mean_h, float)
	assert isinstance(std_h, float)
	assert mean_h > 0.0
	assert std_h >= 0.0


def test_get_mesh_object_size_stats_zero_vol() -> None:
	r"""An empty mesh gives NaN mean and std."""
	mesh = dolfin.Mesh()
	mean_h, std_h = get_mesh_object_size_stats(mesh)

	assert math.isnan(mean_h)
	assert math.isnan(std_h)


def test_tagging_sanity_check_logic(simple_mesh: dolfin.Mesh) -> None:
	r"""The tag check passes on matching tags and raises on missing or unexpected ones."""
	dim = simple_mesh.topology().dim()
	domains_mf = dolfin.MeshFunction("size_t", simple_mesh, dim, 1)
	boundaries_mf = dolfin.MeshFunction("size_t", simple_mesh, dim - 1, 1)

	tagging_sanity_check(domains_mf, boundaries_mf, [1])  # type: ignore

	with pytest.raises(Exception):
		tagging_sanity_check(domains_mf, boundaries_mf, [1, 2])  # type: ignore

	with pytest.raises(Exception):
		tagging_sanity_check(domains_mf, boundaries_mf, [2])  # type: ignore


def test_tagging_sanity_check_fails_missing(simple_mesh: dolfin.Mesh) -> None:
	r"""A missing expected tag raises ``RuntimeError("Missing expected tags")``."""
	dim = simple_mesh.topology().dim()
	domains_mf = dolfin.MeshFunction("size_t", simple_mesh, dim, 1)
	boundaries_mf = dolfin.MeshFunction("size_t", simple_mesh, dim - 1, 2)

	with pytest.raises(RuntimeError, match="Missing expected tags"):
		tagging_sanity_check(domains_mf, boundaries_mf, [1, 2, 3])  # type: ignore


def test_check_mesh_quality_export(simple_mesh: dolfin.Mesh, tmp_path: Path) -> None:
	r"""Quality is in [0, 1] and ``bad_elements.pvd`` is written when the threshold (2.0) is not met."""
	# Force a "bad" threshold to trigger export logic
	min_q = check_mesh_quality(simple_mesh, threshold=2.0, output_dir=tmp_path)

	assert 0.0 <= min_q <= 1.0
	assert (tmp_path / "bad_elements.pvd").exists()


def test_tagging_sanity_check_fails_unexpected(simple_mesh: dolfin.Mesh) -> None:
	r"""An unlisted tag (99) raises ``RuntimeError("Found unexpected/undefined tags")``."""
	dim = simple_mesh.topology().dim()
	# Tag with 99, but only tell the checker to expect [1, 2]
	domains_mf = dolfin.MeshFunction("size_t", simple_mesh, dim, 99)
	boundaries_mf = dolfin.MeshFunction("size_t", simple_mesh, dim - 1, 2)

	with pytest.raises(RuntimeError, match="Found unexpected/undefined tags"):
		tagging_sanity_check(domains_mf, boundaries_mf, [1, 2])  # type: ignore


def test_get_mesh_object_size_stats_tiny_volume() -> None:
	r"""A collapsed mesh (all vertices at 0) gives mean = std = 0."""
	# Create a 1D-like mesh in 2D space that has zero area/volume
	mesh = dolfin.UnitSquareMesh(1, 1)
	# Move all vertices to 0 to collapse the volume
	mesh.coordinates()[:] = 0.0

	mean_h, std_h = get_mesh_object_size_stats(mesh)

	assert mean_h == 0.0
	assert std_h == 0.0


def test_check_mesh_quality_trigger_warning_branch(simple_mesh, tmp_path):  # type: ignore
	r"""With threshold 1.1, the bad-elements ``.pvd`` collection is written in ``output_dir``."""
	output_dir = tmp_path / "mesh_quality_report"

	min_q = check_mesh_quality(simple_mesh, threshold=1.1, output_dir=output_dir)

	pvd_file = output_dir / "bad_elements.pvd"
	assert pvd_file.exists()
	with open(pvd_file, "r") as f:
		content = f.read()
		assert "Collection" in content

	assert 0.0 <= min_q <= 1.0


def test_check_mesh_quality_non_root_rank_exports_silently(
	simple_mesh: dolfin.Mesh, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
	r"""On a non-root rank (``MPI.rank`` patched to 1), the ``.pvd`` is still written but nothing is printed."""
	monkeypatch.setattr(dolfin.MPI, "rank", lambda comm: 1)
	output_dir = tmp_path / "non_root_report"

	min_q = check_mesh_quality(simple_mesh, threshold=1.1, output_dir=output_dir)

	assert (output_dir / "bad_elements.pvd").exists()
	assert capsys.readouterr().out == ""
	assert 0.0 <= min_q <= 1.0


def test_check_mesh_quality_high_quality_no_export(simple_mesh: dolfin.Mesh, tmp_path: Path) -> None:
	r"""With threshold 1e-9, nothing is exported."""
	output_dir = tmp_path / "high_quality_test"

	# Execution with a very low threshold
	min_q = check_mesh_quality(simple_mesh, threshold=1e-9, output_dir=output_dir)

	# Verification: The directory and file should NOT be created
	assert not (output_dir / "bad_elements.pvd").exists()
	assert min_q > 1e-9


def test_exact_quality_value():
	r"""Right isosceles triangles give the normalized 2D quality :math:`2(\sqrt{2} - 1)`."""
	mesh = dolfin.UnitSquareMesh(1, 1)
	min_q = check_mesh_quality(mesh)

	expected = 2 * (math.sqrt(2) - 1)
	assert min_q == pytest.approx(expected, abs=1e-7)


def test_pathological_mesh_detection(tmp_path: Path):
	r"""A sliver (base 1, height :math:`h = 10^{-6}`) has quality :math:`q \approx 8h^2` and is exported."""
	h_geom = 1e-6
	mesh = dolfin.Mesh()
	editor = dolfin.MeshEditor()
	editor.open(mesh, "triangle", 2, 2)
	editor.init_vertices(3)
	editor.init_cells(1)
	editor.add_vertex(0, [0, 0])
	editor.add_vertex(1, [1, 0])
	editor.add_vertex(2, [0.5, h_geom])
	editor.add_cell(0, [0, 1, 2])
	editor.close()

	output_dir = tmp_path / "pathology_report"

	min_q = check_mesh_quality(mesh, threshold=0.1, output_dir=output_dir)
	expected_q = 8.0 * (h_geom**2)
	assert min_q == pytest.approx(expected_q, rel=1e-3)
	assert (output_dir / "bad_elements.pvd").exists()


def test_mpi_tagging_consistency() -> None:
	r"""The tag check passes on a ``UnitCubeMesh`` with uniform tags (gathered over MPI ranks)."""
	mesh = dolfin.UnitCubeMesh(4, 4, 4)
	_comm = mesh.mpi_comm()

	domains_mf = dolfin.MeshFunction("size_t", mesh, 3, 10)  # All cells tagged 10
	boundaries_mf = dolfin.MeshFunction("size_t", mesh, 2, 20)  # All facets tagged 20

	# Every rank contributes its local tags, check if global set matches [10, 20]
	try:
		tagging_sanity_check(domains_mf, boundaries_mf, [10, 20])  # type: ignore
	except Exception as e:
		pytest.fail(f"MPI Tagging check failed: {e}")


_MPI_QUALITY_SCRIPT = """
import sys
import dolfin
from fenicsoft.debug.mesh import check_mesh_quality, get_mesh_object_size_stats

mesh = dolfin.UnitSquareMesh(8, 8)
rank = dolfin.MPI.rank(mesh.mpi_comm())
if rank == 0:
    # Flatten only the cells of rank 0: ranks now disagree on their local minimum quality
    mesh.coordinates()[:, 1] *= 1e-3
min_q = check_mesh_quality(mesh, threshold=1e-2, output_dir=sys.argv[1])
mean_h, std_h = get_mesh_object_size_stats(mesh)
print(f"RANK {rank} MINQ {min_q:.17g} MEANH {mean_h:.17g}", flush=True)
"""


def test_check_mesh_quality_mpi_ranks_agree_and_export(tmp_path: Path, run_mpi: Callable) -> None:
	r"""Under ``mpirun -n 2``, with bad cells on rank 0 only, both ranks return the global minimum and export.

	Before the global reduction, rank 1 skipped the collective ``.pvd`` write that rank 0 entered (hang); the
	launcher timeout turns such a hang into a failure. ``get_mesh_object_size_stats`` also agrees on both ranks.
	"""
	script = tmp_path / "quality_case.py"
	script.write_text(_MPI_QUALITY_SCRIPT, encoding="utf-8")
	output_dir = tmp_path / "quality_report"

	result = run_mpi(script, [str(output_dir)])

	assert result.returncode == 0, result.stderr[-2000:]
	lines = [line.split() for line in result.stdout.splitlines() if line.startswith("RANK ")]
	assert len(lines) == 2
	min_qs = {float(line[3]) for line in lines}
	mean_hs = {float(line[5]) for line in lines}
	assert len(min_qs) == 1 and min_qs.pop() < 1e-2
	assert len(mean_hs) == 1
	assert (output_dir / "bad_elements.pvd").exists()
