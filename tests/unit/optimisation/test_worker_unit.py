r"""Unit tests of :mod:`fenicsoft.optimisation.worker` (in-process, one rank).

The abort path (exception) and :func:`~fenicsoft.optimisation.exit_now` end the process: here ``MPI.COMM_WORLD``,
``MPI.Finalize`` and ``os._exit`` are replaced by recorders; the real ones are run through subprocesses in
``test_runner_unit.py``.
"""

import json
import os
from pathlib import Path
from typing import Dict

import pytest

from fenicsoft.optimisation.runner import FAILURE_FILE, STATUS_FILE, read_status
from fenicsoft.optimisation.worker import exit_now, parse_worker_arguments, run_worker, write_status


@pytest.fixture
def argv(tmp_path: Path) -> list[str]:
	r"""Worker arguments with :math:`p = \{E: 2, \nu: 0.3\}` and an extra option."""
	(tmp_path / "parameters.json").write_text(json.dumps({"young": 2, "poisson": 0.3}))
	return ["--parameters", str(tmp_path / "parameters.json"), "--output-dir", str(tmp_path / "out"), "--mesh", "m"]


def test_parse_worker_arguments(argv: list[str], tmp_path: Path) -> None:
	r"""Parameters as floats, output folder, unknown options left in ``extra``."""
	args = parse_worker_arguments(argv)
	assert args.parameters == {"young": 2.0, "poisson": 0.3}
	assert isinstance(args.parameters["young"], float)
	assert args.output_dir == tmp_path / "out"
	assert args.extra == ["--mesh", "m"]


def test_write_status_rank_zero_only(tmp_path: Path) -> None:
	r"""Rank 0 writes ``status.json`` (no temporary file left); other ranks write nothing."""
	write_status(tmp_path / "a", True, "ok", rank=1)
	assert not (tmp_path / "a" / STATUS_FILE).exists()
	write_status(tmp_path / "a", False, "diverged", rank=0)
	assert read_status(tmp_path / "a") == {"success": False, "message": "diverged"}
	assert [p.name for p in (tmp_path / "a").iterdir()] == [STATUS_FILE]


@pytest.mark.parametrize(("converged", "code"), [(True, 0), (False, 1)])
def test_run_worker(argv: list[str], tmp_path: Path, converged: bool, code: int) -> None:
	r"""``simulate`` gets the parameters and folder; exit code and ``status.json`` follow its result."""
	calls: list[tuple[Dict[str, float], Path]] = []

	def simulate(parameters: Dict[str, float], output_dir: Path) -> bool:
		calls.append((parameters, output_dir))
		return converged

	assert run_worker(simulate, argv) == code
	assert calls == [({"young": 2.0, "poisson": 0.3}, tmp_path / "out")]
	status = read_status(tmp_path / "out")
	assert status is not None and status["success"] is converged


class FakeComm:
	r"""Stand-in for ``MPI.COMM_WORLD`` (rank 0 of 1): records ``Abort`` and ``Barrier`` instead of ending."""

	rank = 0
	size = 1

	def __init__(self) -> None:
		r"""No call yet."""
		self.calls: list[str] = []

	def allreduce(self, value: int, op: object) -> int:
		r"""Reduction over one rank: ``value``.

		Args:
		    value: Local value.
		    op: Reduction (unused).

		Returns:
		    ``value``.
		"""
		return value

	def Abort(self, code: int) -> None:  # noqa: N802 (mpi4py name)
		r"""Record ``Abort(code)`` (the real one ends every rank).

		Args:
		    code: Exit code.
		"""
		self.calls.append(f"Abort({code})")

	def Barrier(self) -> None:  # noqa: N802 (mpi4py name)
		r"""Record the barrier."""
		self.calls.append("Barrier")


def test_run_worker_exception_aborts(argv: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	r"""Exception in ``simulate``: traceback in ``failure_rank0.txt`` and on stderr, ``Abort(1)``, no status."""
	from mpi4py import MPI

	comm = FakeComm()
	monkeypatch.setattr(MPI, "COMM_WORLD", comm)

	def simulate(parameters: Dict[str, float], output_dir: Path) -> bool:
		raise RuntimeError("boom")

	run_worker(simulate, argv)
	assert comm.calls == ["Abort(1)"]
	assert "RuntimeError: boom" in (tmp_path / "out" / FAILURE_FILE.format(rank=0)).read_text()
	assert read_status(tmp_path / "out") is None


def test_exit_now(monkeypatch: pytest.MonkeyPatch) -> None:
	r"""Barrier, ``MPI.Finalize`` then ``os._exit(code)``, in this order."""
	from mpi4py import MPI

	comm = FakeComm()
	monkeypatch.setattr(MPI, "COMM_WORLD", comm)
	monkeypatch.setattr(MPI, "Finalize", lambda: comm.calls.append("Finalize"))

	def fake_exit(code: int) -> None:
		comm.calls.append(f"_exit({code})")

	monkeypatch.setattr(os, "_exit", fake_exit)
	exit_now(3)
	assert comm.calls == ["Barrier", "Finalize", "_exit(3)"]
