r"""Unit tests of :mod:`fenicsoft.optimisation.execution`: one run of a worker, in-process or from a run folder.

Several ranks are emulated by :class:`FakeComm` (``allgather`` returns the given flags); the real ``mpirun`` runs are
in ``test_runner_unit.py``. :func:`run_from_folder` is called in-process (the subprocess entry point of
``python3 -m fenicsoft.optimisation <run_dir>``), with ``Abort`` recorded by :class:`AbortingComm`; the module entry
point (``__main__``) is run by ``runpy`` with :func:`fenicsoft.io.exit_now` recorded.
"""

import importlib
import runpy
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy
import pytest
from optimisation_fake_workers import FakeWorker

from fenicsoft.optimisation.execution import run_from_folder, run_worker
from fenicsoft.optimisation.run_folder import FAILURE_FILE, OUTPUTS_FILE, prepare_run, read_outputs, read_status
from fenicsoft.optimisation.worker import SimulationError


class FakeComm:
	r"""Stand-in for ``MPI.COMM_WORLD``: given rank, ``allgather`` of given flags."""

	def __init__(self, rank: int = 0, others: Sequence[int] = ()) -> None:
		r"""Communicator of ``1 + len(others)`` ranks.

		Args:
		    rank: Rank of this process.
		    others: Success flags of the other ranks.
		"""
		self.rank = rank
		self.others = list(others)

	def allgather(self, sendobj: Any) -> List[Any]:
		r"""This rank's value, then the other ranks' flags.

		Args:
		    sendobj: Value of this rank.

		Returns:
		    Values of every rank.
		"""
		return [sendobj, *self.others]


def test_run_worker_success(tmp_path: Path) -> None:
	r"""Outputs checked, written before the status, returned as arrays."""
	outcome = run_worker(FakeWorker(), {"x": 2}, tmp_path / "run")
	assert outcome.success and outcome.message == "converged"
	assert outcome.outputs is not None
	numpy.testing.assert_array_equal(outcome.outputs["x"], [2.0])
	assert read_status(tmp_path / "run") == {"success": True, "message": "converged"}
	read = read_outputs(tmp_path / "run")
	assert read is not None and read["t"].tolist() == [0.0, 1.0]


@pytest.mark.parametrize(
	("mode", "message"), [("fail", "did not converge"), ("bad_outputs", "invalid outputs: simulate must return")]
)
def test_run_worker_clean_failures(tmp_path: Path, mode: str, message: str) -> None:
	r""":class:`SimulationError` or invalid outputs: failure in ``status.json``, no ``outputs.json``."""
	outcome = run_worker(FakeWorker(mode), {"x": 1.0}, tmp_path)
	assert not outcome.success and outcome.message.startswith(message)
	assert outcome.outputs is None
	assert not (tmp_path / OUTPUTS_FILE).exists()
	status = read_status(tmp_path)
	assert status is not None and status["success"] is False


def test_run_worker_empty_failure_message(tmp_path: Path) -> None:
	r"""A :class:`SimulationError` without text gets a default message."""

	@dataclass(frozen=True)
	class Silent(FakeWorker):
		def simulate(self, parameters: Dict[str, float], output_dir: Path) -> Any:
			raise SimulationError()

	assert run_worker(Silent(), {"x": 1.0}, tmp_path).message == "simulation failed"


def test_run_worker_bug_propagates(tmp_path: Path) -> None:
	r"""Any other exception propagates (the caller aborts or records it), no status written."""
	with pytest.raises(RuntimeError, match="boom"):
		run_worker(FakeWorker("raise"), {"x": 1.0}, tmp_path)
	assert read_status(tmp_path) is None


def test_run_worker_failure_on_another_rank(tmp_path: Path) -> None:
	r"""Rank 0 converged, rank 1 did not: collective failure, no outputs."""
	outcome = run_worker(FakeWorker(), {"x": 1.0}, tmp_path, comm=FakeComm(rank=0, others=[0]))
	assert not outcome.success and outcome.message == "simulation failed on another rank"
	assert not (tmp_path / OUTPUTS_FILE).exists()


def test_run_worker_other_rank_writes_nothing(tmp_path: Path) -> None:
	r"""Rank 1: its return value is not checked, nothing written."""
	outcome = run_worker(FakeWorker("bad_outputs"), {"x": 1.0}, tmp_path, comm=FakeComm(rank=1, others=[1]))
	assert outcome.success and outcome.outputs is None
	assert read_status(tmp_path) is None


# --- subprocess entry point, in-process -------------------------------------------------------------------------


class AbortingComm:
	r"""Stand-in for ``MPI.COMM_WORLD`` (rank 0 of 1) that records ``Abort`` instead of ending."""

	rank = 0
	size = 1

	def __init__(self) -> None:
		r"""No call yet."""
		self.calls: list[str] = []

	def allgather(self, sendobj: Any) -> list[Any]:
		r"""One rank.

		Args:
		    sendobj: Value.

		Returns:
		    ``[sendobj]``.
		"""
		return [sendobj]

	def Abort(self, code: int) -> None:  # noqa: N802 (mpi4py name)
		r"""Record ``Abort(code)``.

		Args:
		    code: Exit code.
		"""
		self.calls.append(f"Abort({code})")


@pytest.mark.parametrize(("mode", "code"), [("ok", 0), ("fail", 1)])
def test_run_from_folder_exit_code(tmp_path: Path, mode: str, code: int) -> None:
	r"""``python -m fenicsoft.optimisation <run_dir>`` called in-process: exit code of the outcome."""
	prepare_run(tmp_path, FakeWorker(mode), {"x": 1.0})
	assert run_from_folder([str(tmp_path)]) == code


@pytest.mark.parametrize(("mode", "code"), [("ok", 0), ("fail", 1)])
def test_module_entry_point(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, code: int) -> None:
	r"""``python -m fenicsoft.optimisation <run_dir>``: :func:`exit_now` gets the exit code; an import runs nothing."""
	import fenicsoft.io.process

	codes: List[int] = []
	monkeypatch.setattr(fenicsoft.io.process, "exit_now", codes.append)  # the process must survive the test
	monkeypatch.setattr(sys, "argv", ["fenicsoft.optimisation", str(tmp_path)])
	prepare_run(tmp_path, FakeWorker(mode), {"x": 1.0})
	monkeypatch.delitem(sys.modules, "fenicsoft.optimisation.__main__", raising=False)  # fresh run, as `python -m`
	runpy.run_module("fenicsoft.optimisation", run_name="__main__", alter_sys=True)
	assert codes == [code]
	status = read_status(tmp_path)
	assert status is not None and status["success"] is (mode == "ok")
	importlib.import_module("fenicsoft.optimisation.__main__")  # plain import: nothing runs
	assert codes == [code]
	del sys.modules["fenicsoft.optimisation.__main__"]


def test_run_from_folder_exception_aborts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	r"""Exception: traceback in ``failure_rank0.txt``, ``Abort(1)``, no status."""
	from mpi4py import MPI

	comm = AbortingComm()
	monkeypatch.setattr(MPI, "COMM_WORLD", comm)
	prepare_run(tmp_path, FakeWorker("raise"), {"x": 1.0})
	run_from_folder([str(tmp_path)])
	assert comm.calls == ["Abort(1)"]
	assert "RuntimeError: boom" in (tmp_path / FAILURE_FILE.format(rank=0)).read_text()
	assert read_status(tmp_path) is None
