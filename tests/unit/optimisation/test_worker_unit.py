r"""Unit tests of :mod:`fenicsoft.optimisation.worker`: the :class:`Worker` spec and :func:`run_worker` (in-process).

Several ranks are emulated by :class:`FakeComm` (``allgather`` returns the given flags); the real ``mpirun`` runs are
in ``test_runner_unit.py``. :func:`exit_now` ends the process: ``MPI.COMM_WORLD``, ``MPI.Finalize`` and ``os._exit``
are replaced by recorders.
"""

import dataclasses
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy
import pytest
from optimisation_fake_workers import ArrayWorker, FakeWorker, PlainWorker, SettingsWorker

from fenicsoft.optimisation.run_folder import OUTPUTS_FILE, read_outputs, read_status
from fenicsoft.optimisation.worker import SimulationError, Worker, exit_now, run_worker


class FakeComm:
	r"""Stand-in for ``MPI.COMM_WORLD``: given rank, ``allgather`` of given flags, records ``Barrier``."""

	def __init__(self, rank: int = 0, others: Sequence[int] = ()) -> None:
		r"""Communicator of ``1 + len(others)`` ranks.

		Args:
		    rank: Rank of this process.
		    others: Success flags of the other ranks.
		"""
		self.rank = rank
		self.others = list(others)
		self.calls: List[str] = []

	def allgather(self, sendobj: Any) -> List[Any]:
		r"""This rank's value, then the other ranks' flags.

		Args:
		    sendobj: Value of this rank.

		Returns:
		    Values of every rank.
		"""
		return [sendobj, *self.others]

	def Barrier(self) -> None:  # noqa: N802 (mpi4py name)
		r"""Record the barrier."""
		self.calls.append("Barrier")


def test_spec_round_trip() -> None:
	r"""``spec``: class, import folder, JSON settings; ``from_spec`` restores paths and tuples."""
	worker = SettingsWorker(Path("/m/mesh"), times=(0.0, 0.5), pair=(Path("p"), 2), reference=Path("r.csv"))
	spec = worker.spec()
	assert spec["class"] == "optimisation_fake_workers:SettingsWorker"
	assert spec["sys_path"] == str(Path(__file__).resolve().parent)
	assert spec["settings"]["mesh"] == "/m/mesh" and spec["settings"]["times"] == [0.0, 0.5]
	rebuilt = SettingsWorker.from_spec(spec["settings"])
	assert rebuilt == worker
	assert isinstance(rebuilt.pair[0], Path) and isinstance(rebuilt.times, tuple)


def test_settings_numpy_scalars_become_numbers() -> None:
	r"""A numpy scalar setting is written as a plain number; a tuple of unexpected length is kept as is."""
	settings = SettingsWorker(Path("m"), pair=(Path("p"), numpy.int64(2))).settings()  # type: ignore[arg-type]
	assert settings["pair"] == ["p", 2] and type(settings["pair"][1]) is int
	assert SettingsWorker.from_spec({"mesh": "m", "pair": ["a", 1, 2]}).pair == ("a", 1, 2)  # type: ignore[comparison-overlap]


@dataclass(frozen=True)
class LocalWorker(Worker):
	r"""Worker defined in this test module (importable: accepted)."""

	def simulate(self, parameters: Dict[str, float], output_dir: Path) -> Dict[str, Any]:
		r"""Constant.

		Args:
		    parameters: Parameters.
		    output_dir: Run folder.

		Returns:
		    ``{"y": [0]}``.
		"""
		return {"y": [0.0]}  # pragma: no cover


def test_spec_errors(monkeypatch: pytest.MonkeyPatch) -> None:
	r"""Class of ``__main__`` or of a function, non-JSON setting, non-dataclass without overrides: refused."""
	assert LocalWorker().spec()["class"].endswith(":LocalWorker")
	monkeypatch.setattr(LocalWorker, "__module__", "__main__")
	with pytest.raises(ValueError, match="importable module"):
		LocalWorker().spec()

	@dataclass(frozen=True)
	class Nested(Worker):
		def simulate(self, parameters: Dict[str, float], output_dir: Path) -> Dict[str, Any]:
			return {}  # pragma: no cover

	with pytest.raises(ValueError, match="importable module"):
		Nested().spec()
	with pytest.raises(TypeError, match="not JSON-friendly"):
		ArrayWorker().spec()
	with pytest.raises(TypeError, match="not a dataclass"):
		PlainWorker().spec()
	monkeypatch.delattr(sys.modules[FakeWorker.__module__], "__file__")
	with pytest.raises(ValueError, match="module without a file"):
		FakeWorker().spec()


def test_spec_refuses_settings_changed_by_json() -> None:
	r"""A list setting comes back as a list but a hint asking for a set would differ: refused before any run."""
	worker = dataclasses.replace(SettingsWorker(Path("m")), extra={"k": 1})
	assert worker.spec()["settings"]["extra"] == {"k": 1}  # int survives JSON
	bad = SettingsWorker(Path("m"), times=[0.0, 1.0])  # type: ignore[arg-type]  (list, not the hinted tuple)
	with pytest.raises(ValueError, match="change through JSON"):
		bad.spec()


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


def test_exit_now(monkeypatch: pytest.MonkeyPatch) -> None:
	r"""Barrier, ``MPI.Finalize`` then ``os._exit(code)``, in this order."""
	from mpi4py import MPI

	comm = FakeComm()
	monkeypatch.setattr(MPI, "COMM_WORLD", comm)
	monkeypatch.setattr(MPI, "Finalize", lambda: comm.calls.append("Finalize"))
	monkeypatch.setattr(os, "_exit", lambda code: comm.calls.append(f"_exit({code})"))
	exit_now(3)
	assert comm.calls == ["Barrier", "Finalize", "_exit(3)"]
