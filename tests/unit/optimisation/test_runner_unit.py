r"""Unit tests of :mod:`fenicsoft.optimisation.runner`: :class:`SerialRunner` and :class:`MpiRunner`.

The :class:`MpiRunner` tests run real subprocesses (``python3 -m fenicsoft.optimisation <run_dir>``) on the fake
workers of ``optimisation_fake_workers.py``. Outcomes a real worker cannot produce (no status, success then a bad
exit code, success without outputs, SIGTERM ignored) come from a fake interpreter (``python=`` a small script).
"""

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import numpy
import pytest
from optimisation_fake_workers import FakeWorker

from fenicsoft.optimisation.__main__ import main
from fenicsoft.optimisation.run_folder import (
	FAILURE_FILE,
	PARAMETERS_FILE,
	STATUS_FILE,
	WORKER_FILE,
	prepare_run,
	read_status,
)
from fenicsoft.optimisation.runner import (
	MpiRunner,
	SerialRunner,
	_kill_group,  # pyright: ignore[reportPrivateUsage]
	clean_mpi_environment,
	format_duration,
	format_parameters,
	mpirun_flags,
)


def fake_python(tmp_path: Path, body: str) -> str:
	r"""Executable standing in for the interpreter: ``body`` runs with ``run_dir = Path(sys.argv[-1])``.

	Args:
	    tmp_path: Folder of the script.
	    body: Python code.

	Returns:
	    Path of the script.
	"""
	script = tmp_path / "fake_python"
	header = f"#!{sys.executable}\nimport json, os, signal, sys, time\nfrom pathlib import Path\n"
	script.write_text(header + "run_dir = Path(sys.argv[-1])\n" + textwrap.dedent(body))
	script.chmod(0o755)
	return str(script)


# --- SerialRunner -----------------------------------------------------------------------------------------------


def test_serial_success(tmp_path: Path) -> None:
	r"""In-process run: outputs as arrays, the same run-folder files as a subprocess run."""
	result = SerialRunner().run(FakeWorker(), {"x": 0.5}, tmp_path / "run")
	assert result.success and result.returncode == 0 and result.message == "converged"
	assert result.outputs is not None
	numpy.testing.assert_array_equal(result.outputs["x"], [0.5])
	for name in (WORKER_FILE, PARAMETERS_FILE, STATUS_FILE, "outputs.json", "rank0.txt"):
		assert (result.run_dir / name).is_file()


@pytest.mark.parametrize(("mode", "message"), [("fail", "did not converge"), ("raise", "RuntimeError: boom")])
def test_serial_failures(tmp_path: Path, mode: str, message: str) -> None:
	r""":class:`SimulationError` or any exception: failed result (never raised), traceback kept for a bug."""
	result = SerialRunner().run(FakeWorker(mode), {"x": 1.0}, tmp_path)
	assert not result.success and result.returncode == 1 and result.outputs is None
	assert result.message == message
	assert (tmp_path / FAILURE_FILE.format(rank=0)).is_file() is (mode == "raise")
	status = read_status(tmp_path)
	assert status is not None and status["success"] is False


def test_serial_describe() -> None:
	r"""Settings of the serial runner."""
	assert SerialRunner().describe() == {"type": "SerialRunner", "n_ranks": 1}


# --- MpiRunner: real worker subprocess --------------------------------------------------------------------------


def test_mpi_success(tmp_path: Path) -> None:
	r"""Converged run: exit code 0, outputs read back as arrays, logs written."""
	result = MpiRunner(timeout=120.0).run(FakeWorker(), {"x": 0.25}, tmp_path / "run")
	assert result.success, result.message
	assert result.returncode == 0 and not result.timed_out
	assert result.outputs is not None and result.outputs["x"].tolist() == [0.25]
	assert (result.run_dir / "rank0.txt").read_text() == "0.25"
	assert (result.run_dir / "stdout.log").is_file() and (result.run_dir / "stderr.log").is_file()


@pytest.mark.parametrize(
	("mode", "message"), [("fail", "did not converge"), ("bad_outputs", "invalid outputs"), ("raise", "boom")]
)
def test_mpi_failures(tmp_path: Path, mode: str, message: str) -> None:
	r"""Clean failure (exit code 1), invalid outputs, exception (abort, traceback reported): no outputs."""
	result = MpiRunner(timeout=120.0).run(FakeWorker(mode), {"x": 1.0}, tmp_path)
	assert not result.success and result.outputs is None
	assert result.returncode != 0
	assert message in result.message


def test_mpi_timeout_kills_the_run(tmp_path: Path) -> None:
	r"""Run longer than the time limit: killed, ``timed_out``, no exit code."""
	result = MpiRunner(timeout=10.0).run(FakeWorker("sleep"), {"x": 1.0}, tmp_path)
	assert not result.success
	assert result.timed_out and result.returncode is None
	assert result.wall_time < 60.0
	assert "time-out" in result.message


@pytest.mark.skipif(shutil.which("mpirun") is None, reason="mpirun not available")
@pytest.mark.parametrize("mode", ["ok", "raise"])
def test_mpi_two_ranks(tmp_path: Path, mode: str) -> None:
	r"""``mpirun -n 2``: both ranks run; an exception on rank 1 aborts the run and is reported."""
	result = MpiRunner(n_ranks=2, timeout=120.0).run(FakeWorker(mode), {"x": 2.0}, tmp_path)
	if mode == "ok":
		assert result.success, result.message
		assert (tmp_path / "rank0.txt").is_file() and (tmp_path / "rank1.txt").is_file()
	else:
		assert not result.success
		assert "RuntimeError: boom" in result.message
		assert (tmp_path / FAILURE_FILE.format(rank=1)).is_file()


# --- MpiRunner: outcomes from a fake interpreter ----------------------------------------------------------------


@pytest.mark.parametrize(
	("body", "message"),
	[
		("print('no status')\n", "exit code 0, no status: "),
		("sys.stderr.write('ImportError: x\\n')\nsys.exit(2)\n", "exit code 2, no status: ImportError: x"),
		(
			"(run_dir / 'status.json').write_text(json.dumps({'success': True, 'message': 'ok'}))\nsys.exit(3)\n",
			"exit code 3 after a reported success",
		),
		(
			"(run_dir / 'status.json').write_text(json.dumps({'success': True, 'message': 'ok'}))\n",
			"success reported but no valid outputs.json",
		),
	],
)
def test_mpi_inconsistent_outcomes(tmp_path: Path, body: str, message: str) -> None:
	r"""No status, success then a bad exit code, or success without outputs: failure."""
	result = MpiRunner(python=fake_python(tmp_path, body)).run(FakeWorker(), {"x": 1.0}, tmp_path / "run")
	assert not result.success
	assert result.message == message


def test_mpi_stale_files_removed(tmp_path: Path) -> None:
	r"""The status and outputs of a previous run in the folder are not read as the new outcome."""
	run_dir = tmp_path / "run"
	run_dir.mkdir()
	(run_dir / STATUS_FILE).write_text(json.dumps({"success": True, "message": "old"}))
	(run_dir / "outputs.json").write_text(json.dumps({"x": [1.0]}))
	assert not MpiRunner(python=fake_python(tmp_path, "pass\n")).run(FakeWorker(), {"x": 1.0}, run_dir).success


def test_mpi_timeout_survives_sigterm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	r"""A run that ignores SIGTERM is killed (SIGKILL) after the grace period."""
	monkeypatch.setattr("fenicsoft.optimisation.runner.KILL_GRACE_PERIOD", 1.0)
	python = fake_python(tmp_path, "signal.signal(signal.SIGTERM, signal.SIG_IGN)\ntime.sleep(120)\n")
	result = MpiRunner(python=python, timeout=2.0).run(FakeWorker(), {"x": 1.0}, tmp_path / "run")
	assert result.timed_out and not result.success
	assert result.wall_time < 60.0


def test_mpi_launch_failure(tmp_path: Path) -> None:
	r"""Missing interpreter: failure, no exception."""
	result = MpiRunner(python=str(tmp_path / "no_python")).run(FakeWorker(), {"x": 1.0}, tmp_path / "run")
	assert not result.success
	assert result.message.startswith("launch failed")


# --- MpiRunner: settings ----------------------------------------------------------------------------------------


def test_mpi_command_and_describe(tmp_path: Path) -> None:
	r"""1 rank: plain python; :math:`n` ranks: ``mpirun ... -n n`` first; the module entry point and the folder last."""
	assert MpiRunner().command(tmp_path) == [sys.executable, "-m", "fenicsoft.optimisation", str(tmp_path)]
	parallel = MpiRunner(n_ranks=3, mpirun="true", mpirun_args=("--bind-to", "core")).command(tmp_path)
	assert parallel[:5] == ["true", "--bind-to", "core", "-n", "3"]
	described = MpiRunner(timeout=60.0, environment={"OMP_NUM_THREADS": "1"}).describe()
	assert described["type"] == "MpiRunner" and described["n_ranks"] == 1 and described["timeout_s"] == 60.0
	assert described["environment"] == {"OMP_NUM_THREADS": "1"}
	assert described["command"].endswith("-m fenicsoft.optimisation <run_dir>")


def test_invalid_mpi_runner() -> None:
	r"""``n_ranks < 1``, ``timeout <= 0`` or a missing ``mpirun`` raise at construction."""
	with pytest.raises(ValueError):
		MpiRunner(n_ranks=0)
	with pytest.raises(ValueError):
		MpiRunner(timeout=0.0)
	with pytest.raises(FileNotFoundError):
		MpiRunner(n_ranks=2, mpirun="no_such_mpirun")


def test_mpirun_flags(tmp_path: Path) -> None:
	r"""Open MPI gets ``--oversubscribe`` (+ ``--allow-run-as-root`` as root); others and a missing binary: none."""
	open_mpi = tmp_path / "ompi_mpirun"
	open_mpi.write_text("#!/bin/sh\necho 'mpirun (Open MPI) 4.1.2'\n")
	open_mpi.chmod(0o755)
	expected = ("--oversubscribe",) + (("--allow-run-as-root",) if os.geteuid() == 0 else ())
	assert mpirun_flags(str(open_mpi)) == expected
	assert mpirun_flags("true") == ()
	assert mpirun_flags(str(tmp_path / "missing")) == ()


def test_clean_mpi_environment() -> None:
	r"""``OMPI_*``, ``PMIX_*``, ``PMI_*``, ``HYDRA_*`` dropped, other variables kept."""
	environment = {"OMPI_COMM_WORLD_SIZE": "1", "PMIX_RANK": "0", "PMI_FD": "3", "HYDRA_X": "1", "PATH": "/bin"}
	assert clean_mpi_environment(environment) == {"PATH": "/bin"}


def test_format_parameters() -> None:
	r"""Parameters as ``name=value`` with 6 significant digits, in the given order."""
	assert format_parameters({"b": 2.0, "a": 1.0 / 3.0}, ["a", "b"]) == "a=0.333333, b=2"


@pytest.mark.parametrize(
	("seconds", "text"), [(13.06, "13.1 s"), (59.9, "59.9 s"), (652.4, "10 min 52 s"), (3725.0, "1 h 02 min 05 s")]
)
def test_format_duration(seconds: float, text: str) -> None:
	r"""Seconds below a minute, then minutes and seconds, then hours."""
	assert format_duration(seconds) == text


def test_kill_group_of_an_ended_process() -> None:
	r"""Killing an already ended process group does nothing (no ``ProcessLookupError``)."""
	process = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
	process.wait()
	_kill_group(process)
	assert process.returncode == 0


# --- entry point, in-process ------------------------------------------------------------------------------------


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
def test_main_exit_code(tmp_path: Path, mode: str, code: int) -> None:
	r"""``python -m fenicsoft.optimisation <run_dir>`` called in-process: exit code of the outcome."""
	prepare_run(tmp_path, FakeWorker(mode), {"x": 1.0})
	assert main([str(tmp_path)]) == code


def test_main_exception_aborts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	r"""Exception: traceback in ``failure_rank0.txt``, ``Abort(1)``, no status."""
	from mpi4py import MPI

	comm = AbortingComm()
	monkeypatch.setattr(MPI, "COMM_WORLD", comm)
	prepare_run(tmp_path, FakeWorker("raise"), {"x": 1.0})
	main([str(tmp_path)])
	assert comm.calls == ["Abort(1)"]
	assert "RuntimeError: boom" in (tmp_path / FAILURE_FILE.format(rank=0)).read_text()
	assert read_status(tmp_path) is None
