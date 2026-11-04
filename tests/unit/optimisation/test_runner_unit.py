r"""Unit tests of :mod:`fenicsoft.optimisation.runner` with a fake worker (:func:`~fenicsoft.optimisation.run_worker`).

The fake worker writes ``rank<r>.txt`` and, by ``--mode``: converges (``ok``), does not converge (``fail``), raises
on the last rank (``raise``), sleeps past the time-out (``sleep``), or reports a success then exits with code 3
(``bad_exit``).
"""

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from fenicsoft.optimisation.runner import (
	PARAMETERS_FILE,
	STATUS_FILE,
	MpiRunner,
	_kill_group,  # pyright: ignore[reportPrivateUsage]
	_tail,  # pyright: ignore[reportPrivateUsage]
	clean_mpi_environment,
	format_duration,
	format_parameters,
	mpirun_flags,
	read_status,
	run_directory,
)

FAKE_WORKER = textwrap.dedent(
	"""
	import sys
	import time

	from mpi4py import MPI

	from fenicsoft.optimisation.worker import exit_now, parse_worker_arguments, run_worker

	MODE = parse_worker_arguments().extra[-1]


	def simulate(parameters, output_dir):
	    comm = MPI.COMM_WORLD
	    (output_dir / f"rank{comm.rank}.txt").write_text(repr(parameters["x"]))
	    if MODE == "raise" and comm.rank == comm.size - 1:
	        raise RuntimeError("boom")
	    if MODE == "sleep":
	        time.sleep(120)
	    return MODE != "fail"


	code = run_worker(simulate)
	if MODE == "bad_exit":
	    sys.stdout.flush()
	    MPI.COMM_WORLD.Barrier()
	    MPI.Finalize()
	    import os
	    os._exit(3)
	exit_now(code)
	"""
)


@pytest.fixture
def worker(tmp_path: Path) -> Path:
	r"""Fake worker script."""
	script = tmp_path / "worker.py"
	script.write_text(FAKE_WORKER)
	return script


def runner(worker: Path, mode: str, **kwargs: Any) -> MpiRunner:
	r"""Runner of the fake worker in ``mode``.

	Args:
	    worker: Script.
	    mode: Fake-worker mode.
	    **kwargs: Other :class:`MpiRunner` fields.

	Returns:
	    The runner.
	"""
	return MpiRunner(script=worker, script_args=("--mode", mode), **kwargs)


def test_success_serial(worker: Path, tmp_path: Path) -> None:
	r"""Converged run: exit code 0, ``status.json`` success, parameters given to the worker, logs written."""
	result = runner(worker, "ok").run({"x": 0.25}, tmp_path / "run")
	assert result.success, result.message
	assert result.returncode == 0 and not result.timed_out
	assert json.loads((result.run_dir / PARAMETERS_FILE).read_text()) == {"x": 0.25}
	assert (result.run_dir / "rank0.txt").read_text() == "0.25"
	assert read_status(result.run_dir) == {"success": True, "message": "converged"}
	assert (result.run_dir / "stdout.log").is_file() and (result.run_dir / "stderr.log").is_file()


def test_not_converged(worker: Path, tmp_path: Path) -> None:
	r"""``simulate`` returning False: failure, exit code 1, message of the worker."""
	result = runner(worker, "fail").run({"x": 1.0}, tmp_path / "run")
	assert not result.success
	assert result.returncode == 1
	assert result.message == "simulation did not converge"


def test_exception_is_reported(worker: Path, tmp_path: Path) -> None:
	r"""Exception in ``simulate``: no status, failure with the last line of the traceback."""
	result = runner(worker, "raise").run({"x": 1.0}, tmp_path / "run")
	assert not result.success
	assert result.returncode != 0
	assert "RuntimeError: boom" in result.message


def test_timeout_kills_the_run(worker: Path, tmp_path: Path) -> None:
	r"""Run longer than the time limit: killed, ``timed_out``, no exit code."""
	result = runner(worker, "sleep", timeout=5.0).run({"x": 1.0}, tmp_path / "run")
	assert not result.success
	assert result.timed_out and result.returncode is None
	assert result.wall_time < 60.0
	assert "time-out" in result.message


def test_success_with_bad_exit_code(worker: Path, tmp_path: Path) -> None:
	r"""``status.json`` success but exit code 3: failure."""
	result = runner(worker, "bad_exit").run({"x": 1.0}, tmp_path / "run")
	assert not result.success
	assert result.message == "exit code 3 after a reported success"


def test_script_without_status(tmp_path: Path) -> None:
	r"""Exit code 0 without ``status.json`` (not a worker): failure."""
	script = tmp_path / "plain.py"
	script.write_text("print('no status')\n")
	result = MpiRunner(script=script).run({"x": 1.0}, tmp_path / "run")
	assert not result.success
	assert result.returncode == 0
	assert "no status" in result.message


def test_stale_status_removed(worker: Path, tmp_path: Path) -> None:
	r"""A ``status.json`` of a previous run in the folder is not read as the new outcome."""
	run_dir = tmp_path / "run"
	run_dir.mkdir()
	(run_dir / STATUS_FILE).write_text(json.dumps({"success": True, "message": "old"}))
	script = tmp_path / "plain.py"
	script.write_text("pass\n")
	assert not MpiRunner(script=script).run({"x": 1.0}, run_dir).success


def test_launch_failure(worker: Path, tmp_path: Path) -> None:
	r"""Missing interpreter: failure, no exception."""
	result = MpiRunner(script=worker, python=str(tmp_path / "no_python")).run({"x": 1.0}, tmp_path / "run")
	assert not result.success
	assert result.message.startswith("launch failed")


def test_command(worker: Path, tmp_path: Path) -> None:
	r"""1 rank: plain python; :math:`n` ranks: ``mpirun ... -n n`` first, script arguments last."""
	serial = MpiRunner(script=worker, script_args=("--a", "1")).command(tmp_path)
	assert serial[:2] == [sys.executable, str(worker.resolve())]
	assert serial[2:] == ["--parameters", str(tmp_path / PARAMETERS_FILE), "--output-dir", str(tmp_path), "--a", "1"]
	parallel = MpiRunner(script=worker, n_ranks=3, mpirun="true", mpirun_args=("--bind-to", "core")).command(tmp_path)
	assert parallel[:5] == ["true", "--bind-to", "core", "-n", "3"]


def test_invalid_runner(worker: Path) -> None:
	r"""``n_ranks < 1``, ``timeout <= 0`` or a missing ``mpirun`` raise at construction."""
	with pytest.raises(ValueError):
		MpiRunner(script=worker, n_ranks=0)
	with pytest.raises(ValueError):
		MpiRunner(script=worker, timeout=0.0)
	with pytest.raises(FileNotFoundError):
		MpiRunner(script=worker, n_ranks=2, mpirun="no_such_mpirun")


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


def test_helpers(tmp_path: Path) -> None:
	r"""Run folder name, parameter text, unreadable status."""
	assert run_directory(tmp_path, 7) == tmp_path / "eval_0007"
	assert format_parameters({"b": 2.0, "a": 1.0 / 3.0}, ["a", "b"]) == "a=0.333333, b=2"
	(tmp_path / STATUS_FILE).write_text("not json")
	assert read_status(tmp_path) is None
	(tmp_path / STATUS_FILE).write_text("[1, 2]")
	assert read_status(tmp_path) is None


@pytest.mark.skipif(shutil.which("mpirun") is None, reason="mpirun not available")
@pytest.mark.parametrize("mode", ["ok", "raise"])
def test_two_ranks(worker: Path, tmp_path: Path, mode: str) -> None:
	r"""``mpirun -n 2``: both ranks run; an exception on rank 1 aborts the run and is reported."""
	result = runner(worker, mode, n_ranks=2, timeout=120.0).run({"x": 2.0}, tmp_path / "run")
	if mode == "ok":
		assert result.success, result.message
		assert (result.run_dir / "rank0.txt").is_file() and (result.run_dir / "rank1.txt").is_file()
	else:
		assert not result.success
		assert "RuntimeError: boom" in result.message
		assert (result.run_dir / "failure_rank1.txt").is_file()


def test_timeout_survives_sigterm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	r"""A run that ignores SIGTERM is killed (SIGKILL) after the grace period."""
	monkeypatch.setattr("fenicsoft.optimisation.runner.KILL_GRACE_PERIOD", 1.0)
	script = tmp_path / "stubborn.py"
	script.write_text("import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\ntime.sleep(120)\n")
	result = MpiRunner(script=script, timeout=2.0).run({"x": 1.0}, tmp_path / "run")
	assert result.timed_out and not result.success
	assert result.wall_time < 60.0


@pytest.mark.parametrize(
	("seconds", "text"), [(13.06, "13.1 s"), (59.9, "59.9 s"), (652.4, "10 min 52 s"), (3725.0, "1 h 02 min 05 s")]
)
def test_format_duration(seconds: float, text: str) -> None:
	r"""Seconds below a minute, then minutes and seconds, then hours."""
	assert format_duration(seconds) == text


def test_kill_group_of_an_ended_process(tmp_path: Path) -> None:
	r"""Killing an already ended process group does nothing (no ``ProcessLookupError``)."""
	process = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
	process.wait()
	_kill_group(process)
	assert process.returncode == 0


def test_tail(tmp_path: Path) -> None:
	r"""Last non-empty lines joined by ``|``; a missing file gives ``""``."""
	path = tmp_path / "log.txt"
	path.write_text("a\n\nb\nc\n")
	assert _tail(path, n_lines=2) == "b | c"
	assert _tail(tmp_path / "missing.txt") == ""
