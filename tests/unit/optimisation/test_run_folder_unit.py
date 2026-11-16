r"""Unit tests of :mod:`fenicsoft.optimisation.run_folder`: the files of one run."""

import json
import math
import sys
from pathlib import Path

import numpy
import pytest
from optimisation_fake_workers import FakeWorker, NotAWorker

from fenicsoft.optimisation.run_folder import (
	FAILURE_FILE,
	OUTPUTS_FILE,
	PARAMETERS_FILE,
	STATUS_FILE,
	WORKER_FILE,
	check_outputs,
	load_worker,
	prepare_run,
	read_outputs,
	read_parameters,
	read_status,
	run_directory,
	tail,
	write_outputs,
	write_status,
)


def test_prepare_run_writes_inputs_and_removes_stale_files(tmp_path: Path) -> None:
	r"""``worker.json`` and ``parameters.json`` written; status, outputs and tracebacks of a previous run removed."""
	run_dir = tmp_path / "run"
	run_dir.mkdir()
	for name in (STATUS_FILE, OUTPUTS_FILE, FAILURE_FILE.format(rank=3), "solver.log"):
		(run_dir / name).write_text("old")
	assert prepare_run(run_dir, FakeWorker("fail"), {"x": 2}) == run_dir.resolve()
	assert sorted(p.name for p in run_dir.iterdir()) == [PARAMETERS_FILE, "solver.log", WORKER_FILE]
	assert read_parameters(run_dir) == {"x": 2.0}
	spec = json.loads((run_dir / WORKER_FILE).read_text())
	assert spec["class"] == "optimisation_fake_workers:FakeWorker"
	assert spec["settings"] == {"mode": "fail"}


def test_load_worker_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	r"""The worker rebuilt from ``worker.json`` equals the original; its folder is put on ``sys.path`` if needed."""
	prepare_run(tmp_path, FakeWorker("sleep"), {"x": 1.0})
	folder = str(Path(__file__).resolve().parent)
	monkeypatch.setattr(sys, "path", [p for p in sys.path if p != folder])
	assert load_worker(tmp_path) == FakeWorker("sleep")
	assert sys.path[0] == folder


def test_load_worker_refuses_other_classes(tmp_path: Path) -> None:
	r"""A ``worker.json`` naming a class that is not a :class:`~fenicsoft.optimisation.Worker` raises."""
	spec = {"class": f"{NotAWorker.__module__}:NotAWorker", "sys_path": str(Path(__file__).parent), "settings": {}}
	(tmp_path / WORKER_FILE).write_text(json.dumps(spec))
	with pytest.raises(TypeError, match="not a fenicsoft.optimisation.Worker"):
		load_worker(tmp_path)


def test_check_outputs() -> None:
	r"""Mapping of 1D float arrays; scalars become 1-element arrays; lengths may differ."""
	outputs = check_outputs({"t": [0, 1, 2], "q": 3.5})
	assert outputs["t"].dtype == numpy.float64
	numpy.testing.assert_array_equal(outputs["t"], [0.0, 1.0, 2.0])
	numpy.testing.assert_array_equal(outputs["q"], [3.5])


@pytest.mark.parametrize("outputs", [3, {}, {1: [0.0]}, {"q": [[1.0, 2.0]]}, {"q": ["a"]}, {"q": [object()]}])
def test_check_outputs_invalid(outputs: object) -> None:
	r"""Not a mapping, empty, non-string name, 2D or non-numeric values raise ``ValueError``."""
	with pytest.raises(ValueError):
		check_outputs(outputs)


def test_outputs_round_trip(tmp_path: Path) -> None:
	r"""Written then read outputs are bitwise equal (``repr`` floats), NaN included."""
	outputs = check_outputs({"t": [0.0, 1.0 / 3.0, 1e-300], "q": [math.pi, math.nan]})
	write_outputs(tmp_path, outputs)
	read = read_outputs(tmp_path)
	assert read is not None
	numpy.testing.assert_array_equal(read["t"], outputs["t"])
	numpy.testing.assert_array_equal(read["q"], outputs["q"])
	assert not (tmp_path / (OUTPUTS_FILE + ".tmp")).exists()


def test_read_outputs_missing_or_invalid(tmp_path: Path) -> None:
	r"""Missing, unreadable or invalid ``outputs.json``: None."""
	assert read_outputs(tmp_path) is None
	(tmp_path / OUTPUTS_FILE).write_text("not json")
	assert read_outputs(tmp_path) is None
	(tmp_path / OUTPUTS_FILE).write_text("[1, 2]")
	assert read_outputs(tmp_path) is None


def test_status(tmp_path: Path) -> None:
	r"""Written status read back; missing, unreadable or non-object status: None."""
	assert read_status(tmp_path) is None
	write_status(tmp_path, False, "diverged")
	assert read_status(tmp_path) == {"success": False, "message": "diverged"}
	(tmp_path / STATUS_FILE).write_text("[1, 2]")
	assert read_status(tmp_path) is None


def test_tail_and_run_directory(tmp_path: Path) -> None:
	r"""Last non-empty lines joined by ``|`` (``""`` for a missing file); folder ``eval_0007``."""
	path = tmp_path / "log.txt"
	path.write_text("a\n\nb\nc\n")
	assert tail(path, n_lines=2) == "b | c"
	assert tail(tmp_path / "missing.txt") == ""
	assert run_directory(tmp_path, 7) == tmp_path / "eval_0007"
