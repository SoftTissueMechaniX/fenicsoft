r"""Unit tests of :mod:`fenicsoft.optimisation.evaluation_log`: CSV rows, round trip, best record."""

import csv
import math
from pathlib import Path

import pytest

from fenicsoft.optimisation.evaluation_log import (
	MAX_MESSAGE_LENGTH,
	EvaluationLog,
	EvaluationRecord,
	EvaluationStatus,
	read_evaluation_log,
)


def record(index: int, objective: float, status: EvaluationStatus = EvaluationStatus.SUCCESS, message: str = ""):
	r"""Record with parameters :math:`(E, \nu) = (index, 0.1\,index)`.

	Args:
	    index: Evaluation number.
	    objective: :math:`J`.
	    status: Outcome.
	    message: Diagnostic.

	Returns:
	    The record.
	"""
	return EvaluationRecord(
		index, status, objective, {"young": float(index), "poisson": 0.1 * index}, 1.5, "d", message
	)


def test_header_and_rows_written_at_once(tmp_path: Path) -> None:
	r"""Header, then one row per append, readable before the log is closed."""
	log = EvaluationLog(tmp_path / "sub" / "log.csv", ["young", "poisson"])
	log.append(record(1, 0.5))
	with log.path.open() as stream:
		rows = list(csv.reader(stream))
	assert rows[0] == ["evaluation", "status", "objective", "young", "poisson", "wall_time_s", "run_dir", "message"]
	assert rows[1][:5] == ["1", "success", "0.5", "1.0", "0.1"]


def test_round_trip_and_failures(tmp_path: Path) -> None:
	r"""Read back equals written; multi-line message on one line; failures counted, best among successes."""
	log = EvaluationLog(tmp_path / "log.csv", ["young", "poisson"])
	log.append(record(1, 0.5))
	log.append(record(2, 50.0, EvaluationStatus.FAILED, "Newton\ndiverged"))
	log.append(record(3, 0.2))
	log.append(record(4, 20.0, EvaluationStatus.TIMEOUT, "x" * (2 * MAX_MESSAGE_LENGTH)))

	records = read_evaluation_log(log.path)
	assert [r.status for r in records] == [
		EvaluationStatus.SUCCESS,
		EvaluationStatus.FAILED,
		EvaluationStatus.SUCCESS,
		EvaluationStatus.TIMEOUT,
	]
	assert records[2].parameters == pytest.approx({"young": 3.0, "poisson": 0.3}, rel=1e-15)
	assert records[1].message == "Newton diverged"
	assert len(records[3].message) == MAX_MESSAGE_LENGTH
	assert log.n_failures == 2
	best = log.best()
	assert best is not None and best.index == 3


def test_best_without_success(tmp_path: Path) -> None:
	r"""No success (or a NaN objective): no best record."""
	log = EvaluationLog(tmp_path / "log.csv", ["young", "poisson"])
	assert log.best() is None
	log.append(record(1, math.nan))
	log.append(record(2, 1.0, EvaluationStatus.FAILED))
	assert log.best() is None
	assert not log.records[0].succeeded


def test_missing_parameter_raises(tmp_path: Path) -> None:
	r"""A record without a header parameter raises ``KeyError``."""
	log = EvaluationLog(tmp_path / "log.csv", ["young", "poisson", "kappa"])
	with pytest.raises(KeyError):
		log.append(record(1, 1.0))
