r"""Unit tests for :func:`~fenicsoft.io.logging.configure_logging` (level per MPI rank, library verbosity)."""

import logging
from unittest.mock import patch

import pytest
from _pytest.logging import LogCaptureFixture

from fenicsoft.io.logging import configure_logging


@pytest.fixture(autouse=True)
def reset_logging():
	r"""Remove root handlers and reset the root level before each test."""
	root = logging.getLogger()
	for handler in root.handlers[:]:
		root.removeHandler(handler)
	root.setLevel(logging.NOTSET)
	yield


def test_configure_logging_rank_zero() -> None:
	r"""Rank 0 runs at INFO and returns the ``fenicsoft.io.logging`` logger."""
	with patch("dolfin.__version__", "TEST_VERSION"):
		logger = configure_logging(rank=0)

		assert logging.getLogger().getEffectiveLevel() == logging.INFO
		assert logger.name == "fenicsoft.io.logging"


def test_configure_logging_rank_non_zero() -> None:
	r"""Non-zero ranks run at ERROR."""
	configure_logging(rank=1)

	assert logging.getLogger().getEffectiveLevel() == logging.ERROR


def test_library_suppression() -> None:
	r"""``ffc``, ``ufl`` and ``dolfin`` loggers are set to WARNING."""
	configure_logging(rank=0)

	for component in ["ffc", "ufl", "dolfin"]:
		assert logging.getLogger(component).getEffectiveLevel() == logging.WARNING


def test_logger_instance_return() -> None:
	r"""configure_logging returns a :class:`logging.Logger`."""
	logger = configure_logging(rank=0)
	assert isinstance(logger, logging.Logger)


def test_logger_identity() -> None:
	r"""The returned logger is the module logger, not the root."""
	logger = configure_logging(rank=0)
	assert logger.name == "fenicsoft.io.logging"


def test_logging_output_on_rank_zero(caplog: LogCaptureFixture) -> None:
	r"""INFO messages are emitted on rank 0."""
	logger = configure_logging(rank=0)

	with caplog.at_level(logging.INFO):
		logger.info("Rank 0 operational message")

	assert "Rank 0 operational message" in caplog.text


def test_logging_suppression_on_rank_one(caplog: LogCaptureFixture) -> None:
	r"""INFO messages are suppressed on rank 1."""
	logger = configure_logging(rank=1)

	logger.info("Rank 1 silent message")

	assert "Rank 1 silent message" not in caplog.text


def test_critical_errors_still_shown_on_all_ranks(caplog: LogCaptureFixture) -> None:
	r"""ERROR messages are emitted on non-zero ranks."""
	logger = configure_logging(rank=5)  # Simulated high rank

	logger.error("A critical solver failure")

	assert "A critical solver failure" in caplog.text
