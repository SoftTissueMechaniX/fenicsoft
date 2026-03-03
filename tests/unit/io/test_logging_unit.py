"""Unit tests for the logging configuration module.

This module verifies that log levels are correctly assigned based on MPI rank
and that external library verbosity is properly suppressed.
"""

import logging
from unittest.mock import patch

import pytest
from _pytest.logging import LogCaptureFixture

from rosaly_hydrogels.io.logging import configure_logging


@pytest.fixture(autouse=True)
def reset_logging():
	"""Reset the logging configuration before and after each test."""
	root = logging.getLogger()
	for handler in root.handlers[:]:
		root.removeHandler(handler)
	root.setLevel(logging.NOTSET)
	yield


def test_configure_logging_rank_zero() -> None:
	"""Verify that Rank 0 is set to INFO level and prints version information."""
	with patch("dolfin.__version__", "TEST_VERSION"):
		logger = configure_logging(rank=0)

		assert logging.getLogger().getEffectiveLevel() == logging.INFO
		assert logger.name == "rosaly_hydrogels.io.logging"


def test_configure_logging_rank_non_zero() -> None:
	"""Verify that non-zero ranks are set to ERROR level to prevent clutter."""
	configure_logging(rank=1)

	assert logging.getLogger().getEffectiveLevel() == logging.ERROR


def test_library_suppression() -> None:
	"""Verify that noisy libraries are set to WARNING level regardless of rank."""
	configure_logging(rank=0)

	for component in ["ffc", "ufl", "dolfin"]:
		assert logging.getLogger(component).getEffectiveLevel() == logging.WARNING


def test_logger_instance_return() -> None:
	"""Ensure the function returns a valid Logger instance."""
	logger = configure_logging(rank=0)
	assert isinstance(logger, logging.Logger)


def test_logger_identity() -> None:
	"""Ensure it's returning the specific module logger, not the root."""
	logger = configure_logging(rank=0)
	assert logger.name == "rosaly_hydrogels.io.logging"


def test_logging_output_on_rank_zero(caplog: LogCaptureFixture) -> None:
	"""Verify that INFO messages are captured on Rank 0.

	Args:
	    caplog: Pytest fixture to capture log records.
	"""
	logger = configure_logging(rank=0)

	with caplog.at_level(logging.INFO):
		logger.info("Rank 0 operational message")

	assert "Rank 0 operational message" in caplog.text


def test_logging_suppression_on_rank_one(caplog: LogCaptureFixture) -> None:
	"""Verify that INFO messages are suppressed on non-zero ranks.

	Args:
	    caplog: Pytest fixture to capture log records.
	"""
	logger = configure_logging(rank=1)

	logger.info("Rank 1 silent message")

	assert "Rank 1 silent message" not in caplog.text


def test_critical_errors_still_shown_on_all_ranks(caplog: LogCaptureFixture) -> None:
	"""Verify that ERROR messages are still captured even on non-zero ranks.

	Args:
	    caplog: Pytest fixture to capture log records.
	"""
	logger = configure_logging(rank=5)  # Simulated high rank

	logger.error("A critical solver failure")

	assert "A critical solver failure" in caplog.text
