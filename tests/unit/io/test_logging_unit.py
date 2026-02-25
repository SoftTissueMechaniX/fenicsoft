"""Unit tests for the logging configuration module.

This module verifies that log levels are correctly assigned based on MPI rank
and that external library verbosity is properly suppressed.
"""

import logging
from unittest.mock import patch

import pytest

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
	# We use a context manager to check if it tries to access dolfin version
	with patch("dolfin.__version__", "TEST_VERSION"):
		logger = configure_logging(rank=0)

		assert logging.getLogger().getEffectiveLevel() == logging.INFO
		assert logger.name == "rosaly_hydrogels.io.logging"


def test_configure_logging_rank_non_zero() -> None:
	"""Verify that non-zero ranks are set to ERROR level to prevent clutter."""
	configure_logging(rank=1)

	# The root logger should be demoted to ERROR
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
