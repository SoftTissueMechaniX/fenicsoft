"""Integration tests for logging behavior in simulation contexts.

This module validates that log messages are correctly filtered or emitted
depending on the simulated process rank.
"""

import logging

from _pytest.logging import LogCaptureFixture

from rosaly_hydrogels.io.logging import configure_logging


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

	# We log at INFO, but since rank is 1, the level is set to ERROR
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
