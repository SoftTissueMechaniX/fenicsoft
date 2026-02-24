"""Integration tests for CSV I/O workflows.

This module tests the end-to-end flow of exporting simulation data and
preparing it for LaTeX via transposition.
"""

import csv
from pathlib import Path
from typing import Any

from rosaly_hydrogels.io.csv import export_to_csv, transpose_csv


def test_export_and_transpose_workflow(tmp_path: Path) -> None:
	"""Verify the full pipeline from raw data export to transposed output.

	Args:
	    tmp_path: Pytest fixture for temporary file storage.
	"""
	raw_file = tmp_path / "simulation_results.csv"
	final_file = tmp_path / "latex_table.csv"

	# 1. Simulate exporting results from a solver
	header = ["Iteration", "Error"]
	results = [[1, 0.5], [2, 0.25], [3, 0.125]]

	export_to_csv(results, str(raw_file), header=header)

	# 2. Transpose for LaTeX formatting
	transpose_csv(str(raw_file), str(final_file))

	# 3. Final Verification
	assert final_file.exists()
	with open(final_file, "r") as f:
		reader = csv.reader(f)
		content = list(reader)

		# Header remains
		assert content[0] == ["Iteration", "Error"]
		# Data is transposed (columns are now iterations and errors respectively)
		assert content[1] == ["1", "2", "3"]
		assert content[2] == ["0.5", "0.25", "0.125"]


def test_csv_io_error_handling(capsys: Any) -> None:
	"""Verify that export_to_csv handles invalid paths gracefully via print.

	Args:
	    capsys: Pytest fixture to capture stdout/stderr.
	"""
	# Attempting to write to a protected or non-existent directory
	invalid_path = "/this_path_does_not_exist/file.csv"
	export_to_csv([[1]], invalid_path)

	captured = capsys.readouterr()
	assert "An error occurred while exporting data" in captured.out
