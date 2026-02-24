"""Unit tests for CSV utility functions.

This module verifies the data manipulation logic for CSV transposition and
exporting, ensuring that headers and data rows are handled correctly.
"""

import csv
from pathlib import Path

import pytest

from rosaly_hydrogels.io.csv import export_to_csv, transpose_csv


@pytest.fixture
def sample_csv(tmp_path: Path) -> Path:
	"""Create a temporary CSV file for testing.

	Args:
	    tmp_path: Pytest fixture for a temporary directory.

	Returns:
	    Path: The path to the created CSV file.
	"""
	csv_file = tmp_path / "input.csv"
	header = ["Time", "Value_A", "Value_B"]
	data = [["0.1", "10", "100"], ["0.2", "20", "200"]]

	with open(csv_file, "w", newline="") as f:
		writer = csv.writer(f)
		writer.writerow(header)
		writer.writerows(data)

	return csv_file


def test_transpose_csv_logic(sample_csv: Path, tmp_path: Path) -> None:
	"""Verify that transpose_csv rotates data while keeping the header intact.

	Args:
	    sample_csv: Fixture providing a path to a test CSV.
	    tmp_path: Pytest fixture for a temporary directory.
	"""
	output_file = tmp_path / "output.csv"
	transpose_csv(str(sample_csv), str(output_file))

	with open(output_file, "r", newline="") as f:
		reader = csv.reader(f)
		rows = list(reader)

	# Expected: Header is same, but data is rotated
	# Original Data: [[0.1, 10, 100], [0.2, 20, 200]]
	# Transposed: [[0.1, 0.2], [10, 20], [100, 200]]
	assert rows[0] == ["Time", "Value_A", "Value_B"]
	assert rows[1] == ["0.1", "0.2"]
	assert rows[2] == ["10", "20"]
	assert rows[3] == ["100", "200"]


def test_export_to_csv_with_header(tmp_path: Path) -> None:
	"""Test exporting data with a provided header.

	Args:
	    tmp_path: Pytest fixture for a temporary directory.
	"""
	filename = str(tmp_path / "test_export.csv")
	header = ["Col1", "Col2"]
	data = [["A", "B"], ["C", "D"]]

	export_to_csv(data, filename, header=header)

	with open(filename, "r") as f:
		lines = f.readlines()
		assert lines[0].strip() == "Col1,Col2"
		assert lines[1].strip() == "A,B"


def test_export_to_csv_no_header(tmp_path: Path) -> None:
	"""Test exporting data without a header.

	Args:
	    tmp_path: Pytest fixture for a temporary directory.
	"""
	filename = str(tmp_path / "no_header.csv")
	data = [["1", "2"]]

	export_to_csv(data, filename)

	with open(filename, "r") as f:
		lines = f.readlines()
		assert lines[0].strip() == "1,2"
