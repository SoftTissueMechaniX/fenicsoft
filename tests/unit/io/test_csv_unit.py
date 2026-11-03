r"""Unit tests for :func:`~fenicsoft.io.csv.export_to_csv` and :func:`~fenicsoft.io.csv.transpose_csv`."""

import csv
from pathlib import Path

import pytest

from fenicsoft.io.csv import export_to_csv, transpose_csv


@pytest.fixture
def sample_csv(tmp_path: Path) -> Path:
	r"""CSV file with header ``Time, Value_A, Value_B`` and two data rows."""
	csv_file = tmp_path / "input.csv"
	header = ["Time", "Value_A", "Value_B"]
	data = [["0.1", "10", "100"], ["0.2", "20", "200"]]

	with open(csv_file, "w", newline="") as f:
		writer = csv.writer(f)
		writer.writerow(header)
		writer.writerows(data)

	return csv_file


def test_transpose_csv_logic(sample_csv: Path, tmp_path: Path) -> None:
	r"""transpose_csv writes A^T: each output row starts with its former column name."""
	output_file = tmp_path / "output.csv"
	transpose_csv(str(sample_csv), str(output_file))

	with open(output_file, "r", newline="") as f:
		rows = list(csv.reader(f))

	assert rows == [["Time", "0.1", "0.2"], ["Value_A", "10", "20"], ["Value_B", "100", "200"]]


def test_transpose_csv_twice_is_identity(sample_csv: Path, tmp_path: Path) -> None:
	r"""(A^T)^T = A."""
	once, twice = tmp_path / "once.csv", tmp_path / "twice.csv"
	transpose_csv(str(sample_csv), str(once))
	transpose_csv(str(once), str(twice))

	assert twice.read_text() == sample_csv.read_text()


def test_transpose_csv_rejects_ragged_rows(tmp_path: Path) -> None:
	r"""Rows of different lengths raise instead of being silently truncated."""
	ragged = tmp_path / "ragged.csv"
	ragged.write_text("a,b\n1\n")

	with pytest.raises(ValueError, match="columns"):
		transpose_csv(str(ragged), str(tmp_path / "out.csv"))


def test_transpose_csv_rejects_empty_file(tmp_path: Path) -> None:
	r"""An empty CSV raises."""
	empty = tmp_path / "empty.csv"
	empty.write_text("")

	with pytest.raises(ValueError, match="Empty"):
		transpose_csv(str(empty), str(tmp_path / "out.csv"))


def test_export_to_csv_with_header(tmp_path: Path) -> None:
	r"""export_to_csv writes the given header line before the data rows."""
	filename = str(tmp_path / "test_export.csv")
	header = ["Col1", "Col2"]
	data = [["A", "B"], ["C", "D"]]

	export_to_csv(data, filename, header=header)

	with open(filename, "r") as f:
		lines = f.readlines()
		assert lines[0].strip() == "Col1,Col2"
		assert lines[1].strip() == "A,B"


def test_export_to_csv_no_header(tmp_path: Path) -> None:
	r"""export_to_csv without header writes only the data rows."""
	filename = str(tmp_path / "no_header.csv")
	data = [["1", "2"]]

	export_to_csv(data, filename)

	with open(filename, "r") as f:
		lines = f.readlines()
		assert lines[0].strip() == "1,2"


def test_export_and_transpose_workflow(tmp_path: Path) -> None:
	r"""Export then transpose yields one row per column, labelled by its name."""
	raw_file = tmp_path / "simulation_results.csv"
	final_file = tmp_path / "latex_table.csv"

	header = ["Iteration", "Error"]
	results = [[1, 0.5], [2, 0.25], [3, 0.125]]

	export_to_csv(results, str(raw_file), header=header)
	transpose_csv(str(raw_file), str(final_file))

	with open(final_file, "r", newline="") as f:
		content = list(csv.reader(f))

	assert content == [["Iteration", "1", "2", "3"], ["Error", "0.5", "0.25", "0.125"]]


def test_csv_io_error_handling(tmp_path: Path) -> None:
	r"""export_to_csv on a path in a missing folder raises."""
	with pytest.raises(OSError):
		export_to_csv([[1]], str(tmp_path / "missing_folder" / "file.csv"))
