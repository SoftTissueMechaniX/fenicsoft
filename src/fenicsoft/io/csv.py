r"""CSV utilities: export a table, read numeric columns by name, and transpose a table (e.g. for LaTeX tables).

With a table :math:`A` of :math:`m` rows (the first one being the column names) and :math:`n` columns,
:func:`transpose_csv` writes :math:`A^T`: :math:`n` rows, each starting with its former column name.
"""

import csv
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


def transpose_csv(input_file: str, output_file: str) -> None:
	r"""Transpose a CSV, header included: :math:`A^T_{ij} = A_{ji}`.

	The column names (first row) become the first column, so each output row is labelled by its former name:

	.. code-block:: text

		Time,Value_A          Time,0.1,0.2
		0.1,10        ->      Value_A,10,20
		0.2,20

	Args:
	    input_file: Source CSV path.
	    output_file: Transposed CSV path.

	Raises:
	    ValueError: If the CSV is empty or its rows do not all have the same length.
	"""
	with open(input_file, newline="") as f:
		rows = list(csv.reader(f))

	if not rows:
		raise ValueError(f"Empty CSV: {input_file}")
	n_columns = len(rows[0])
	if any(len(row) != n_columns for row in rows):
		raise ValueError(f"Rows of {input_file} do not all have {n_columns} columns: cannot transpose.")

	with open(output_file, "w", newline="") as f:
		csv.writer(f).writerows(zip(*rows))
	logger.info(f"Transposed CSV written: {output_file}")


def export_to_csv(data: List[List[Any]], filename: str, header: Optional[List[str]] = None) -> None:
	r"""Write rows to a CSV file (overwritten), with an optional header row.

	Args:
	    data: Rows, one inner list per row.
	    filename: Output CSV path.
	    header: Header row. Defaults to None (no header).

	Raises:
	    OSError: If ``filename`` cannot be written.
	"""
	with open(filename, "w", newline="") as file:
		writer = csv.writer(file)
		if header:
			writer.writerow(header)
		writer.writerows(data)
	logger.info(f"Data exported to {filename}")


def read_csv_columns(
	path: Union[str, Path], columns: Optional[Sequence[str]] = None, comment: str = "#"
) -> Dict[str, NDArray[numpy.float64]]:
	r"""Numeric columns of a CSV with a header row, by name (e.g. an experimental curve).

	Lines starting with ``comment`` (after leading spaces) are skipped, before or after the header.

	.. code-block:: text

		# test 3, 2026-11-04            ->  {"time": [0.0, 0.5], "force": [0.0, 1.2]}
		time,force,displacement             (columns=["time", "force"])
		0.0,0.0,0.0
		0.5,1.2,0.01

	Args:
	    path: CSV file.
	    columns: Columns to return, in this order; None: every column of the header.
	    comment: Prefix of the skipped lines.

	Returns:
	    Column name -> float values (one per data row).

	Raises:
	    ValueError: No header, a requested column missing, or a value not convertible to float.
	"""
	with open(path, newline="") as file:
		reader = csv.DictReader(line for line in file if not line.lstrip().startswith(comment))
		rows = list(reader)
		header = list(reader.fieldnames or [])
	if not header:
		raise ValueError(f"No header row in {path}.")
	names = header if columns is None else list(columns)
	missing = [name for name in names if name not in header]
	if missing:
		raise ValueError(f"{path}: missing columns {missing} (header: {header}).")
	return {name: numpy.array([float(row[name]) for row in rows], dtype=numpy.float64) for name in names}
