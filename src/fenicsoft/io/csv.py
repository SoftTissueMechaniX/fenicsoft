r"""CSV utilities: export a table and transpose it (e.g. for LaTeX tables).

With a table :math:`A` of :math:`m` rows (the first one being the column names) and :math:`n` columns,
:func:`transpose_csv` writes :math:`A^T`: :math:`n` rows, each starting with its former column name.
"""

import csv
import logging
from typing import Any, List, Optional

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
