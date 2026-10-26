r"""CSV utilities: transpose and export tables (e.g. for LaTeX tables)."""

import csv
from typing import Any, List, Optional


def transpose_csv(input_file: str, output_file: str) -> None:
	r"""Transpose the data rows of a CSV (columns become rows), keeping the first row as header.

	Args:
	    input_file: Source CSV path.
	    output_file: Transposed CSV path.
	"""
	with open(input_file, newline="") as f:
		reader = csv.reader(f)
		rows = list(reader)

	header = rows[0]
	data = rows[1:]

	transposed_data = list(map(list, zip(*data)))

	with open(output_file, "w", newline="") as f:
		writer = csv.writer(f)
		writer.writerow(header)
		writer.writerows(transposed_data)
	print(f"Transposition terminée pour latex: {output_file}")


def export_to_csv(data: List[List[Any]], filename: str, header: Optional[List[str]] = None):
	r"""Write rows to a CSV file (overwritten), with an optional header row.

	Errors are printed, not raised.

	Args:
	    data: Rows, one inner list per row.
	    filename: Output CSV path.
	    header: Header row. Defaults to None (no header).
	"""
	import csv

	try:
		with open(filename, "w", newline="") as file:
			writer = csv.writer(file)
			if header:
				writer.writerow(header)
			writer.writerows(data)
			print(f"Data exported to {filename} successfully")
	except Exception as e:
		print(f"An error occurred while exporting data to {filename}: {e}")
