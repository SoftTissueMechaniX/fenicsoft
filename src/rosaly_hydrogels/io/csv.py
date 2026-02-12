"""CSV Processing Utilities for ANR ROSALY.

This module provides tools for manipulating CSV files, specifically for
transposing data structures and exporting datasets for LaTeX-ready
documentation.

Author:
    Thomas Lavigne (LMS, Polytechnique)
Fund:
    ANR ROSALY
Date:
    18-12-2025
"""

import csv
from typing import Any, List, Optional


def transpose_csv(input_file: str, output_file: str) -> None:
	"""Transposes the data rows of a CSV while keeping the header intact.

	This function reads a CSV, preserves the first row as a header, and
	rotates the subsequent data rows (turning columns into rows).

	Args:
	----
	    input_file (str): Path to the source CSV file.
	    output_file (str): Path where the transposed CSV will be saved.

	Note:
	----
	    This is particularly useful for preparing datasets where LaTeX
	    table packages require a specific orientation.

	"""
	with open(input_file, newline="") as f:
		reader = csv.reader(f)
		rows = list(reader)

	# Séparer le header et les données
	header = rows[0]  # première ligne
	data = rows[1:]  # toutes les autres lignes

	# Transposer seulement les données
	transposed_data = list(map(list, zip(*data)))

	# Réécrire le CSV avec le header inchangé
	with open(output_file, "w", newline="") as f:
		writer = csv.writer(f)
		writer.writerow(header)  # écrire le header original
		writer.writerows(transposed_data)  # écrire les données transposées
	print(f"Transposition terminée pour latex: {output_file}")


def export_to_csv(data: List[List[Any]], filename: str, header: Optional[List[str]] = None):
	"""Export data to a CSV file with an optional header.

	Args:
	----
	    data (list of list): The data to be written to the CSV file.
	        Each inner list represents a row.
	    filename (str): The name/path of the CSV file to be created.
	    header (list, optional): A list representing the header row.
	        Defaults to None.

	Raises:
	------
	    IOError: If the file cannot be opened or written to.

	Note:
	----
	    The file is opened in 'w' mode, which overwrites existing files.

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
