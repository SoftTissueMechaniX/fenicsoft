"""Collection of helper functions to load and parse files."""

from pathlib import Path

import pandas


def load_experimental_data(filepath: Path) -> pandas.DataFrame:
	"""Helper function to load (and prepare) the experimental data.

	The experimental pressure values are given in mmHg, and are shifted by some delta value.
	This function removes the shift, and converts the values in compatible units (MPa) for the demo

	Args:
		filepath (Path): Path to the csv file that contains the data.

	Returns: Dictionary-like pd.DataFrame object containing the data (keys: {"internal_pressure", apex_displacement"})
	"""
	experimental_data = pandas.read_csv(filepath)

	# Scale from mmHg to MPa
	experimental_data["internal_pressure"] *= 1.33322e-4
	# Remove the Delta pressure
	experimental_data["internal_pressure"] -= experimental_data["internal_pressure"][0]

	return experimental_data


def load_simulation_data(filepath: Path) -> pandas.DataFrame:
	"""Helper function to load (and prepare) the simulation data.

	Args:
		filepath (Path): Path to the csv file that contains the data.

		Returns: Dictionary-like pd.DataFrame object containing the data
			(keys: {"internal_pressure", apex_displacement", "t"})
	"""
	return pandas.read_csv(
		filepath,
		sep=r"\s+",
		skiprows=1,
		names=["t", "apex_displacement", "internal_pressure"],
	)
