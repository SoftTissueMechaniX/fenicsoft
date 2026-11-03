r"""Loading of the experimental and simulated pressure--apex displacement data."""

from pathlib import Path

import pandas


def load_experimental_data(filepath: Path) -> pandas.DataFrame:
	r"""Load the experimental CSV: pressure converted from mmHg to MPa and shifted to start at 0.

	Args:
	    filepath: CSV file.

	Returns:
	    Data with ``internal_pressure`` and ``apex_displacement`` columns.
	"""
	experimental_data = pandas.read_csv(filepath)

	# Scale from mmHg to MPa
	experimental_data["internal_pressure"] *= 1.33322e-4
	# Remove the Delta pressure
	experimental_data["internal_pressure"] -= experimental_data["internal_pressure"][0]

	return experimental_data


def load_simulation_data(filepath: Path) -> pandas.DataFrame:
	r"""Load the simulated QOI ``.dat`` file.

	Args:
	    filepath: ``.dat`` file.

	Returns:
	    Data with ``t``, ``apex_displacement`` and ``internal_pressure`` columns.
	"""
	return pandas.read_csv(
		filepath,
		sep=r"\s+",
		skiprows=1,
		names=["t", "apex_displacement", "internal_pressure"],
	)
