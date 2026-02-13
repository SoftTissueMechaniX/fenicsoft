"""Collection of post-processing functions for the demo."""

from pathlib import Path

import pandas
from matplotlib import pyplot as plt


def plot_results(
	simulation_data: pandas.DataFrame,
	experimental_data: pandas.DataFrame,
	filepath: Path,
) -> None:
	"""Helper function to plot both experimental data and simulation results using matplotlib.

	Args:
		simulation_data (pandas.DataFrame): Simulation data
		experimental_data (pandas.DataFrame): Experimental data
		filepath (Path): Path to save output figure

	Returns: Nothing.
	"""
	plt.plot(
		simulation_data["internal_pressure"],
		simulation_data["apex_displacement"],
		"-o",
	)

	plt.plot(
		experimental_data["internal_pressure"],
		experimental_data["apex_displacement"],
		"-o",
	)

	plt.xlabel("Surface Pressure $P$ ($MPa$)")
	plt.ylabel("Apex displacement $D$ ($mm$)")

	plt.legend(["Simulation Result", "Experimental Data"])

	plt.savefig(filepath)
	plt.clf()

	return
