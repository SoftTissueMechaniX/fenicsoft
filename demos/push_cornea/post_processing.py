"""Collection of post-processing functions for the demo."""

from pathlib import Path
from typing import Sequence, Tuple

import pandas
from matplotlib import pyplot as plt


def plot_results(simulation_data: pandas.DataFrame, experimental_data: pandas.DataFrame, filepath: Path) -> None:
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


def write_status(args: Sequence[float], filepath: Path) -> None:
	"""Helper function to write status."""
	with open(filepath, "a") as outfile:
		for elem in args:
			outfile.write(str(elem) + "\t")
		outfile.write("\n")

	return


def plot_status(args: Sequence[Tuple[str, Sequence[float]]], filepath: Path) -> None:
	"""Plots the current convergence status and saves it.

	Args:
		args (Sequence[Tuple[str, Sequence[float]]]): Sequence of tuple (label, data).
		filepath (Path): Path to save output figure.
	"""
	for _, data in args:
		plt.plot(data, "-o")

	plt.xlabel("Generation no:")
	plt.ylabel("Value:")

	plt.legend([label for label, _ in args])

	plt.savefig(filepath)
	plt.clf()

	return
