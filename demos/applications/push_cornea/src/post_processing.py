"""Module file for the "push_cornea" demo that handles the post processing."""

import sys
from pathlib import Path
from typing import Dict, List, Sequence

import pandas
from matplotlib import pyplot as plt

# Local Files
project_root = str(Path(__file__).resolve().parents[4])
if project_root not in sys.path:
	sys.path.insert(0, project_root)

from demos.applications.push_cornea.src.user_inputs import MaterialParameter  # isort: skip # noqa: E402


def plot_results(simulation_data: pandas.DataFrame, experimental_data: pandas.DataFrame, filepath: Path) -> None:
	"""Helper function to plot both experimental data and simulation results using matplotlib.

	Args:
		simulation_data (pandas.DataFrame): Simulation data
		experimental_data (pandas.DataFrame): Experimental data
		filepath (Path): Path to save output figure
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


def write_status(vars: Dict[str, float], error: float, filepath: Path) -> None:
	"""Appends the status to the specified file (csv format).

	Writes header if file is empty or missing.

	Will write the error first and then the variables status.

	Args:
		vars (Dict[str, float]): Dictionary containing the variables names with their assotiated values.
		error (float): Current error value.
		filepath (Path): Path to the file to write to.
	"""
	if (not filepath.exists()) or filepath.stat().st_size == 0:
		with open(filepath, "w") as outfile:
			outfile.write(f"error,{','.join(name for name in vars)}\n")

	with open(filepath, "a") as outfile:
		outfile.write(f"{error},{','.join(str(value) for value in vars.values())}\n")

	return


def plot_status(material_parameters: Sequence[MaterialParameter], error_history: List[float], filepath: Path) -> None:
	"""Plots the current values (with their history) and saves it.

	Args:
		material_parameters (Sequence[MaterialParameters]): Sequence of material parameters to plot.
		error_history (List[float]): Sequence of values the error took.
		filepath (Path): Path to save output figure to.
	"""
	plt.plot(error_history, "-s")

	for var in material_parameters:
		plt.plot(var.history, "-o")

	plt.xlabel("Generation no:")
	plt.ylabel("Value:")

	plt.legend(["error"] + [var.name for var in material_parameters])

	plt.savefig(filepath)
	plt.clf()

	return
