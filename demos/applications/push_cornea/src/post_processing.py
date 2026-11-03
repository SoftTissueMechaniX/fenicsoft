r"""Post-processing of the push-cornea optimisation."""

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
	r"""Plot the simulated and experimental apex displacement against pressure.

	Args:
	    simulation_data: Simulated data.
	    experimental_data: Experimental data.
	    filepath: Output figure.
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
	r"""Append ``error, parameters...`` to a CSV file (header written if empty or missing).

	Args:
	    vars: Parameter names and values.
	    error: Current error.
	    filepath: CSV file.
	"""
	if (not filepath.exists()) or filepath.stat().st_size == 0:
		with open(filepath, "w") as outfile:
			outfile.write(f"error,{','.join(name for name in vars)}\n")

	with open(filepath, "a") as outfile:
		outfile.write(f"{error},{','.join(str(value) for value in vars.values())}\n")

	return


def plot_status(material_parameters: Sequence[MaterialParameter], error_history: List[float], filepath: Path) -> None:
	r"""Plot the history of the error and of the parameters.

	Args:
	    material_parameters: Parameters (with their history).
	    error_history: Error history.
	    filepath: Output figure.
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
