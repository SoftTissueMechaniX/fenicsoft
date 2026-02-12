"""
Collection of post-processing functions for the demo.
"""

from pathlib import Path
from typing import Dict, List

from matplotlib import pyplot as plt


def plot_results(
	simulation_data: Dict[str, List[float]],
	experimental_data: Dict[str, List[float]],
	filepath: Path,
) -> None:
	"""Helper function to plot both experimental data and simulation results using matplotlib.

	Args:
		simulation_data (Dict[str, List[float]]): Simulation data
		experimental_data (Dict[str, List[float]]): Experimental data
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
