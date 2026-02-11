"""Visualization utilities for ROSALY.

This module provides functions to generate high-quality plots for mechanical
data, such as displacement vs. time curves, for simulation validation.

Author:
    Thomas Lavigne (LMS, Polytechnique)
Date:
    18-12-2025
"""

from typing import Sequence

from matplotlib import pyplot


def plot_data(values: Sequence[float], t: Sequence[float], labels: Sequence[str], filename: str) -> None:
	"""Plot time-series data and save the figure to a file.

	This function generates a standardized plot with markers, labels,
	and a grid, then exports it as a high-resolution image.

	Args:
	----
	    values (Sequence[float]): The data values to plot on the y-axis.
	    t (Sequence[float]): The time points or x-axis values.
	    labels (Sequence[str]): A sequence containing [ylabel, xlabel].
	    filename (str): The path and name of the file to save (e.g., 'plot.png').

	Note:
	----
	    The plot is configured with a predefined style including green
	    lines and square markers to maintain consistency across reports.

	"""
	pyplot.figure(figsize=(10, 6))
	# Plot Displacement vs Time
	pyplot.plot(
		t,
		values,
		label="run_terzaghi (U)",
		color="green",
		linestyle="-",
		marker="s",  # Using squares to distinguish from the previous plot
		markersize=4,
	)
	pyplot.xlabel(labels[1])
	pyplot.ylabel(labels[0])
	pyplot.legend()
	pyplot.grid(True, linestyle=":", alpha=0.6)
	pyplot.savefig(filename, dpi=300)
	pass
