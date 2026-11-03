r"""Plot utilities of the thermal demo.

Author:
    Thomas Lavigne (LMS, Polytechnique)
Date:
    18-12-2025
"""

from typing import Sequence

from matplotlib import pyplot


def plot_data(values: Sequence[float], t: Sequence[float], labels: Sequence[str], filename: str) -> None:
	r"""Plot ``values(t)`` and save the figure.

	Args:
	    values: Ordinates.
	    t: Times.
	    labels: ``[y label, x label]``.
	    filename: Figure path.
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
