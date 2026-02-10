# ----------------------------------- #
# Author:        Thomas Lavigne       #
# Affiliation:   LMS, Polytechnique   #
# Fund:          ANR ROSALY           #
# Date:          18-12-2025           #
# ----------------------------------- #


from matplotlib import pyplot


def plot_data(values, t, labels, filename):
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
