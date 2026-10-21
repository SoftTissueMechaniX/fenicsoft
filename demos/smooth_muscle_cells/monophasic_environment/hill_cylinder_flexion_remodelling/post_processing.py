# ----------------------------------- #
# Author:         Thomas Lavigne       #
# Affiliation:   LMS, Polytechnique   #
# Fund:         ANR ROSALY         #
# Date:         27-07-2026         #
# ----------------------------------- #

r"""Post-processing plots for the ``hill_cylinder_flexion_remodelling`` demo.

Reads the ``-qois.dat`` time series written by
``playground_hill_type_flexion.py`` (via ``dolfin_mech.core.TimeIntegrator``)
and plots the Quantities of Interest relevant to the flexion test: the
active power :math:`p_{act}` (tracking the flexion-onset / contraction /
sustainment step protocol), and the four ``fiber_reorientation_angle``
probes (extrados, intrados, neutral axis, shear-dominated span) so the
reorientation response can be compared across the different local loading
modes produced by four-point bending.

This module has **no FEniCS/``fenicsoft`` dependency** (only ``pandas`` and
``matplotlib``), matching the convention already used by the other
``post_process*.py`` scripts in this repository (e.g.
``demos/hydrogel_inflation/post_process.py``): it can be run in a plain
Python environment, without the ``dolfin_mech`` devcontainer, directly on
the ``-qois.dat`` file produced by a previous run.

The ``-qois.dat`` file format
------------------------------
``dolfin_mech`` writes one whitespace-separated row per converged time
step, with a ``#``-prefixed header row naming the columns in the order the
QOIs were registered via ``problem.add_qoi`` (see ``set_qois_fois`` in
``playground_hill_type_flexion.py``): ``t``, ``active_power``,
optionally ``remodel_trigger`` (only if ``--enable-remodeling`` was passed),
then ``reorientation_extrados``, ``reorientation_intrados``,
``reorientation_neutral_axis``, ``reorientation_shear_zone``.

Examples:
    Plot the results of a run whose ``UserInputs.project_prefix`` /
    ``orientation`` combination produced
    ``active_cylinder_flexion_results_random_dispersed``:

    .. code-block:: bash

        python3 post_processing.py active_cylinder_flexion_results_random_dispersed

    Non-default step durations (must match the ``UserInputs.steps``
    durations used for the run being analyzed):

    .. code-block:: bash

        python3 post_processing.py active_cylinder_flexion_results_spherical_remodel_strain \\
            --step-durations 1.0 2.0 5.0
"""

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402

STEP_LABELS = ("Flexion onset", "Contraction", "Sustainment")

REORIENTATION_COLUMNS = {
	"reorientation_extrados": ("Extrados (traction, y=+R)", "crimson"),
	"reorientation_intrados": ("Intrados (compression, y=-R)", "royalblue"),
	"reorientation_neutral_axis": ("Neutral axis (y=0)", "gray"),
	"reorientation_shear_zone": ("Shear-dominated span", "darkorange"),
}


def load_qois(qois_path: Path) -> pd.DataFrame:
	"""Loads a ``dolfin_mech`` ``-qois.dat`` time series into a DataFrame.

	The file's first line is a ``#``-prefixed header naming every column
	(``t`` plus one column per registered QOI, in registration order); this
	is used directly as the column names instead of hardcoding them, so the
	function works whether or not ``remodel_trigger`` is present.

	Args:
	    qois_path (Path): Path to the ``*-qois.dat`` file written by the simulation.

	Returns:
	    pd.DataFrame: The time series, sorted by ``t`` with a reset index.

	Raises:
	    FileNotFoundError: If ``qois_path`` does not exist.
	"""
	if not qois_path.exists():
		raise FileNotFoundError(f"No QOI file found at {qois_path}. Did the simulation finish/write results there?")

	with open(qois_path) as handle:
		header_line = handle.readline()
	column_names = header_line.lstrip("#").split()

	df = pd.read_csv(qois_path, sep=r"\s+", skiprows=1, names=column_names)
	return df.sort_values("t").reset_index(drop=True)


def _add_phase_bands(ax: plt.Axes, step_boundaries: Sequence[float], step_labels: Sequence[str]) -> None:
	"""Shades and labels the flexion-onset / contraction / sustainment phases on a time axis.

	Args:
	    ax (plt.Axes): The axes to annotate.
	    step_boundaries (Sequence[float]): Cumulative end times of each step
	        (e.g. ``[1.0, 3.0, 8.0]`` for durations ``[1.0, 2.0, 5.0]``).
	    step_labels (Sequence[str]): Label for each step, same length as
	        ``step_boundaries``.
	"""
	boundaries = [0.0, *step_boundaries]
	band_colors = ("#f2f2f2", "#ffffff", "#f2f2f2")

	y_top = ax.get_ylim()[1]
	for i, label in enumerate(step_labels):
		ax.axvspan(boundaries[i], boundaries[i + 1], color=band_colors[i % len(band_colors)], alpha=0.6, zorder=0)
		mid = 0.5 * (boundaries[i] + boundaries[i + 1])
		ax.text(mid, y_top, label, ha="center", va="bottom", fontsize=8, alpha=0.75, clip_on=False)

	for boundary in step_boundaries[:-1]:
		ax.axvline(boundary, color="gray", linestyle="--", lw=1.0, alpha=0.6, zorder=0)


def plot_activation_and_reorientation(df: pd.DataFrame, step_durations: Sequence[float], output_path: Path) -> None:
	r"""Plots active power and the fiber reorientation-angle probes on stacked, phase-annotated axes.

	Args:
	    df (pd.DataFrame): The QOI time series, as returned by :func:`load_qois`.
	    step_durations (Sequence[float]): Durations of the flexion-onset,
	        contraction, and sustainment steps (must match the
	        ``UserInputs.steps`` used for the run), e.g. ``[1.0, 2.0, 5.0]``.
	    output_path (Path): Where to save the resulting PNG figure.
	"""
	step_boundaries = np.cumsum(step_durations)

	fig, (ax_power, ax_angle) = plt.subplots(2, 1, sharex=True, figsize=(9, 7))

	ax_power.plot(df["t"], df["active_power"], color="firebrick", lw=2)
	ax_power.set_ylabel(r"Active power $p_{act}$ [-]")
	ax_power.grid(True, linestyle=":", alpha=0.4)

	for column, (label, color) in REORIENTATION_COLUMNS.items():
		if column in df.columns:
			ax_angle.plot(df["t"], df[column], label=label, color=color, lw=2)

	ax_angle.set_ylabel("Fiber reorientation angle [deg]")
	ax_angle.set_xlabel("Time [s]")
	ax_angle.grid(True, linestyle=":", alpha=0.4)
	ax_angle.legend(loc="best", fontsize=8)

	_add_phase_bands(ax_power, step_boundaries, STEP_LABELS)
	_add_phase_bands(ax_angle, step_boundaries, STEP_LABELS)

	fig.suptitle("Four-point bending flexion test: activation and fiber reorientation", fontweight="bold")
	fig.tight_layout()

	output_path.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(output_path, dpi=200)
	plt.close(fig)


def plot_remodel_trigger(df: pd.DataFrame, step_durations: Sequence[float], output_path: Path) -> None:
	"""Plots the remodel-trigger QOI, if present, on a phase-annotated time axis.

	Args:
	    df (pd.DataFrame): The QOI time series, as returned by :func:`load_qois`.
	    step_durations (Sequence[float]): Durations of the flexion-onset,
	        contraction, and sustainment steps.
	    output_path (Path): Where to save the resulting PNG figure.
	"""
	if "remodel_trigger" not in df.columns:
		return

	step_boundaries = np.cumsum(step_durations)

	fig, ax = plt.subplots(figsize=(9, 4))
	ax.plot(df["t"], df["remodel_trigger"], color="seagreen", lw=2)
	ax.set_xlabel("Time [s]")
	ax.set_ylabel("Effective remodeling dt [s]")
	ax.grid(True, linestyle=":", alpha=0.4)
	_add_phase_bands(ax, step_boundaries, STEP_LABELS)

	fig.suptitle("Remodeling trigger", fontweight="bold")
	fig.tight_layout()

	output_path.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(output_path, dpi=200)
	plt.close(fig)


def summarize_phase_endpoints(df: pd.DataFrame, step_durations: Sequence[float]) -> pd.DataFrame:
	"""Builds a small table of every QOI's value at (or nearest to) each phase boundary.

	This is meant as a quick, side-by-side numerical read-out to compare
	against the plots -- e.g. checking whether the extrados/intrados probes
	end up with a larger reorientation angle than the neutral axis, or
	whether the shear-dominated span behaves differently from the pure
	bending mid-span points.

	Args:
	    df (pd.DataFrame): The QOI time series, as returned by :func:`load_qois`.
	    step_durations (Sequence[float]): Durations of the flexion-onset,
	        contraction, and sustainment steps.

	Returns:
	    pd.DataFrame: One row per phase endpoint, one column per QOI (plus
	    the actual sampled time ``t``, which may differ slightly from the
	    nominal boundary if the solver's adaptive stepping didn't land
	    exactly on it).
	"""
	boundaries = list(np.cumsum(step_durations))
	value_columns = [c for c in df.columns if c != "t"]

	rows = []
	for label, t_target in zip(STEP_LABELS, boundaries):
		idx = (df["t"] - t_target).abs().idxmin()
		row = {"phase": f"{label} end", "t": df.loc[idx, "t"]}
		row.update({col: df.loc[idx, col] for col in value_columns})
		rows.append(row)

	return pd.DataFrame(rows)


def run(results_dir: Path, stem_name: str, step_durations: Sequence[float]) -> pd.DataFrame:
	"""Loads a run's QOIs, generates all plots, and prints/saves the phase-endpoint summary.

	Args:
	    results_dir (Path): The simulation's output directory (e.g.
	        ``active_cylinder_flexion_results_random_dispersed``), i.e. the
	        ``UserInputs.project_prefix`` value actually produced by the run.
	    stem_name (str): The ``UserInputs.stem_name`` used for the run
	        (defaults to ``"active_cylinder_flexion"``).
	    step_durations (Sequence[float]): Durations of the flexion-onset,
	        contraction, and sustainment steps used for the run.

	Returns:
	    pd.DataFrame: The phase-endpoint summary table (also saved to
	    ``<results_dir>/images/phase_endpoint_summary.csv`` and printed to stdout).
	"""
	qois_path = results_dir / "results" / f"{stem_name}-qois.dat"
	images_folder = results_dir / "images"

	df = load_qois(qois_path)

	plot_activation_and_reorientation(df, step_durations, images_folder / "activation_and_reorientation.png")
	plot_remodel_trigger(df, step_durations, images_folder / "remodel_trigger.png")

	summary = summarize_phase_endpoints(df, step_durations)
	images_folder.mkdir(parents=True, exist_ok=True)
	summary.to_csv(images_folder / "phase_endpoint_summary.csv", index=False)

	print(f"Loaded {len(df)} time points from {qois_path}")
	print(summary.to_string(index=False))
	print(f"Plots and summary saved under {images_folder}")

	return summary


def _parse_args() -> argparse.Namespace:
	"""Parses command-line arguments for standalone execution."""
	parser = argparse.ArgumentParser(description="Plot the QOIs of a hill_cylinder_flexion_remodelling run.")
	parser.add_argument(
		"results_dir",
		type=Path,
		help="Path to the simulation's output directory (e.g. active_cylinder_flexion_results_random_dispersed).",
	)
	parser.add_argument(
		"--stem-name",
		type=str,
		default="active_cylinder_flexion",
		help="UserInputs.stem_name used for the run (default: active_cylinder_flexion).",
	)
	parser.add_argument(
		"--step-durations",
		type=float,
		nargs=3,
		default=[1.0, 2.0, 5.0],
		metavar=("ONSET", "CONTRACTION", "SUSTAINMENT"),
		help="Durations of the three steps, must match the UserInputs.steps used for the run (default: 1.0 2.0 5.0).",
	)
	return parser.parse_args()


if __name__ == "__main__":
	args = _parse_args()
	run(results_dir=args.results_dir, stem_name=args.stem_name, step_durations=args.step_durations)
