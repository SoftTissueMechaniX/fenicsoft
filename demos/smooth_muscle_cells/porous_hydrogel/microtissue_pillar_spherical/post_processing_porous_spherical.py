r"""Post-processing extension: :math:`\Phi_c`/:math:`p_l` ROI summary statistics.

Companion to ``post_processing_spherical.py`` (fiber-orientation statistics,
unchanged), reusing the same dolfin-free ``xdmf_results_io`` machinery to
report first-step vs. last-step summary statistics for the two new porous
fields, restricted to the same central-square ROI by default (``--whole-domain``
to disable, exactly mirroring the fiber-orientation script's own CLI).

Usage::

    python3 post_processing_porous_spherical.py --stage a
    python3 post_processing_porous_spherical.py --stage b --whole-domain
"""

import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import numpy.typing as npt
from xdmf_results_io import (
	DEFAULT_BOX_SIDE_UM,
	DEFAULT_CENTER_X_UM,
	DEFAULT_CENTER_Y_UM,
	load_first_and_last_step,
	load_first_and_last_step_roi_mask_by_node,
)


def _default_porous_results_xdmf(demo_dir: Path, stage: str) -> Path:
	"""Default results-XDMF path for a porous Stage A or Stage B run.

	Mirrors ``xdmf_results_io.default_results_xdmf``, but against this package's
	own porous project/stem naming (``UserInputs.project_prefix``/``stem_name``
	in ``playground_biaxial_porous_spherical.py``/
	``playground_uniaxial_release_porous_spherical.py``), not the monophasic
	demo's.

	Args:
	    demo_dir (Path): Directory the results subfolders live under.
	    stage (str): ``"a"`` or ``"b"``.

	Returns:
	    Path: The default results-XDMF path for that stage.

	Raises:
	    ValueError: If ``stage`` is neither ``"a"`` nor ``"b"``.
	"""
	if stage == "a":
		project_prefix, stem_name = "outputs_biaxial_porous_spherical", "microtissue_biaxial_porous_spherical"
	elif stage == "b":
		project_prefix, stem_name = (
			"outputs_uniaxial_release_porous_spherical",
			"microtissue_uniaxial_release_porous_spherical",
		)
	else:
		raise ValueError(f"stage must be 'a' or 'b', got {stage!r}.")
	return demo_dir / project_prefix / "results" / f"{stem_name}.xdmf"


def _summary_stats(values: npt.NDArray[np.float64]) -> Dict[str, float]:
	"""Compact summary (mean/std/min/max) of a 1D array of per-vertex (CG1) values."""
	return {
		"mean": float(np.mean(values)),
		"std": float(np.std(values)),
		"min": float(np.min(values)),
		"max": float(np.max(values)),
	}


def _print_stats(label: str, stats: Dict[str, float]) -> None:
	print(
		f"{label:>28s}: mean={stats['mean']:.4g} std={stats['std']:.4g} min={stats['min']:.4g} max={stats['max']:.4g}"
	)


def summarize_field(
	results_xdmf: Path,
	field_name: str,
	whole_domain: bool,
	center_x_um: float,
	center_y_um: float,
	box_side_um: float,
) -> None:
	"""Print first-step vs. last-step summary statistics for one field, over the ROI (or whole domain).

	Uses :func:`xdmf_results_io.load_first_and_last_step_roi_mask_by_node`, **not**
	its cell-centroid-based counterpart (``load_first_and_last_step_roi_mask``): both
	fields this module ever summarizes (``cell_fraction``/``liquid_pressure``) are CG1
	subsols (:class:`playground_biaxial_porous_spherical.UserInputs`), written to XDMF
	one value per mesh *vertex*, not one per cell like the monophasic sibling's DG0
	``theta``/``phi`` this ``xdmf_results_io`` module was originally written for.
	Using the cell-based mask here raises ``IndexError: boolean index did not match
	indexed array`` the first time it actually runs, since a CG1 field's array is
	sized by vertex count, not (generally larger) cell count.

	Args:
	    results_xdmf (Path): Path to the results ``.xdmf`` file.
	    field_name (str): The FOI name to summarize (e.g. ``"cell_fraction"`` or ``"liquid_pressure"``).
	    whole_domain (bool): If True, skip ROI filtering.
	    center_x_um (float): ROI square center x, micrometers.
	    center_y_um (float): ROI square center y, micrometers.
	    box_side_um (float): ROI square side, micrometers.
	"""
	t_first, values_first, t_last, values_last = load_first_and_last_step(results_xdmf, field_name)

	if not whole_domain:
		mask = load_first_and_last_step_roi_mask_by_node(
			results_xdmf, center_x_um * 1e-6, center_y_um * 1e-6, box_side_um * 1e-6
		)
		if not mask.any():
			raise ValueError(
				"ROI square contains no vertices -- adjust --center-*-um/--box-side-um, or pass --whole-domain."
			)
		values_first = values_first[mask]
		values_last = values_last[mask]

	print(f"\n{field_name} (t={t_first:.1f}s -> t={t_last:.1f}s, {'whole domain' if whole_domain else 'ROI'}):")
	_print_stats(f"t={t_first:.1f}s", _summary_stats(values_first))
	_print_stats(f"t={t_last:.1f}s", _summary_stats(values_last))


def main() -> None:
	"""CLI entry point: report phi_c/p_l ROI (or whole-domain) summary statistics."""
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--stage", choices=("a", "b"), default="a", help="Which stage's own results to read.")
	parser.add_argument("--results-xdmf", type=Path, default=None, help="Explicit results .xdmf path override.")
	parser.add_argument("--cell-fraction-field-name", default="cell_fraction", help="Phi_c FOI/subsol name.")
	parser.add_argument("--pressure-field-name", default="liquid_pressure", help="p_l FOI/subsol name.")
	parser.add_argument("--whole-domain", action="store_true", help="Disable ROI filtering.")
	parser.add_argument("--box-side-um", type=float, default=DEFAULT_BOX_SIDE_UM, help="ROI square side, um.")
	parser.add_argument("--center-x-um", type=float, default=DEFAULT_CENTER_X_UM, help="ROI square center x, um.")
	parser.add_argument("--center-y-um", type=float, default=DEFAULT_CENTER_Y_UM, help="ROI square center y, um.")
	args = parser.parse_args()

	results_xdmf = args.results_xdmf or _default_porous_results_xdmf(Path(__file__).parent, args.stage)

	for field_name in (args.cell_fraction_field_name, args.pressure_field_name):
		summarize_field(
			results_xdmf, field_name, args.whole_domain, args.center_x_um, args.center_y_um, args.box_side_um
		)


if __name__ == "__main__":
	main()
