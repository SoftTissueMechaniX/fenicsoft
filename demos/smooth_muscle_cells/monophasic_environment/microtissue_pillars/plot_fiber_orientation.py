r"""Plot the in-plane fiber-orientation distribution, first vs. last checkpoint (f0 case).

Compares the tissue's fiber-angle histogram at the very first converged step (``t=0``,
the random, in-plane-isotropic seed built by :func:`playground_biaxial.build_fiber_field`)
against the last converged step actually written to a real solver run's own results
time series -- the same style of ``Q(theta)``/orientation-distribution figure the paper
itself reports (Mostert et al. 2026, Fig. 2/S5/S8), used here as a diagnostic for how
much reorientation actually occurred by the time a run stops (converged or diverged).

Reads directly from the ``dolfin_mech`` results time series written by
``solve_problem``'s ``write_sol=str(simulation_paths.results_base_name)`` (**not**
``checkpoint_solution``'s single-value exact-restart checkpoint, which only ever holds
the *final* converged state, not the full time history) -- via ``h5py``/``numpy``/plain
XML parsing, with **no** ``dolfin`` import at all, so this script runs in any plain
Python environment (including outside the devcontainer) against an already-produced
results file.

Usage::

    python3 plot_fiber_orientation.py
    python3 plot_fiber_orientation.py --stage b   # Stage B's own results instead
    python3 plot_fiber_orientation.py --results-xdmf /path/to/custom_results.xdmf

See ``plot_fiber_orientation_theta.py`` in
``../microtissue_pillars_theta/`` for the directly-comparable sibling script for the
theta-reparametrization variant -- both read a field named ``"fiber_orientation"``
(the same :attr:`playground_biaxial.UserInputs.fiber_name` string in both cases, see
that module's ``build_materials_theta``/``set_weak_form_and_bcs`` FOI-export comments)
and compute the identical mod-``pi`` angle + nematic order parameter, so the two PNGs
are meant to be compared side by side.

.. note::
    **DG0 vs. visualization-node values.** ``dolfin.XDMFFile``'s plain (non-checkpoint)
    ``write(function, t)`` may store a piecewise-constant (``DG0``, one value per cell)
    field either as genuine per-cell data or as a vertex-interpolated
    ("visualization") field, depending on the dolfin build -- this script reads
    whichever the file actually contains (see :func:`_read_field_at_step`'s own
    docstring) and does not attempt to distinguish the two: either way, every entry in
    the array is a bona fide sample of the local fiber angle, just at a per-cell or
    per-vertex spatial resolution, and the resulting histogram/order-parameter are
    computed identically regardless.
"""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Optional, Tuple

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

_DEMO_DIR = Path(__file__).resolve().parent


def _default_results_xdmf(stage: str) -> Path:
	"""Compute the default results-XDMF path for Stage A or Stage B, without importing dolfin.

	Mirrors ``cut_to_core._stage_paths_without_cleanup``'s own
	``results_folder = project_prefix / "results"`` /
	``results_base_name = results_folder / stem_name`` convention, and
	``dolfin_mech.core.TimeIntegrator``'s own ``write_sol=str(results_base_name)`` ->
	``<results_base_name>.xdmf`` file-naming convention (matching
	``fenicsoft.io.mesh_checkpoint.write_function_checkpoint``'s identical
	``f"{xdmf_base_path}.xdmf"`` pattern elsewhere in this codebase). Hardcodes the
	two stages' own ``project_prefix``/``stem_name`` default values directly (as
	plain strings) rather than importing ``playground_biaxial``/
	``playground_uniaxial_release`` (both of which import ``dolfin``), so this
	script stays runnable with no ``dolfin`` install.

	Args:
	    stage (str): ``"a"`` for the Stage A (biaxial, all-clamped) results, or
	        ``"b"`` for the Stage B (uniaxial release) results.

	Returns:
	    Path: The default results-XDMF path for that stage, relative to this
	    script's own directory (i.e. assumed run from
	    ``demos/smooth_muscle_cells/monophasic_environment/microtissue_pillars/``).

	Raises:
	    ValueError: If ``stage`` is neither ``"a"`` nor ``"b"``.
	"""
	if stage == "a":
		project_prefix, stem_name = "outputs_biaxial", "microtissue_biaxial"
	elif stage == "b":
		project_prefix, stem_name = "outputs_uniaxial_release", "microtissue_uniaxial_release"
	else:
		raise ValueError(f"stage must be 'a' or 'b', got {stage!r}.")
	return _DEMO_DIR / project_prefix / "results" / f"{stem_name}.xdmf"


def _iter_time_step_grids(xdmf_path: Path) -> List[Tuple[float, ET.Element]]:
	"""Parse an XDMF file into its per-time-step ``(time, Grid)`` pairs.

	A ``dolfin.XDMFFile`` time series is one ``<Domain><Grid
	CollectionType="Temporal">`` holding one child ``<Grid>`` per converged step,
	each carrying its own ``<Time Value="...">`` element -- this walks every
	``<Grid>`` in the file and keeps only the ones with a direct ``<Time>`` child
	(skipping the outer temporal-collection ``<Grid>`` itself, which has none),
	sorted by time.

	Args:
	    xdmf_path (Path): Path to the ``.xdmf`` file (its sibling ``.h5`` is read
	        separately, once a field's dataset path is known -- see
	        :func:`_find_field_dataset`).

	Returns:
	    List[Tuple[float, ET.Element]]: ``(time, grid_element)`` pairs, sorted by
	    ascending time.

	Raises:
	    FileNotFoundError: If ``xdmf_path`` does not exist.
	"""
	if not xdmf_path.exists():
		raise FileNotFoundError(
			f"Results XDMF not found: {xdmf_path}. Run the simulation first (or pass "
			"--results-xdmf explicitly if it was written somewhere else)."
		)
	root = ET.parse(xdmf_path).getroot()
	steps = []
	for grid in root.iter("Grid"):
		time_elem = grid.find("Time")
		if time_elem is None:
			continue
		steps.append((float(time_elem.get("Value")), grid))
	steps.sort(key=lambda pair: pair[0])
	return steps


def _find_field_dataset(grid: ET.Element, field_name: str) -> Optional[Tuple[str, str]]:
	"""Find a named field's HDF5 dataset reference within one time step's ``Grid``.

	Args:
	    grid (ET.Element): One time step's ``<Grid>`` element (from
	        :func:`_iter_time_step_grids`).
	    field_name (str): The FOI/subsol name to look for (e.g. ``"fiber_orientation"``
	        -- must match the ``name=`` string passed to ``problem.add_foi``/
	        ``add_subsol`` when the results file was written).

	Returns:
	    Optional[Tuple[str, str]]: ``(h5_filename, dataset_path)`` (e.g.
	    ``("microtissue_biaxial.h5", "/VisualisationVector/17")``), or ``None`` if
	    ``field_name`` has no ``<Attribute>`` in this ``Grid`` (e.g. it was added to
	    ``problem`` after this step's data was already written, or the name is
	    misspelled).
	"""
	for attribute in grid.findall("Attribute"):
		if attribute.get("Name") != field_name:
			continue
		data_item = attribute.find("DataItem")
		if data_item is None or not data_item.text:
			return None
		h5_ref, _, dataset_path = data_item.text.strip().partition(":")
		return h5_ref, dataset_path
	return None


def _read_field_at_step(xdmf_path: Path, h5_filename: str, dataset_path: str) -> NDArray[np.float64]:
	"""Load one field's raw array for one time step from its HDF5 sibling file.

	Args:
	    xdmf_path (Path): The ``.xdmf`` file being read (used only to resolve
	        ``h5_filename`` relative to its own directory).
	    h5_filename (str): The HDF5 file name referenced by the ``<DataItem>``
	        (typically relative to ``xdmf_path``'s own directory).
	    dataset_path (str): The internal HDF5 dataset path (e.g.
	        ``"/VisualisationVector/17"``).

	Returns:
	    NDArray[np.float64]: The raw array, shape ``(n, 3)`` for a vector field or
	    ``(n,)``/``(n, 1)`` for a scalar one, where ``n`` is however many
	    cells/vertices the file stores this field at (see the module docstring's
	    note on DG0-vs-visualization-node storage).
	"""
	h5_path = xdmf_path.parent / h5_filename
	with h5py.File(h5_path, "r") as h5_file:
		return np.asarray(h5_file[dataset_path], dtype=np.float64)


def load_first_and_last_step(xdmf_path: Path, field_name: str) -> Tuple[float, NDArray, float, NDArray]:
	"""Load a named field's array at the first and last time steps in a results file.

	Args:
	    xdmf_path (Path): The results ``.xdmf`` file (see :func:`_default_results_xdmf`).
	    field_name (str): The FOI/subsol name to extract (e.g. ``"fiber_orientation"``).

	Returns:
	    Tuple[float, NDArray, float, NDArray]: ``(t_first, values_first, t_last,
	    values_last)``.

	Raises:
	    FileNotFoundError: If ``xdmf_path`` does not exist.
	    ValueError: If ``field_name`` is not found at either the first or the last
	        step (e.g. it was never registered via ``problem.add_foi``/
	        ``add_subsol``, or the run has fewer than 2 converged steps written).
	"""
	steps = _iter_time_step_grids(xdmf_path)
	if len(steps) < 2:
		raise ValueError(
			f"{xdmf_path} holds fewer than 2 time steps ({len(steps)} found) -- "
			"need at least a first and a last step to compare."
		)
	(t_first, grid_first), (t_last, grid_last) = steps[0], steps[-1]

	first_ref = _find_field_dataset(grid_first, field_name)
	last_ref = _find_field_dataset(grid_last, field_name)
	if first_ref is None or last_ref is None:
		raise ValueError(
			f"Field {field_name!r} not found at t={t_first if first_ref is None else t_last} in {xdmf_path}. "
			"Check the name matches the string passed to problem.add_foi/add_subsol exactly."
		)

	values_first = _read_field_at_step(xdmf_path, *first_ref)
	values_last = _read_field_at_step(xdmf_path, *last_ref)
	return t_first, values_first, t_last, values_last


def vector_field_to_inplane_angle_degrees(values: NDArray[np.float64]) -> NDArray[np.float64]:
	r"""Convert a planar (:math:`x`-:math:`y`) vector field to a director angle in degrees.

	Uses :math:`\theta = \mathrm{atan2}(f_y, f_x)`, then wraps into
	:math:`[0, 180)` degrees (``theta modulo pi``): a fiber is a *director*
	(:math:`\mathbf{f}_0` and :math:`-\mathbf{f}_0` are physically identical, see
	``DESIGN.md`` section 3 in the theta-variant sibling folder), so the raw
	``atan2`` range of :math:`(-180, 180]` degrees would double-count every
	orientation as two histogram bins 180 degrees apart.

	Args:
	    values (NDArray[np.float64]): Shape ``(n, 2)`` or ``(n, 3)`` (the
	        :math:`z`-component, if present, is ignored -- fibers are modeled as
	        confined to the tissue's own plane, see
	        ``playground_biaxial.build_fiber_field``'s docstring).

	Returns:
	    NDArray[np.float64]: Shape ``(n,)``, each entry in :math:`[0, 180)` degrees.
	"""
	angle_rad = np.arctan2(values[:, 1], values[:, 0])
	return np.degrees(np.mod(angle_rad, np.pi))


def nematic_order_parameter(angle_degrees: NDArray[np.float64]) -> float:
	r"""Compute the 2D nematic (director) order parameter of an angle distribution.

	.. math::
	    S = \left| \left\langle e^{2 i \theta} \right\rangle \right|
	      = \sqrt{\langle \cos 2\theta \rangle^2 + \langle \sin 2\theta \rangle^2}

	:math:`S=0` for a perfectly isotropic (uniform) angle distribution, :math:`S=1`
	for perfect single-direction alignment -- the standard scalar order parameter
	for headless (pi-periodic) directors, used here as a compact single-number
	summary of "how anisotropic" the fiber distribution is at a given checkpoint,
	directly comparable between the f0 and theta cases (and, loosely, to the
	paper's own qualitative "disorganized" -> "organized" narrative).

	Args:
	    angle_degrees (NDArray[np.float64]): Angles in degrees, any range (only
	        ``2*theta``'s trigonometric functions are used, so the result is
	        insensitive to which :math:`\pi`-periodic branch each angle was
	        wrapped into).

	Returns:
	    float: The order parameter :math:`S \in [0, 1]`.
	"""
	angle_rad = np.radians(angle_degrees)
	return float(np.hypot(np.mean(np.cos(2.0 * angle_rad)), np.mean(np.sin(2.0 * angle_rad))))


def plot_orientation_comparison(
	t_first: float,
	angles_first_degrees: NDArray[np.float64],
	t_last: float,
	angles_last_degrees: NDArray[np.float64],
	output_path: Path,
	title: str,
	bins: int = 36,
) -> None:
	"""Render and save the overlaid first-vs-last fiber-angle histogram.

	Args:
	    t_first (float): First step's time value (s), for the legend/title.
	    angles_first_degrees (NDArray[np.float64]): First step's angles, degrees,
	        already wrapped to :math:`[0, 180)` (see
	        :func:`vector_field_to_inplane_angle_degrees`).
	    t_last (float): Last step's time value (s).
	    angles_last_degrees (NDArray[np.float64]): Last step's angles, degrees.
	    output_path (Path): Where to save the PNG.
	    title (str): Figure title (e.g. naming which case/stage this is).
	    bins (int): Number of histogram bins over :math:`[0, 180)` degrees.
	"""
	s_first = nematic_order_parameter(angles_first_degrees)
	s_last = nematic_order_parameter(angles_last_degrees)

	fig, ax = plt.subplots(figsize=(7, 5))
	bin_edges = np.linspace(0.0, 180.0, bins + 1)
	ax.hist(
		angles_first_degrees,
		bins=bin_edges,
		alpha=0.5,
		density=True,
		label=f"t = {t_first:.1f} s  (S = {s_first:.3f})",
		color="tab:blue",
	)
	ax.hist(
		angles_last_degrees,
		bins=bin_edges,
		alpha=0.5,
		density=True,
		label=f"t = {t_last:.1f} s  (S = {s_last:.3f})",
		color="tab:orange",
	)
	ax.set_xlabel("Fiber angle (degrees, mod 180)")
	ax.set_ylabel("Probability density")
	ax.set_title(title)
	ax.set_xlim(0.0, 180.0)
	ax.legend()
	fig.tight_layout()
	fig.savefig(output_path, dpi=150)
	plt.close(fig)


def main() -> None:
	"""CLI entry point: load, compare, plot, and print a short numeric summary."""
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument(
		"--stage",
		choices=("a", "b"),
		default="a",
		help="Which stage's own results to read (default: 'a', the biaxial hold).",
	)
	parser.add_argument(
		"--results-xdmf",
		type=Path,
		default=None,
		help="Explicit path to the results .xdmf file, overriding --stage's default location.",
	)
	parser.add_argument(
		"--field-name",
		default="fiber_orientation",
		help="FOI/subsol name to read (default: 'fiber_orientation', i.e. UserInputs.fiber_name).",
	)
	parser.add_argument("--bins", type=int, default=36, help="Number of histogram bins over [0, 180) degrees.")
	parser.add_argument(
		"--output",
		type=Path,
		default=None,
		help="Output PNG path (default: fiber_orientation_<stage>.png next to this script).",
	)
	args = parser.parse_args()

	xdmf_path = args.results_xdmf or _default_results_xdmf(args.stage)
	output_path = args.output or (_DEMO_DIR / f"fiber_orientation_{args.stage}.png")

	t_first, values_first, t_last, values_last = load_first_and_last_step(xdmf_path, args.field_name)
	angles_first = vector_field_to_inplane_angle_degrees(values_first)
	angles_last = vector_field_to_inplane_angle_degrees(values_last)

	plot_orientation_comparison(
		t_first,
		angles_first,
		t_last,
		angles_last,
		output_path,
		title=f"Fiber orientation distribution -- f0 case, Stage {args.stage.upper()}",
		bins=args.bins,
	)

	print(f"Read {xdmf_path}")
	print(f"  t = {t_first:.1f} s: n = {len(angles_first)}, S = {nematic_order_parameter(angles_first):.4f}")
	print(f"  t = {t_last:.1f} s: n = {len(angles_last)}, S = {nematic_order_parameter(angles_last):.4f}")
	print(f"Saved {output_path}")


if __name__ == "__main__":
	main()
