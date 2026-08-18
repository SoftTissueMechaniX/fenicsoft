r"""Plot the in-plane fiber-orientation distribution, first vs. last checkpoint (theta case).

Direct sibling of
``../microtissue_pillars/plot_fiber_orientation.py`` (the f0, non-theta case) --
same histogram/nematic-order-parameter comparison, same ``[0, 180)``-degree
mod-:math:`\pi` convention, same "no ``dolfin`` import, read the real results XDMF/H5
time series directly" approach -- so the two PNGs are meant to sit side by side for a
direct f0-vs-theta comparison at matched calibration/schedule (see this folder's
``DESIGN.md`` and the design draft's own ``playground_biaxial_theta.UserInputs``,
which inherits every geometry/material/loading field from the non-theta
``playground_biaxial.UserInputs`` unchanged -- only the fiber-remodeling machinery
differs between the two cases).

The one real difference: this script reads ``theta`` (the scalar subsol) **directly**
as the primary source of the angle distribution, rather than reconstructing an angle
from a vector field via ``atan2`` -- ``theta`` *is* the angle by construction (see
``orientation_factory_methods_theta.f0_from_theta``), so no reconstruction step is
needed. As a sanity check on that reconstruction (and on the FOI export wiring itself,
see ``playground_biaxial_theta.set_weak_form_and_bcs``'s FOI-export comment), this
script *also* reads the reconstructed ``"fiber_orientation"`` vector FOI when present
(the same field name the non-theta case uses) and reports the largest discrepancy
between ``atan2(f0_y, f0_x) mod pi`` and ``theta mod pi`` at the last step -- this
should be at most a small projection/floating-point residual, not a systematic offset;
a large discrepancy would indicate a real wiring bug in ``f0_from_theta`` or the FOI
export, not just numerical noise.

Usage::

    python3 plot_fiber_orientation_theta.py
    python3 plot_fiber_orientation_theta.py --stage b
    python3 plot_fiber_orientation_theta.py --results-xdmf /path/to/custom_results.xdmf

.. warning::
    **Design draft context.** Like every other file in this folder, this script has
    only been exercised against a synthetic, hand-built XDMF/H5 fixture (matching the
    structure a real ``dolfin_mech`` results file is expected to have) -- not yet
    against an actual devcontainer run of ``playground_biaxial_theta.py`` /
    ``playground_uniaxial_release_theta.py``, since neither has been run for real yet.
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
	"""Compute the default results-XDMF path for the theta Stage A or Stage B.

	Mirrors ``../microtissue_pillars/plot_fiber_orientation.py``'s own
	``_default_results_xdmf`` exactly, using the theta variant's own
	``project_prefix``/``stem_name`` defaults
	(:attr:`playground_biaxial_theta.UserInputs`/
	:attr:`playground_uniaxial_release_theta.UserInputs`) instead of importing those
	modules directly (both import ``dolfin``), so this script stays runnable with no
	``dolfin`` install.

	Args:
	    stage (str): ``"a"`` for the theta Stage A results, or ``"b"`` for the theta
	        Stage B (uniaxial release) results.

	Returns:
	    Path: The default results-XDMF path for that stage, relative to this script's
	    own directory.

	Raises:
	    ValueError: If ``stage`` is neither ``"a"`` nor ``"b"``.
	"""
	if stage == "a":
		project_prefix, stem_name = "outputs_biaxial_theta", "microtissue_biaxial_theta"
	elif stage == "b":
		project_prefix, stem_name = "outputs_uniaxial_release_theta", "microtissue_uniaxial_release_theta"
	else:
		raise ValueError(f"stage must be 'a' or 'b', got {stage!r}.")
	return _DEMO_DIR / project_prefix / "results" / f"{stem_name}.xdmf"


def _iter_time_step_grids(xdmf_path: Path) -> List[Tuple[float, ET.Element]]:
	"""Parse an XDMF file into its per-time-step ``(time, Grid)`` pairs.

	Byte-for-byte identical to
	``plot_fiber_orientation._iter_time_step_grids`` -- duplicated here rather than
	imported so this script has no runtime dependency on the non-theta demo folder
	(same convention already used between ``cut_to_core.py``/``cut_to_core_theta.py``).

	Args:
	    xdmf_path (Path): Path to the ``.xdmf`` file.

	Returns:
	    List[Tuple[float, ET.Element]]: ``(time, grid_element)`` pairs, sorted by
	    ascending time.

	Raises:
	    FileNotFoundError: If ``xdmf_path`` does not exist.
	"""
	if not xdmf_path.exists():
		raise FileNotFoundError(
			f"Results XDMF not found: {xdmf_path}. Run the theta-variant simulation first "
			"(or pass --results-xdmf explicitly if it was written somewhere else)."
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

	Byte-for-byte identical to ``plot_fiber_orientation._find_field_dataset``.

	Args:
	    grid (ET.Element): One time step's ``<Grid>`` element.
	    field_name (str): The FOI/subsol name to look for (e.g. ``"fiber_angle_theta"``
	        or ``"fiber_orientation"``).

	Returns:
	    Optional[Tuple[str, str]]: ``(h5_filename, dataset_path)``, or ``None`` if
	    ``field_name`` has no ``<Attribute>`` in this ``Grid``.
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

	Byte-for-byte identical to ``plot_fiber_orientation._read_field_at_step``.

	Args:
	    xdmf_path (Path): The ``.xdmf`` file being read.
	    h5_filename (str): The HDF5 file name referenced by the ``<DataItem>``.
	    dataset_path (str): The internal HDF5 dataset path.

	Returns:
	    NDArray[np.float64]: The raw array for this field at this step.
	"""
	h5_path = xdmf_path.parent / h5_filename
	with h5py.File(h5_path, "r") as h5_file:
		return np.asarray(h5_file[dataset_path], dtype=np.float64)


def load_first_and_last_step(xdmf_path: Path, field_name: str) -> Tuple[float, NDArray, float, NDArray]:
	"""Load a named field's array at the first and last time steps in a results file.

	Args:
	    xdmf_path (Path): The results ``.xdmf`` file.
	    field_name (str): The FOI/subsol name to extract (default caller:
	        ``"fiber_angle_theta"``).

	Returns:
	    Tuple[float, NDArray, float, NDArray]: ``(t_first, values_first, t_last,
	    values_last)``.

	Raises:
	    FileNotFoundError: If ``xdmf_path`` does not exist.
	    ValueError: If ``field_name`` is not found at either the first or the last
	        step.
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
			"Check the name matches UserInputs.theta_name (Stage A) or the same field re-exported "
			"in Stage B, exactly."
		)

	values_first = _read_field_at_step(xdmf_path, *first_ref)
	values_last = _read_field_at_step(xdmf_path, *last_ref)
	return t_first, values_first, t_last, values_last


def theta_field_to_angle_degrees(values: NDArray[np.float64]) -> NDArray[np.float64]:
	r"""Convert the raw ``theta`` scalar field into a director angle in degrees.

	Unlike the f0 (non-theta) case, no ``atan2`` reconstruction is needed: ``theta``
	*is* the fiber angle by construction
	(:math:`\mathbf{f}_0(\theta) = (\cos\theta, \sin\theta, 0)`, see this folder's
	``DESIGN.md`` section 3). Still wraps into :math:`[0, 180)` degrees (``theta``
	modulo :math:`\pi`), exactly like the f0 case's own
	:func:`plot_fiber_orientation.vector_field_to_inplane_angle_degrees`, since the
	subsol's own solved values are not otherwise guaranteed to stay within any
	particular branch as the ``ThetaRelaxation`` residual evolves it.

	Args:
	    values (NDArray[np.float64]): Shape ``(n,)`` or ``(n, 1)``, ``theta`` in
	        radians.

	Returns:
	    NDArray[np.float64]: Shape ``(n,)``, each entry in :math:`[0, 180)` degrees.
	"""
	theta_rad = values.reshape(-1)
	return np.degrees(np.mod(theta_rad, np.pi))


def nematic_order_parameter(angle_degrees: NDArray[np.float64]) -> float:
	r"""Compute the 2D nematic (director) order parameter of an angle distribution.

	Byte-for-byte identical formula to
	``plot_fiber_orientation.nematic_order_parameter`` -- see that function's own
	docstring for the full definition and interpretation.

	Args:
	    angle_degrees (NDArray[np.float64]): Angles in degrees.

	Returns:
	    float: The order parameter :math:`S \in [0, 1]`.
	"""
	angle_rad = np.radians(angle_degrees)
	return float(np.hypot(np.mean(np.cos(2.0 * angle_rad)), np.mean(np.sin(2.0 * angle_rad))))


def cross_check_reconstructed_f0(
	xdmf_path: Path, theta_degrees_last: NDArray[np.float64], vector_field_name: str = "fiber_orientation"
) -> Optional[float]:
	r"""Sanity-check ``f0_from_theta``'s reconstruction against ``theta`` at the last step.

	If the reconstructed vector FOI (``vector_field_name``, default
	``"fiber_orientation"`` -- see ``playground_biaxial_theta.set_weak_form_and_bcs``'s
	FOI-export comment) is present at the same last step already loaded for
	``theta_degrees_last``, computes ``atan2(f0_y, f0_x) mod pi`` in degrees and
	returns the largest absolute discrepancy against ``theta_degrees_last`` (accounting
	for the mod-180 wraparound). A large value here would flag a real bug in
	``f0_from_theta``/the FOI wiring, not just floating-point noise -- see
	``orientation_factory_methods_theta``'s own numerically-verified
	``Q(theta)``/eigenvector-equivalence claim (~1e-14 degree agreement in that
	isolated numpy check) for the expected order of magnitude if everything is wired
	correctly.

	Args:
	    xdmf_path (Path): The results ``.xdmf`` file already used for ``theta``.
	    theta_degrees_last (NDArray[np.float64]): The last step's ``theta`` angles in
	        degrees (from :func:`theta_field_to_angle_degrees`), same array length/order
	        as the reconstructed vector field is expected to have.
	    vector_field_name (str): The reconstructed-vector FOI's name.

	Returns:
	    Optional[float]: The largest absolute per-entry discrepancy, in degrees, or
	    ``None`` if ``vector_field_name`` is not present at the last step (e.g. an
	    older results file written before the FOI-export fix was added).
	"""
	steps = _iter_time_step_grids(xdmf_path)
	_, grid_last = steps[-1]
	ref = _find_field_dataset(grid_last, vector_field_name)
	if ref is None:
		return None
	vector_values = _read_field_at_step(xdmf_path, *ref)
	reconstructed_degrees = np.degrees(np.mod(np.arctan2(vector_values[:, 1], vector_values[:, 0]), np.pi))
	# Wraparound-aware difference: both sides live on a mod-180-degree circle.
	diff = (reconstructed_degrees - theta_degrees_last + 90.0) % 180.0 - 90.0
	return float(np.max(np.abs(diff)))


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

	Byte-for-byte identical plotting logic to
	``plot_fiber_orientation.plot_orientation_comparison`` -- see that function's own
	docstring.

	Args:
	    t_first (float): First step's time value (s).
	    angles_first_degrees (NDArray[np.float64]): First step's angles, degrees.
	    t_last (float): Last step's time value (s).
	    angles_last_degrees (NDArray[np.float64]): Last step's angles, degrees.
	    output_path (Path): Where to save the PNG.
	    title (str): Figure title.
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
	ax.set_xlabel("Fiber angle theta (degrees, mod 180)")
	ax.set_ylabel("Probability density")
	ax.set_title(title)
	ax.set_xlim(0.0, 180.0)
	ax.legend()
	fig.tight_layout()
	fig.savefig(output_path, dpi=150)
	plt.close(fig)


def main() -> None:
	"""CLI entry point: load, compare, plot, print a numeric summary, and cross-check f0(theta)."""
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
		default="fiber_angle_theta",
		help="FOI/subsol name to read (default: 'fiber_angle_theta', i.e. UserInputs.theta_name).",
	)
	parser.add_argument("--bins", type=int, default=36, help="Number of histogram bins over [0, 180) degrees.")
	parser.add_argument(
		"--output",
		type=Path,
		default=None,
		help="Output PNG path (default: fiber_orientation_theta_<stage>.png next to this script).",
	)
	parser.add_argument(
		"--skip-cross-check",
		action="store_true",
		help="Skip the f0_from_theta reconstruction sanity check against the vector FOI.",
	)
	args = parser.parse_args()

	xdmf_path = args.results_xdmf or _default_results_xdmf(args.stage)
	output_path = args.output or (_DEMO_DIR / f"fiber_orientation_theta_{args.stage}.png")

	t_first, values_first, t_last, values_last = load_first_and_last_step(xdmf_path, args.field_name)
	angles_first = theta_field_to_angle_degrees(values_first)
	angles_last = theta_field_to_angle_degrees(values_last)

	plot_orientation_comparison(
		t_first,
		angles_first,
		t_last,
		angles_last,
		output_path,
		title=f"Fiber orientation distribution -- theta case, Stage {args.stage.upper()}",
		bins=args.bins,
	)

	print(f"Read {xdmf_path}")
	print(f"  t = {t_first:.1f} s: n = {len(angles_first)}, S = {nematic_order_parameter(angles_first):.4f}")
	print(f"  t = {t_last:.1f} s: n = {len(angles_last)}, S = {nematic_order_parameter(angles_last):.4f}")
	print(f"Saved {output_path}")

	if not args.skip_cross_check:
		max_discrepancy = cross_check_reconstructed_f0(xdmf_path, angles_last)
		if max_discrepancy is None:
			print("Cross-check skipped: no 'fiber_orientation' vector FOI found at the last step.")
		else:
			print(f"Cross-check vs. reconstructed f0(theta): max discrepancy = {max_discrepancy:.6f} degrees")


if __name__ == "__main__":
	main()
