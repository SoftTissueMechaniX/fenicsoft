r"""Plot the in-plane fiber-orientation distribution, first vs. last checkpoint.

Compares the tissue's fiber-angle histogram at the very first converged step
(the random, in-plane-isotropic seed) against the last converged step actually
written to a real solver run's own results time series. This acts as a diagnostic
for how much reorientation actually occurred by the time a run stops (converged
or diverged).

Reads directly from the ``dolfin_mech`` results time series written by
``solve_problem``'s ``write_sol=str(simulation_paths.results_base_name)``
via ``h5py``/``numpy``/plain XML parsing, with **no** ``dolfin`` import at all,
so this script runs in any plain Python environment against an already-produced
results file.

The script reads ``theta`` (the scalar subsol) **directly** as the primary source
of the angle distribution. As a sanity check on the FOI export wiring, it also reads
the reconstructed ``"fiber_orientation"`` vector FOI when present and reports the
largest discrepancy between ``atan2(f0_y, f0_x) mod pi`` and ``theta mod pi`` at
the last step.

**Region-of-interest (ROI) filtering.** ``theta`` lives on a DG0 (cell-wise
constant) space, so it can be spatially filtered by computing each cell's
centroid from the same ``.xdmf``/HDF5 time series (reading the ``Topology``
and ``Geometry`` datasets, no ``dolfin`` needed) and keeping only cells whose
centroid falls inside an axis-aligned square in the (x, y) plane. This
reproduces the reference paper's practice of reporting fiber-orientation
statistics only within a small central patch, away from the pillars/clamps,
so Stage A (BMT, full core strip) and Stage B (uniaxial release, core-only
submesh) become directly comparable and edge effects near the clamped/pillar
regions are excluded. The default ROI is a 130 um square centered on
``(side_length_x + core_length_x / 2, width_y / 2)`` -- i.e. exactly the same
point as ``playground_biaxial_theta.UserInputs.core_top_center_point`` (with
``side_length_x=250e-6``, ``core_length_x=375e-6``, ``width_y=875e-6`` m,
giving a center at (437.5, 437.5) um) -- which is well inside the CORE patch
for both stages and therefore usable unmodified for Stage B's core-only mesh.

Usage::

	python3 plot_fiber_orientation_theta.py
	python3 plot_fiber_orientation_theta.py --stage b
	python3 plot_fiber_orientation_theta.py --results-xdmf /path/to/custom_results.xdmf
	python3 plot_fiber_orientation_theta.py --box-side-um 130 --center-x-um 437.5 --center-y-um 437.5
	python3 plot_fiber_orientation_theta.py --whole-domain   # disable ROI filtering (old behavior)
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

# Default ROI, matching playground_biaxial_theta.UserInputs's own geometry
# (side_length_x=250e-6, core_length_x=375e-6, width_y=875e-6 m), i.e. the
# same (x, y) point as UserInputs.core_top_center_point. Kept as module
# constants (rather than importing the dolfin-dependent module) so this
# script stays runnable with no dolfin install.
_DEFAULT_CENTER_X_UM: float = 437.5
_DEFAULT_CENTER_Y_UM: float = 437.5
_DEFAULT_BOX_SIDE_UM: float = 130.0


def _default_results_xdmf(stage: str) -> Path:
	"""Compute the default results-XDMF path for the theta Stage A or Stage B.

	Uses the theta variant's own ``project_prefix``/``stem_name`` defaults
	instead of importing the modules directly, so this script stays runnable
	with no ``dolfin`` install.

	Args:
		stage (str): ``"a"`` for the theta Stage A results, or ``"b"`` for the
			theta Stage B (uniaxial release) results.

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

	A ``dolfin.XDMFFile`` time series is one ``<Domain><Grid CollectionType="Temporal">``
	holding one child ``<Grid>`` per converged step, each carrying its own
	``<Time Value="...">`` element -- this walks every ``<Grid>`` in the file and
	keeps only the ones with a direct ``<Time>`` child, sorted by time.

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
		steps.append((float(time_elem.get("Value")), grid))  # type:ignore
	steps.sort(key=lambda pair: pair[0])  # type:ignore
	return steps


def _find_field_dataset(grid: ET.Element, field_name: str) -> Optional[Tuple[str, str]]:
	"""Find a named field's HDF5 dataset reference within one time step's ``Grid``.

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


def _find_element_dataset(grid: ET.Element, tag_name: str) -> Optional[Tuple[str, str]]:
	"""Find a ``<Topology>`` or ``<Geometry>`` element's HDF5 dataset reference in a ``Grid``.

	Mirrors :func:`_find_field_dataset`, but for the mesh-defining elements
	(``"Topology"`` = cell-vertex connectivity, ``"Geometry"`` = vertex coordinates)
	rather than a named ``<Attribute>``. ``dolfin.XDMFFile`` writes both directly as
	children of each time step's own ``<Grid>``, pointing at the same static HDF5
	datasets across every step (the mesh itself does not change over the time series),
	so this can safely be called on any one ``Grid`` in the file.

	Args:
		grid (ET.Element): One time step's ``<Grid>`` element.
		tag_name (str): Either ``"Topology"`` or ``"Geometry"``.

	Returns:
		Optional[Tuple[str, str]]: ``(h5_filename, dataset_path)``, or ``None`` if
		``tag_name`` has no such child (or no nested ``<DataItem>``) in this ``Grid``.
	"""
	element = grid.find(tag_name)
	if element is None:
		return None
	data_item = element.find("DataItem")
	if data_item is None or not data_item.text:
		return None
	h5_ref, _, dataset_path = data_item.text.strip().partition(":")
	return h5_ref, dataset_path


def _read_field_at_step(xdmf_path: Path, h5_filename: str, dataset_path: str) -> NDArray[np.float64]:
	"""Load one field's raw array for one time step from its HDF5 sibling file.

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


def _read_raw_dataset(xdmf_path: Path, h5_filename: str, dataset_path: str) -> NDArray:  # type: ignore
	"""Load one dataset's raw array, keeping its native HDF5 dtype.

	Used for mesh connectivity, where forcing ``float64`` (as :func:`_read_field_at_step`
	does for field values) would risk precision loss on large vertex indices before
	they are used to index the coordinate array.

	Args:
		xdmf_path (Path): The ``.xdmf`` file being read.
		h5_filename (str): The HDF5 file name referenced by the ``<DataItem>``.
		dataset_path (str): The internal HDF5 dataset path.

	Returns:
		NDArray: The raw array for this dataset, in its own native dtype.
	"""
	h5_path = xdmf_path.parent / h5_filename
	with h5py.File(h5_path, "r") as h5_file:
		return np.asarray(h5_file[dataset_path])


def load_cell_centroids(xdmf_path: Path, grid: ET.Element) -> NDArray[np.float64]:
	"""Compute every cell's centroid ``(x, y, z)`` from a ``Grid``'s own Topology/Geometry.

	Reads the cell-vertex connectivity (``Topology``) and vertex coordinates
	(``Geometry``) straight from the same HDF5 sibling file used for field values,
	then averages each cell's own vertex coordinates. This is what lets a DG0
	field's per-cell dof array be spatially masked with no ``dolfin`` import: DG0
	dof ordering matches ``Topology``'s own cell ordering, since ``dolfin.XDMFFile``
	writes cell-centered ``Attribute`` data aligned with the ``Topology`` it wrote
	for that same ``Grid``.

	Args:
		xdmf_path (Path): The results ``.xdmf`` file.
		grid (ET.Element): Any one time step's ``<Grid>`` element (the mesh is
			assumed static across the whole time series, i.e. no remeshing/AMR).

	Returns:
		NDArray[np.float64]: Shape ``(n_cells, 3)``, each row the ``(x, y, z)``
		centroid of one cell, in ``Topology`` cell order.

	Raises:
		ValueError: If this ``Grid`` has no ``Topology`` and/or ``Geometry`` element,
			e.g. because the results file predates this script's expectations or was
			written with a non-``dolfin`` XDMF writer.
	"""
	topology_ref = _find_element_dataset(grid, "Topology")
	geometry_ref = _find_element_dataset(grid, "Geometry")
	if topology_ref is None or geometry_ref is None:
		raise ValueError(
			"No <Topology>/<Geometry> found in this Grid -- cannot compute cell centroids for "
			"ROI filtering. Pass --whole-domain to skip spatial filtering, or check that "
			"results-xdmf was written by dolfin.XDMFFile with the mesh included per time step."
		)
	connectivity = _read_raw_dataset(xdmf_path, *topology_ref).astype(np.int64)
	coordinates = _read_field_at_step(xdmf_path, *geometry_ref)
	# connectivity: (n_cells, nodes_per_cell) local vertex indices into coordinates.
	cell_vertex_coords = coordinates[connectivity]  # (n_cells, nodes_per_cell, 3)
	return cell_vertex_coords.mean(axis=1)


def central_square_roi_mask(
	centroids: NDArray[np.float64],
	center_x: float,
	center_y: float,
	box_side: float,
) -> NDArray[np.bool_]:
	"""Boolean mask selecting cells whose centroid falls in an axis-aligned (x, y) square.

	Filters only on the in-plane (x, y) footprint, ignoring z (the gel's thickness):
	the ROI is meant to exclude pillar/clamp edge effects in-plane, the same way the
	reference paper restricts its own fiber-orientation statistics to a small central
	patch, not to select a sub-slab of the gel's thickness.

	Args:
		centroids (NDArray[np.float64]): Shape ``(n_cells, 3)``, from
			:func:`load_cell_centroids`.
		center_x (float): ROI square's center x-coordinate, in the same length units
			as ``centroids`` (meters, if read straight from the results file).
		center_y (float): ROI square's center y-coordinate, same units.
		box_side (float): ROI square's full side length, same units.

	Returns:
		NDArray[np.bool_]: Shape ``(n_cells,)``, ``True`` for cells kept.
	"""
	half_side = box_side / 2.0
	dx = np.abs(centroids[:, 0] - center_x)
	dy = np.abs(centroids[:, 1] - center_y)
	return (dx <= half_side) & (dy <= half_side)


def load_first_and_last_step(xdmf_path: Path, field_name: str) -> Tuple[float, NDArray, float, NDArray]:  # type: ignore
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


def load_first_and_last_step_roi_mask(
	xdmf_path: Path,
	center_x: float,
	center_y: float,
	box_side: float,
) -> NDArray[np.bool_]:
	"""Compute the ROI mask once, from the first step's own mesh.

	The mesh is assumed static across the time series (no remeshing/AMR between
	the first and last converged steps), so computing centroids/mask once and
	reusing it for both steps is both correct and cheaper than recomputing per step.

	Args:
		xdmf_path (Path): The results ``.xdmf`` file.
		center_x (float): ROI square's center x-coordinate (meters).
		center_y (float): ROI square's center y-coordinate (meters).
		box_side (float): ROI square's full side length (meters).

	Returns:
		NDArray[np.bool_]: Shape ``(n_cells,)``, ``True`` for cells kept, in the same
		cell order as every DG0 field's own dof array (e.g. ``theta``).
	"""
	steps = _iter_time_step_grids(xdmf_path)
	_, grid_first = steps[0]
	centroids = load_cell_centroids(xdmf_path, grid_first)
	return central_square_roi_mask(centroids, center_x, center_y, box_side)


def theta_field_to_angle_degrees(values: NDArray[np.float64]) -> NDArray[np.float64]:
	r"""Convert the raw ``theta`` scalar field into a director angle in degrees.

	Wraps into :math:`[0, 180)` degrees (``theta`` modulo :math:`\pi`), since the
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

	.. math::
		S = \left| \left\langle e^{2 i \theta} \right\rangle \right|
		  = \sqrt{\langle \cos 2\theta \rangle^2 + \langle \sin 2\theta \rangle^2}

	:math:`S=0` for a perfectly isotropic (uniform) angle distribution, :math:`S=1`
	for perfect single-direction alignment.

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
	``"fiber_orientation"``) is present at the same last step already loaded for
	``theta_degrees_last``, computes ``atan2(f0_y, f0_x) mod pi`` in degrees and
	returns the largest absolute discrepancy against ``theta_degrees_last`` (accounting
	for the mod-180 wraparound). A large value here would flag a real bug in
	``f0_from_theta`` or the FOI wiring, not just floating-point noise.

	Note: this cross-check always runs over the *whole* mesh (it ignores any ROI
	filtering applied to ``theta_degrees_last`` for the plot/order-parameter, so
	``theta_degrees_last`` must be the unfiltered, whole-mesh array when calling this).

	Args:
		xdmf_path (Path): The results ``.xdmf`` file already used for ``theta``.
		theta_degrees_last (NDArray[np.float64]): The last step's ``theta`` angles in
			degrees (from :func:`theta_field_to_angle_degrees`), same array length/order
			as the reconstructed vector field is expected to have.
		vector_field_name (str): The reconstructed-vector FOI's name.

	Returns:
		Optional[float]: The largest absolute per-entry discrepancy, in degrees, or
		``None`` if ``vector_field_name`` is not present at the last step.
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
		label=f"t = {t_first:.1f} s  (S = {s_first:.3f}, n = {len(angles_first_degrees)})",
		color="tab:blue",
	)
	ax.hist(
		angles_last_degrees,
		bins=bin_edges,
		alpha=0.5,
		density=True,
		label=f"t = {t_last:.1f} s  (S = {s_last:.3f}, n = {len(angles_last_degrees)})",
		color="tab:orange",
	)
	ax.set_xlabel("Fiber angle theta (degrees, mod 180)")
	ax.set_ylabel("Probability density")
	ax.set_title(title)
	ax.set_xlim(0.0, 180.0)
	ax.legend()
	fig.tight_layout()
	fig.savefig(str(output_path), dpi=150)
	plt.close(fig)


def main() -> None:
	"""CLI entry point: load, ROI-filter, plot, print a numeric summary, and cross-check f0(theta)."""
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
	parser.add_argument(
		"--whole-domain",
		action="store_true",
		help="Disable ROI filtering and use every cell in the mesh (old, pre-ROI behavior).",
	)
	parser.add_argument(
		"--box-side-um",
		type=float,
		default=_DEFAULT_BOX_SIDE_UM,
		help=f"ROI square's full side length, in micrometers (default: {_DEFAULT_BOX_SIDE_UM}, "
		"matching the reference paper's central patch).",
	)
	parser.add_argument(
		"--center-x-um",
		type=float,
		default=_DEFAULT_CENTER_X_UM,
		help="ROI square's center x-coordinate, in micrometers (default: "
		f"{_DEFAULT_CENTER_X_UM}, i.e. side_length_x + core_length_x/2 for the default geometry -- "
		"same point as UserInputs.core_top_center_point).",
	)
	parser.add_argument(
		"--center-y-um",
		type=float,
		default=_DEFAULT_CENTER_Y_UM,
		help=f"ROI square's center y-coordinate, in micrometers (default: {_DEFAULT_CENTER_Y_UM}, "
		"i.e. width_y/2 for the default geometry).",
	)
	args = parser.parse_args()

	xdmf_path = args.results_xdmf or _default_results_xdmf(args.stage)
	output_path = args.output or (
		_DEMO_DIR / f"fiber_orientation_theta_{args.stage}{'_whole' if args.whole_domain else '_roi'}.png"
	)

	t_first, values_first, t_last, values_last = load_first_and_last_step(xdmf_path, args.field_name)
	angles_first_full = theta_field_to_angle_degrees(values_first)
	angles_last_full = theta_field_to_angle_degrees(values_last)

	if args.whole_domain:
		angles_first, angles_last = angles_first_full, angles_last_full
		roi_note = "whole domain (no ROI filtering)"
	else:
		# Convert um -> m to match the results file's own (SI) length units.
		center_x_m = args.center_x_um * 1e-6
		center_y_m = args.center_y_um * 1e-6
		box_side_m = args.box_side_um * 1e-6
		roi_mask = load_first_and_last_step_roi_mask(xdmf_path, center_x_m, center_y_m, box_side_m)
		if roi_mask.shape[0] != angles_first_full.shape[0]:
			raise ValueError(
				f"ROI mask has {roi_mask.shape[0]} entries but the field has "
				f"{angles_first_full.shape[0]} -- mesh/field cell-count mismatch. Check that "
				f"{args.field_name!r} really is a DG0 (cell-centered) field, or pass --whole-domain."
			)
		if not roi_mask.any():
			raise ValueError(
				f"ROI square (center=({args.center_x_um}, {args.center_y_um}) um, "
				f"side={args.box_side_um} um) contains no cells -- check --center-x-um/"
				"--center-y-um/--box-side-um, or pass --whole-domain."
			)
		angles_first, angles_last = angles_first_full[roi_mask], angles_last_full[roi_mask]
		roi_note = (
			f"{args.box_side_um:.0f} um central square, centered at ({args.center_x_um:.1f}, {args.center_y_um:.1f}) um"
		)

	plot_orientation_comparison(
		t_first,
		angles_first,
		t_last,
		angles_last,
		output_path,
		title=f"Fiber orientation distribution -- theta case, Stage {args.stage.upper()}\n({roi_note})",
		bins=args.bins,
	)

	print(f"Read {xdmf_path}")
	print(f"ROI: {roi_note}")
	print(
		f"  t = {t_first:.1f} s: n = {len(angles_first)} / {len(angles_first_full)} cells, "
		f"S = {nematic_order_parameter(angles_first):.4f}"
	)
	print(
		f"  t = {t_last:.1f} s: n = {len(angles_last)} / {len(angles_last_full)} cells, "
		f"S = {nematic_order_parameter(angles_last):.4f}"
	)
	print(f"Saved {output_path}")

	if not args.skip_cross_check:
		# Always cross-checked over the whole mesh, since it validates the FOI wiring
		# itself, not the ROI's own statistics.
		max_discrepancy = cross_check_reconstructed_f0(xdmf_path, angles_last_full)
		if max_discrepancy is None:
			print("Cross-check skipped: no 'fiber_orientation' vector FOI found at the last step.")
		else:
			print(f"Cross-check vs. reconstructed f0(theta): max discrepancy = {max_discrepancy:.6f} degrees")


if __name__ == "__main__":
	main()
