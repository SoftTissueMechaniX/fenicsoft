r"""Dolfin-free XDMF/HDF5 results-time-series reader + ROI-mask utilities.

Factored out of ``plot_fiber_orientation_theta.py`` so that it and
``post_processing_spherical.py`` can both depend on this single shared module
instead of one script importing the other. Nothing here is specific to the
``theta``/``phi`` fiber-orientation demo: this module only knows how to walk a
``dolfin.XDMFFile``-written time series, pull named ``Attribute``/``Topology``/
``Geometry`` datasets out of the sibling HDF5 file, and build an axis-aligned
(x, y) square ROI mask from cell centroids. No ``dolfin``/UFL import at all, so
any script importing this module stays runnable with no FEniCS install.
"""

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Optional, Tuple

import h5py
import numpy as np
from numpy.typing import NDArray

# Default ROI, matching playground_biaxial_theta.UserInputs's own geometry
# (side_length_x=250e-6, core_length_x=375e-6, width_y=875e-6 m), i.e. the
# same (x, y) point as UserInputs.core_top_center_point. Kept as module
# constants (rather than importing the dolfin-dependent module) so callers
# stay runnable with no dolfin install.
DEFAULT_CENTER_X_UM: float = 437.5
DEFAULT_CENTER_Y_UM: float = 437.5
DEFAULT_BOX_SIDE_UM: float = 130.0


def default_results_xdmf(demo_dir: Path, stage: str) -> Path:
	"""Compute the default results-XDMF path for a theta/phi Stage A or Stage B.

	Uses each variant's own ``project_prefix``/``stem_name`` defaults instead of
	importing the modules directly, so callers stay runnable with no ``dolfin``
	install.

	Args:
		demo_dir (Path): Directory the results subfolders live under (typically
			the calling script's own directory).
		stage (str): ``"a"`` for the Stage A results, or ``"b"`` for the Stage B
			(uniaxial release) results.

	Returns:
		Path: The default results-XDMF path for that stage, relative to ``demo_dir``.

	Raises:
		ValueError: If ``stage`` is neither ``"a"`` nor ``"b"``.
	"""
	if stage == "a":
		project_prefix, stem_name = "outputs_biaxial_spherical", "microtissue_biaxial_spherical"
	elif stage == "b":
		project_prefix, stem_name = "outputs_uniaxial_release_spherical", "microtissue_uniaxial_release_spherical"
	else:
		raise ValueError(f"stage must be 'a' or 'b', got {stage!r}.")
	return demo_dir / project_prefix / "results" / f"{stem_name}.xdmf"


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
			f"Results XDMF not found: {xdmf_path}. Run the simulation first "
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
		NDArray[bool]: Shape ``(n_cells,)``, ``True`` for cells kept.
	"""
	half_side = box_side / 2.0
	dx = np.abs(centroids[:, 0] - center_x)
	dy = np.abs(centroids[:, 1] - center_y)
	return (dx <= half_side) & (dy <= half_side)


def load_first_and_last_step(xdmf_path: Path, field_name: str) -> Tuple[float, NDArray, float, NDArray]:  # type: ignore
	"""Load a named field's array at the first and last time steps in a results file.

	Args:
		xdmf_path (Path): The results ``.xdmf`` file.
		field_name (str): The FOI/subsol name to extract (e.g. ``"fiber_angle_theta"``).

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
		NDArray[bool]: Shape ``(n_cells,)``, ``True`` for cells kept, in the same
		cell order as every DG0 field's own dof array (e.g. ``theta``).
	"""
	steps = _iter_time_step_grids(xdmf_path)
	_, grid_first = steps[0]
	centroids = load_cell_centroids(xdmf_path, grid_first)
	return central_square_roi_mask(centroids, center_x, center_y, box_side)
