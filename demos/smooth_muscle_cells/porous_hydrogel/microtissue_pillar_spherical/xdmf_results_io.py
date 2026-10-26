r"""Dolfin-free XDMF/HDF5 results-time-series reader + ROI-mask utilities.

This porous demo package's own copy of the monophasic sibling's
``xdmf_results_io.py`` (deliberately duplicated, not imported, per this package's
own standalone design -- see playground_biaxial_porous_spherical.py's own module
docstring): both this package's own ``post_processing_porous_spherical.py``
analyses (phi_c/p_l ROI stats, and 3D nematic order for theta/phi) depend on this
single shared module instead of duplicating file-format handling a second time
within that script. Nothing here is specific to the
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

# Default ROI, matching playground_biaxial_porous_spherical.UserInputs's own geometry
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
		project_prefix, stem_name = "outputs_biaxial_porous_spherical", "microtissue_biaxial_porous_spherical"
	elif stage == "b":
		project_prefix, stem_name = (
			"outputs_uniaxial_release_porous_spherical",
			"microtissue_uniaxial_release_porous_spherical",
		)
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


def load_vertex_coordinates(xdmf_path: Path, grid: ET.Element) -> NDArray[np.float64]:
	"""Read a ``Grid``'s own vertex (``Geometry``) coordinates directly, with no cell averaging.

	:func:`load_cell_centroids` (one row per *cell*, averaged from that cell's own
	vertices) is the right spatial key for a DG0 field: ``dolfin.XDMFFile`` writes a
	DG0 ``Attribute`` ``Center="Cell"``, i.e. one value per cell, in ``Topology`` order.
	A CG1 field is written the other way -- ``Center="Node"``, one value per mesh
	*vertex*, in ``Geometry`` order -- so masking a CG1 field (this porous demo's
	``cell_fraction``/``liquid_pressure``, both CG per
	:class:`playground_biaxial_porous_spherical.UserInputs`) needs the raw vertex
	coordinates themselves, not cell centroids: using :func:`load_cell_centroids`'s
	``(n_cells, 3)`` mask against a ``(n_vertices,)`` CG field array is a shape
	mismatch (``n_cells != n_vertices`` in general), not merely a less-accurate mask.

	Args:
	    xdmf_path (Path): The results ``.xdmf`` file.
	    grid (ET.Element): Any one time step's ``<Grid>`` element (the mesh is
	        assumed static across the whole time series, i.e. no remeshing/AMR).

	Returns:
	    NDArray[np.float64]: Shape ``(n_vertices, 3)``, each row one mesh vertex's
	    ``(x, y, z)`` coordinate, in ``Geometry`` order.

	Raises:
	    ValueError: If this ``Grid`` has no ``Geometry`` element.
	"""
	geometry_ref = _find_element_dataset(grid, "Geometry")
	if geometry_ref is None:
		raise ValueError(
			"No <Geometry> found in this Grid -- cannot compute vertex coordinates for "
			"ROI filtering. Pass --whole-domain to skip spatial filtering."
		)
	return _read_field_at_step(xdmf_path, *geometry_ref)


def central_square_roi_mask(
	points: NDArray[np.float64],
	center_x: float,
	center_y: float,
	box_side: float,
) -> NDArray[np.bool_]:
	"""Boolean mask selecting points falling in an axis-aligned (x, y) square.

	Filters only on the in-plane (x, y) footprint, ignoring z (the gel's thickness):
	the ROI is meant to exclude pillar/clamp edge effects in-plane, the same way the
	reference paper restricts its own fiber-orientation statistics to a small central
	patch, not to select a sub-slab of the gel's thickness.

	Purely geometric: works identically whether ``points`` are per-cell centroids
	(:func:`load_cell_centroids`, for masking a DG0 field) or raw per-vertex
	coordinates (:func:`load_vertex_coordinates`, for masking a CG1 field) -- the
	returned mask's shape and ordering simply follow whichever ``points`` array
	was passed in.

	Args:
		points (NDArray[np.float64]): Shape ``(n_points, 3)``, either cell
			centroids (:func:`load_cell_centroids`) or vertex coordinates
			(:func:`load_vertex_coordinates`).
		center_x (float): ROI square's center x-coordinate, in the same length units
			as ``points`` (meters, if read straight from the results file).
		center_y (float): ROI square's center y-coordinate, same units.
		box_side (float): ROI square's full side length, same units.

	Returns:
		NDArray[bool]: Shape ``(n_points,)``, ``True`` for points kept.
	"""
	half_side = box_side / 2.0
	dx = np.abs(points[:, 0] - center_x)
	dy = np.abs(points[:, 1] - center_y)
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


def load_first_and_last_step_roi_mask_by_node(
	xdmf_path: Path,
	center_x: float,
	center_y: float,
	box_side: float,
) -> NDArray[np.bool_]:
	"""Compute the ROI mask once, from the first step's own mesh -- the CG1 (``Center="Node"``) analogue.

	Mirrors :func:`load_first_and_last_step_roi_mask`, but builds the mask from raw
	vertex coordinates (:func:`load_vertex_coordinates`) instead of cell centroids
	(:func:`load_cell_centroids`), so its shape matches a CG1 field's own per-vertex
	dof array (this porous demo's ``cell_fraction``/``liquid_pressure``) rather than a
	DG0 field's per-cell one. Using :func:`load_first_and_last_step_roi_mask` against
	either of those two fields raises ``IndexError: boolean index did not match indexed
	array`` the first time it actually runs, since a CG1 field's array length is the
	mesh's vertex count, not its (generally much larger) cell count.

	Args:
	    xdmf_path (Path): The results ``.xdmf`` file.
	    center_x (float): ROI square's center x-coordinate (meters).
	    center_y (float): ROI square's center y-coordinate (meters).
	    box_side (float): ROI square's full side length (meters).

	Returns:
	    NDArray[bool]: Shape ``(n_vertices,)``, ``True`` for vertices kept, in the
	    same order as every CG1 field's own dof array (e.g. ``cell_fraction``).
	"""
	steps = _iter_time_step_grids(xdmf_path)
	_, grid_first = steps[0]
	coordinates = load_vertex_coordinates(xdmf_path, grid_first)
	return central_square_roi_mask(coordinates, center_x, center_y, box_side)
