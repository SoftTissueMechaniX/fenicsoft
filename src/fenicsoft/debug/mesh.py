"""Provide utility functions for mesh validation and discretization statistics.

This module includes tools to verify the consistency of FEniCS MeshFunctions
across MPI ranks and calculate volume-weighted cell size statistics.
"""

from pathlib import Path
from typing import Sequence, Tuple, Union

import dolfin
import numpy
import numpy as np
from dolfin import File, MeshFunction, MeshQuality

from ..mesh_geometries import Marker


def tagging_sanity_check(
	domains_mf: dolfin.MeshFunction,
	boundaries_mf: dolfin.MeshFunction,
	markers: Sequence[Marker],
) -> None:
	"""Perform a global consistency check between mesh tags and expected markers.

	Aggregate unique integer tags from domain and boundary MeshFunctions across
	all MPI ranks and compare them against the provided `markers`.

	Note:
	    - This is a **collective MPI operation**. It must be called by all
	        ranks in the communicator to avoid a deadlock.
	    - Tags > 9999 are ignored (assumed to be uninitialized FEniCS default values).

	Args:
		domains_mf: MeshFunction defining cell/volume markers (topological dim N).
		boundaries_mf: MeshFunction defining facet/boundary markers (dim N-1).
		markers: A sequence or set of integer tags expected to be present.

	Raises:
		ValueError: If expected tags are missing or if the mesh contains unrecognized/unmapped tags.

	"""
	# Collect Local Tags (found on this processor)
	local_domain_tags = set(domains_mf.array())
	local_boundary_tags = set(boundaries_mf.array())
	local_all_tags = local_domain_tags.union(local_boundary_tags)

	# Gather Tags from All Processors
	# 'comm.allgather' sends the local set from every rank to every other rank
	comm = dolfin.MPI.comm_world
	gathered_tag_sets = comm.allgather(local_all_tags)

	# Unite into a Global Set
	# This combines the sets: e.g., [{1,2}, {2,3}] -> {1, 2, 3}
	global_found_tags = set().union(*gathered_tag_sets)

	# Filter out FEniCS default initialization values (often size_t max).
	real_found_tags = {t for t in global_found_tags if t < 9999}
	expected_tags = set(markers)

	missing_tags = expected_tags - real_found_tags
	unexpected_tags = real_found_tags - expected_tags

	# Log info only on Rank 0 to avoid clutter
	if dolfin.MPI.rank(comm) == 0:  # pragma: no cover
		dolfin.info(f"Tags found in mesh (Global): {sorted(list(real_found_tags))}")
		dolfin.info(f"Tags expected from markers:  {sorted(list(expected_tags))}")

	errors = []
	if missing_tags:
		errors.append(f"Missing expected tags (Global): {missing_tags}")

	if unexpected_tags:
		errors.append(f"Found unexpected/undefined tags in mesh: {unexpected_tags}")

	if len(errors) != 0:
		error_msg = "Tagging Inconsistency Detected:\n" + "\n".join(errors)
		dolfin.error(error_msg)

	# Only print success on master
	if dolfin.MPI.rank(comm) == 0:  # pragma: no cover
		dolfin.info("Tagging sanity check passed.")


def get_mesh_object_size_stats(mesh_obj: dolfin.Mesh) -> Tuple[float, float]:
	r"""Calculate the volume-weighted mean and standard deviation of element size (h).

	Provide a discretization metric that weights larger cells more heavily,
	offering a more physically representative measure than a simple arithmetic
	mean. This supports both 2D and 3D meshes via FEniCS UFL.

	The volume-weighted mean is defined as:

	.. math::
		\bar{h}_v = \frac{\sum h_i V_i}{\sum V_i}

	The volume-weighted standard deviation is defined as:

	.. math::
		\sigma_v = \sqrt{\frac{\sum (h_i - \bar{h}_v)^2 V_i}{\sum V_i}}

	Args:
	    mesh_obj: The FEniCS/DOLFIN Mesh object.

	Returns:
	    A tuple containing:
	        - `mean_h`: The volume-weighted average cell diameter.
	        - `std_h`: The volume-weighted standard deviation.

	Note:
	    Both values are 0.0 if the total mesh volume is zero. Nan if the mesh is empty.

	Example:
	    >>> mesh = dolfin.UnitSquareMesh(10, 10)
	    >>> stats = get_element_size_stats_legacy(mesh)
	    >>> print(f"Mean size: {stats['mean_h']:.4f}")

	"""
	if mesh_obj.num_cells() == 0:
		return float("nan"), float("nan")
	h = dolfin.CellDiameter(mesh_obj)
	dx = dolfin.Measure("dx", domain=mesh_obj)

	total_vol = dolfin.assemble(dolfin.Constant(1.0) * dx)

	if total_vol < numpy.finfo(float).eps:
		return 0.0, 0.0

	mean_h = dolfin.assemble(h * dx) / total_vol

	mu_c = dolfin.Constant(mean_h)
	variance_h = dolfin.assemble((h - mu_c) ** 2 * dx) / total_vol

	variance_h = max(0.0, variance_h)

	dolfin.info("-" * 30)
	dolfin.info("Mesh Statistics:")
	dolfin.info(f"Mean Element Size:   {mean_h:.4e}")
	dolfin.info(f"Std Dev Size:        {numpy.sqrt(variance_h):.4e}")
	dolfin.info("-" * 30)

	return mean_h, numpy.sqrt(variance_h)


def check_mesh_quality(
	mesh: dolfin.Mesh,
	threshold: float = 1e-4,
	output_dir: Union[str, Path] = "outputs/mesh",
) -> float:
	"""Check the geometric quality of the mesh and export bad elements.

	This function calculates the radius ratio (inscribed radius / circumscribed radius)
	for all cells. A ratio of 1.0 represents a perfect tetrahedron,
	while a ratio near 0.0 indicates a degenerate "sliver" element.
	Low quality elements often cause the assembly matrix to explode or the
	Newton solver to fail.

	The normalization follows the FEniCS convention:

	- 2D: q = 2 * (inscribed_radius / circumscribed_radius)
	- 3D: q = 3 * (inscribed_radius / circumscribed_radius)

	If the minimum quality is below `threshold`, the function logs a warning
	and exports a 'bad_elements.pvd' file to `output_dir` for visual inspection.

	Args:
	    mesh (Mesh): The FEniCS mesh object to analyze.
	    threshold (float): The quality limit below which a warning is
	        triggered. Defaults to 1e-4.
	    output_dir (Union[str, Path]): Directory where the 'bad_elements.pvd'
	        file will be saved. Defaults to "outputs/mesh".

	Returns:
	    float: The minimum radius ratio found in the mesh.

	Example:
	    >>> min_q = check_mesh_quality(mesh)
	    >>> if min_q < 1e-7:
	    >>>     raise ValueError("Matrix assembly will fail due to slivers.")
	"""
	# Compute the radius ratio: R_in / R_out (normalized by dimension)
	# FEniCS provides this directly via MeshQuality
	quality_mf = MeshQuality.radius_ratios(mesh)
	q_array: np.ndarray = quality_mf.array()  # type: ignore

	min_q: float = float(q_array.min())
	max_q: float = float(q_array.max())
	mean_q: float = float(q_array.mean())

	print("-" * 30)
	print("Mesh Quality (Radius Ratio):")
	print(f"  Min:  {min_q:.2e}")
	print(f"  Max:  {max_q:.4f}")
	print(f"  Mean: {mean_q:.4f}")
	print("-" * 30)

	if min_q < threshold:
		print(f"WARNING: Poor mesh quality detected (min < {threshold:.1e}).")
		print("The matrix assembly is likely to explode due to near-zero volumes.")

		# Tag elements below the threshold for visualization in Paraview
		bad_elements = MeshFunction("size_t", mesh, mesh.topology().dim(), 0)

		# Use a slightly more generous threshold for visualization (1e-3)
		# to see the distribution of elements near the fragment interface
		bad_elements.array()[q_array < 10 * threshold] = 1

		out_path = Path(output_dir)
		out_path.mkdir(parents=True, exist_ok=True)

		pvd_file = File(str(out_path / "bad_elements.pvd"))
		pvd_file << bad_elements  # type: ignore
		print(f"Bad elements exported to {out_path / 'bad_elements.pvd'}")

	return min_q
