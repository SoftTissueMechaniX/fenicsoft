from typing import Sequence, Tuple

import dolfin
import fenics
import numpy

from rosaly_hydrogels.mesh_geometries import Marker


def tagging_sanity_check(
	domains_mf: dolfin.MeshFunction,
	boundaries_mf: dolfin.MeshFunction,
	markers: Sequence[Marker],
) -> None:
	"""
	Validates that tags in domain and boundary MeshFunctions match the expected markers.

	This function aggregates unique integer tags found in the provided MeshFunctions
	and compares them against the values in the 'markers' dictionary.

	It ignores large initialization values (assumed > 9999) often used by FEniCS
	to denote unmarked entities.

	(MPI Compatible: Aggregates tags from all processors before checking)

	Args:
		domains_mf (dolfin.MeshFunction): The cell/volume markers (dim N).
		boundaries_mf (dolfin.MeshFunction): The facet/boundary markers (dim N-1).
		markers (dict): A dictionary of {name: int_tag} expected in the simulation.

	Raises:
		ValueError: If there are missing expected tags or unexpected found tags.
	"""

	# 1. Collect Local Tags (found on this processor)
	local_domain_tags = set(domains_mf.array())
	local_boundary_tags = set(boundaries_mf.array())
	local_all_tags = local_domain_tags.union(local_boundary_tags)

	# 2. Gather Tags from All Processors
	# 'comm.allgather' sends the local set from every rank to every other rank
	comm = dolfin.MPI.comm_world
	gathered_tag_sets = comm.allgather(local_all_tags)

	# 3. Unite into a Global Set
	# This combines the sets: e.g., [{1,2}, {2,3}] -> {1, 2, 3}
	global_found_tags = set().union(*gathered_tag_sets)

	# 4. Standard Filtering and Validation
	# Filter out FEniCS default initialization values (often size_t max).
	real_found_tags = {t for t in global_found_tags if t < 9999}
	expected_tags = set(markers)

	missing_tags = expected_tags - real_found_tags
	unexpected_tags = real_found_tags - expected_tags

	# Log info only on Rank 0 to avoid clutter
	if dolfin.MPI.rank(comm) == 0:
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
		raise ValueError(error_msg)

	# Only print success on master
	if dolfin.MPI.rank(comm) == 0:
		dolfin.info("Tagging sanity check passed.")


def get_mesh_object_size_stats(mesh_obj: fenics.Mesh) -> Tuple[float, float]:
	"""
	Calculates the volume-weighted mean and standard deviation of the element size parameter (h).

	This metric weights larger cells more heavily, providing a better representation
	of the physical domain's discretization than a simple arithmetic mean.

	Works for both 2D (Triangles) and 3D (Tetrahedra) automatically via FEniCS UFL.

	Args:
		mesh_obj (fenics.Mesh): The legacy FEniCS/DOLFIN mesh object.

	Returns:
		Tuple[float, float]:
			1. The volume-weighted average cell diameter.
			2. The volume-weighted standard deviation.
			Returns zeros if the mesh volume is effectively zero.

	Example:
		>>> mesh = fenics.UnitSquareMesh(10, 10)
		>>> stats = get_element_size_stats_legacy(mesh)
		>>> dolfin.info(f"Mean size: {stats['mean_h']:.4f}")
	"""

	h = fenics.CellDiameter(mesh_obj)
	dx = fenics.Measure("dx", domain=mesh_obj)

	# 1. Total Volume (MPI: assemble performs global reduction automatically)
	total_vol = fenics.assemble(fenics.Constant(1.0) * dx)

	if total_vol < numpy.finfo(float).eps:
		return 0.0, 0.0

	# 2. Weighted Mean
	mean_h = fenics.assemble(h * dx) / total_vol

	# 3. Weighted Variance
	# Optimization: Wrap mean_h in Constant to prevent JIT recompilation loops
	mu_c = fenics.Constant(mean_h)
	variance_h = fenics.assemble((h - mu_c) ** 2 * dx) / total_vol

	# Clamp to zero to handle negative floating point noise
	variance_h = max(0.0, variance_h)

	return mean_h, numpy.sqrt(variance_h)
