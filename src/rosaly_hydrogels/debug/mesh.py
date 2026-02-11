"""Provide utility functions for mesh validation and discretization statistics.

This module includes tools to verify the consistency of FEniCS MeshFunctions
across MPI ranks and calculate volume-weighted cell size statistics.
"""

from typing import Sequence, Tuple

import dolfin
import numpy

from rosaly_hydrogels.mesh_geometries import Marker


def tagging_sanity_check(
	domains_mf: dolfin.MeshFunction,
	boundaries_mf: dolfin.MeshFunction,
	markers: Sequence[Marker],
) -> None:
	"""Perform a global consistency check between mesh tags and expected markers.

	Aggregate unique integer tags from domain and boundary MeshFunctions across
	all MPI ranks and compare them against the provided `markers`.

	Note:
	----
	    - This is a **collective MPI operation**. It must be called by all
	        ranks in the communicator to avoid a deadlock.
	    - Tags > 9999 are ignored (assumed to be uninitialized FEniCS default values).

	Args:
	----
		domains_mf: MeshFunction defining cell/volume markers (topological dim N).
		boundaries_mf: MeshFunction defining facet/boundary markers (dim N-1).
		markers: A sequence or set of integer tags expected to be present.

	Raises:
	------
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


def get_mesh_object_size_stats(mesh_obj: dolfin.Mesh) -> Tuple[float, float]:
	r"""Calculate the volume-weighted mean and standard deviation of element size (h).

	Provide a discretization metric that weights larger cells more heavily,
	offering a more physically representative measure than a simple arithmetic
	mean. This supports both 2D and 3D meshes via FEniCS UFL.

	The volume-weighted mean is defined as:
	$$ \bar{h}_v = \frac{\sum h_i V_i}{\sum V_i} $$
	The volume-weighted standard deviation is defined as:
	$$ \sigma_v = \sqrt{\frac{\sum (h_i - \bar{h}_v)^2 V_i}{\sum V_i}} $$

	Args:
	----
	    mesh_obj: The FEniCS/DOLFIN Mesh object.

	Returns:
	-------
	    A dictionary containing:
	        - 'mean_h': The volume-weighted average cell diameter.
	        - 'std_h': The volume-weighted standard deviation.
	        Both values are 0.0 if the total mesh volume is zero.

	Example:
	-------
	    >>> mesh = dolfin.UnitSquareMesh(10, 10)
	    >>> stats = get_element_size_stats_legacy(mesh)
	    >>> print(f"Mean size: {stats['mean_h']:.4f}")

	"""
	h = dolfin.CellDiameter(mesh_obj)
	dx = dolfin.Measure("dx", domain=mesh_obj)

	# 1. Total Volume (MPI: assemble performs global reduction automatically)
	total_vol = dolfin.assemble(dolfin.Constant(1.0) * dx)

	if total_vol < numpy.finfo(float).eps:
		return 0.0, 0.0

	# 2. Weighted Mean
	mean_h = dolfin.assemble(h * dx) / total_vol

	# 3. Weighted Variance
	# Optimization: Wrap mean_h in Constant to prevent JIT recompilation loops
	mu_c = dolfin.Constant(mean_h)
	variance_h = dolfin.assemble((h - mu_c) ** 2 * dx) / total_vol

	# Clamp to zero to handle negative floating point noise
	variance_h = max(0.0, variance_h)

	dolfin.info("-" * 30)
	dolfin.info("Mesh Statistics:")
	dolfin.info(f"Mean Element Size:   {mean_h:.4e}")
	dolfin.info(f"Std Dev Size:        {numpy.sqrt(variance_h):.4e}")
	dolfin.info("-" * 30)

	return mean_h, numpy.sqrt(variance_h)
