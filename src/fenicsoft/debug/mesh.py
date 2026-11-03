r"""Mesh checks: MPI-global tag consistency, volume-weighted element size, radius-ratio quality."""

from pathlib import Path
from typing import Sequence, Tuple, Union

import dolfin
import numpy
from dolfin import File, MeshFunction, MeshQuality

from ..mesh_geometries import Marker


def tagging_sanity_check(
	domains_mf: dolfin.MeshFunction,
	boundaries_mf: dolfin.MeshFunction,
	markers: Sequence[Marker],
) -> None:
	r"""Check that the domain and boundary tags found on all MPI ranks are exactly ``markers``.

	Collective MPI operation: call it on every rank (``allgather``). Tags :math:`\geq 9999` are ignored
	(uninitialized ``MeshFunction`` values).

	Args:
	    domains_mf: Cell markers.
	    boundaries_mf: Facet markers.
	    markers: Expected tags.

	Raises:
	    RuntimeError: Through ``dolfin.error``, if an expected tag is missing or an unexpected tag is found.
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
	r"""Volume-weighted mean and standard deviation of the cell diameter :math:`h` (2D or 3D).

	.. math::
		\bar{h}_v = \frac{\sum_i h_i V_i}{\sum_i V_i}, \qquad
		\sigma_v = \sqrt{\frac{\sum_i (h_i - \bar{h}_v)^2 V_i}{\sum_i V_i}}

	Collective MPI operation: call it on every rank. The cell count and the integrals are global, so every rank
	returns the same values (a rank without local cells still takes part in the assemblies).

	Args:
	    mesh_obj: Mesh.

	Returns:
	    ``(mean_h, std_h)``; ``(0, 0)`` for a zero-volume mesh, ``(nan, nan)`` for an empty one.
	"""
	comm = mesh_obj.mpi_comm()
	if dolfin.MPI.sum(comm, float(mesh_obj.num_cells())) == 0:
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
	r"""Minimum cell radius ratio; warn and export bad cells below ``threshold``.

	Radius ratio from ``MeshQuality.radius_ratios``: :math:`q = d\, r_{in} / r_{out}` (1: regular simplex, ~0: sliver,
	which makes the assembly or Newton fail). If :math:`\min q <` ``threshold``, cells with :math:`q < 10\,`
	``threshold`` are written to ``output_dir/bad_elements.pvd`` for Paraview.

	Collective MPI operation: call it on every rank. Min, max and mean are reduced over all ranks, so every rank
	takes the same branch and the (collective) ``.pvd`` write involves all of them; the summary is printed on
	rank 0 only.

	Args:
	    mesh: Mesh.
	    threshold: Quality warning limit. Defaults to ``1e-4``.
	    output_dir: Folder of ``bad_elements.pvd``.

	Returns:
	    Global minimum radius ratio (same on every rank).
	"""
	# Compute the radius ratio: R_in / R_out (normalized by dimension)
	# FEniCS provides this directly via MeshQuality
	quality_mf = MeshQuality.radius_ratios(mesh)
	q_array: numpy.ndarray = quality_mf.array()  # type: ignore

	# Local reductions (a rank may own no cell), then global ones: every rank gets the same values
	comm = mesh.mpi_comm()
	is_root = dolfin.MPI.rank(comm) == 0
	min_q = float(dolfin.MPI.min(comm, float(q_array.min()) if q_array.size > 0 else numpy.inf))
	max_q = float(dolfin.MPI.max(comm, float(q_array.max()) if q_array.size > 0 else -numpy.inf))
	n_cells = dolfin.MPI.sum(comm, float(q_array.size))
	mean_q = float(dolfin.MPI.sum(comm, float(q_array.sum())) / n_cells) if n_cells > 0 else float("nan")

	if is_root:
		print("-" * 30)
		print("Mesh Quality (Radius Ratio):")
		print(f"  Min:  {min_q:.2e}")
		print(f"  Max:  {max_q:.4f}")
		print(f"  Mean: {mean_q:.4f}")
		print("-" * 30)

	if min_q < threshold:
		if is_root:
			print(f"WARNING: Poor mesh quality detected (min < {threshold:.1e}).")
			print("The matrix assembly is likely to explode due to near-zero volumes.")

		# Tag elements below 10 * threshold (not threshold) for visualization in Paraview
		bad_elements = MeshFunction("size_t", mesh, mesh.topology().dim(), 0)

		# Exported cells: q < 10 * threshold (a margin above the warning limit), to see their distribution
		bad_elements.array()[q_array < 10 * threshold] = 1

		out_path = Path(output_dir)
		out_path.mkdir(parents=True, exist_ok=True)

		# Collective write: reached by every rank (global min_q)
		pvd_file = File(str(out_path / "bad_elements.pvd"))
		pvd_file << bad_elements  # type: ignore
		if is_root:
			print(f"Bad elements exported to {out_path / 'bad_elements.pvd'}")

	return min_q
