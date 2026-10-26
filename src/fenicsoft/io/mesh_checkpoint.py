r"""MPI-safe handoff of a cut submesh and its fields through XDMF files.

``dolfin.SubMesh`` (dolfin 2019.2.0.dev0) has parent/child partition mismatches under MPI, so the
:mod:`fenicsoft.mesh.transfer` tools are serial-only. Pattern:

1. Rank 0 only: cut the mesh, project tags, transfer fields (serial).
2. Rank 0 writes them with :func:`write_submesh_to_xdmf` / :func:`write_function_checkpoint`; then ``comm.Barrier()``.
3. All ranks reload with :func:`fenicsoft.io.load_mesh_data` / :func:`read_function_checkpoint` (ordinary parallel
   XDMF reading, the mesh is partitioned at load).
"""

from pathlib import Path

import dolfin

from .mesh import PHYS_DATA_KEY


def write_submesh_to_xdmf(
	submesh: dolfin.Mesh,
	sub_domains_mf: dolfin.MeshFunction,
	sub_boundaries_mf: dolfin.MeshFunction,
	xdmf_base_path: Path,
) -> Path:
	r"""Write a serial submesh and its tags as ``<base>_domain.xdmf`` / ``<base>_boundaries.xdmf``.

	Same files and label (``PHYS_DATA_KEY``, the tags are renamed to it) as read by
	:func:`fenicsoft.io.load_mesh_data`. Call on one rank only (no collective operation), then ``comm.Barrier()``
	before reading back (module docstring).

	Args:
	    submesh: Complete, non-distributed mesh (e.g. from :func:`fenicsoft.mesh.extract_submesh_by_tags`).
	    sub_domains_mf: Cell tags on ``submesh``.
	    sub_boundaries_mf: Facet tags on ``submesh`` (e.g. from :func:`fenicsoft.mesh.project_facet_tags`).
	    xdmf_base_path: Base path, without suffix.

	Returns:
	    ``xdmf_base_path``, to pass to :func:`fenicsoft.io.load_mesh_data`.
	"""
	domain_path = Path(f"{xdmf_base_path}_domain.xdmf")
	boundary_path = Path(f"{xdmf_base_path}_boundaries.xdmf")

	# Renamed to the same label load_mesh_data looks for (PHYS_DATA_KEY,
	# "gmsh:physical"): dolfin's XDMFFile writes a MeshFunction under its own
	# ``.name()``, so the reader's requested label must match this name.
	sub_domains_mf.rename(PHYS_DATA_KEY, PHYS_DATA_KEY)
	sub_boundaries_mf.rename(PHYS_DATA_KEY, PHYS_DATA_KEY)

	with dolfin.XDMFFile(str(domain_path)) as xdmf:
		xdmf.write(submesh)
		xdmf.write(sub_domains_mf)

	with dolfin.XDMFFile(str(boundary_path)) as xdmf:
		xdmf.write(sub_boundaries_mf)

	return xdmf_base_path


def write_function_checkpoint(function: dolfin.Function, xdmf_path: Path, name: str) -> None:
	r"""Write a Function's DOF vector with ``XDMFFile.write_checkpoint`` (exact round trip).

	Plain ``XDMFFile.write`` is for visualization and may not be read back exactly. The function is renamed ``name``.

	Args:
	    function: Field to save.
	    xdmf_path: Output file, one per field.
	    name: Name tag, to pass again to :func:`read_function_checkpoint`.
	"""
	function.rename(name, name)
	with dolfin.XDMFFile(str(xdmf_path)) as xdmf:
		xdmf.write_checkpoint(function, name, 0.0, dolfin.XDMFFile.Encoding.HDF5, append=False)


def read_function_checkpoint(function: dolfin.Function, xdmf_path: Path, name: str) -> None:
	r"""Read a Function's DOF vector from a file of :func:`write_function_checkpoint` (in place).

	Args:
	    function: Function on the target space (reloaded mesh), overwritten.
	    xdmf_path: Checkpoint file.
	    name: Name tag used at writing.
	"""
	with dolfin.XDMFFile(str(xdmf_path)) as xdmf:
		xdmf.read_checkpoint(function, name, 0)
