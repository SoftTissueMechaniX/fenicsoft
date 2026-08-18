r"""File-based, MPI-safe handoff of a cut submesh and its fields.

This module exists to make the "Stage A to Stage B" mesh cut genuinely safe
under MPI, which :mod:`fenicsoft.io.mesh_transfer`'s in-memory
``dolfin.SubMesh``-based approach cannot guarantee: ``dolfin.SubMesh`` (dolfin
2019.2.0.dev0, legacy) is documented to have parent/child partition mismatches
under MPI domain decomposition, so anything built directly from it
(:func:`fenicsoft.io.extract_submesh_by_tags`,
:func:`fenicsoft.io.build_p1_gather_map`,
:func:`fenicsoft.io.build_dg0_gather_map`, ...) is only verified correct in
**serial**.

Rather than trying to make ``dolfin.SubMesh`` itself MPI-safe (fighting a
known limitation of a legacy dolfin feature), this module sidesteps the
question entirely with a different strategy:

1. Do the mesh cut (``dolfin.SubMesh`` extraction, facet/domain tag
   projection, and field transfer onto the submesh) **once, in serial, on
   rank 0 only** -- exactly the same "rank-0-only preprocessing, then
   ``comm.Barrier()``, then broadcast/reload" idiom this codebase's demos
   already use for GMSH mesh generation (see e.g.
   ``playground_biaxial.build_mesh``).
2. Write the resulting submesh, its domain/boundary tags, and any transferred
   fields to XDMF via :func:`write_submesh_to_xdmf` /
   :func:`write_function_checkpoint`.
3. Have **every** rank (including rank 0) then load that file fresh via
   :func:`fenicsoft.io.load_mesh_data` (the same loading path Stage A itself
   already uses, which goes through dolfin's ordinary, proven-parallel XDMF
   reader and partitions the mesh normally at load time) and
   :func:`read_function_checkpoint`.

``dolfin.SubMesh`` itself therefore never runs under MPI: only the final,
freshly-partitioned mesh does, via the same code path already trusted
elsewhere in this codebase. The actual (expensive) nonlinear solve is the
part that runs in parallel; the one-time mesh surgery stays serial.

.. warning::
    **Not yet verified against the actual devcontainer.** Unlike
    :mod:`fenicsoft.io.mesh_transfer` (whose unit tests have been run against
    the real dolfin 2019.2.0.dev0 build), this module's ``write_checkpoint``/
    ``read_checkpoint`` round-trip has only been written against documented
    dolfin XDMF I/O conventions and this codebase's own
    ``fenicsoft.io.mesh.load_mesh_data`` file-naming convention -- it has not
    yet been executed. Run this module's own unit tests
    (``tests/unit/io/test_mesh_checkpoint_unit.py``) first, in isolation,
    before wiring a demo's Stage A -> Stage B pipeline around it.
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
	r"""Write a (serial, in-memory) submesh and its tags to XDMF, rank-0-only.

	Writes exactly the file pair :func:`fenicsoft.io.load_mesh_data` expects
	(``<xdmf_base_path>_domain.xdmf`` carrying the mesh geometry plus the
	cell-valued tags under the label
	:data:`fenicsoft.io.mesh.PHYS_DATA_KEY`, and
	``<xdmf_base_path>_boundaries.xdmf`` carrying the facet-valued tags under
	the same label) so the reduced mesh can later be reloaded through the
	exact same, already-parallel-safe path Stage A itself uses -- no changes
	to :func:`fenicsoft.io.load_mesh_data` are needed.

	Must only be called by a single MPI rank (rank 0 by convention): this
	function does not itself perform any collective/MPI-aware operation, and
	``submesh`` (a ``dolfin.SubMesh``, or any serial in-memory ``dolfin.Mesh``)
	is assumed to already be a complete, non-distributed mesh. Callers must
	follow this with a ``comm.Barrier()`` before any rank attempts to read
	the files back (see the module docstring for the full rank-0-write,
	barrier, all-ranks-read pattern).

	Args:
	    submesh (dolfin.Mesh): The (serial) reduced mesh to persist, e.g. a
	        ``dolfin.SubMesh`` from :func:`fenicsoft.io.extract_submesh_by_tags`.
	    sub_domains_mf (dolfin.MeshFunction): Cell-valued domain tags on
	        ``submesh`` (e.g. from :func:`fenicsoft.io.extract_submesh_by_tags`).
	    sub_boundaries_mf (dolfin.MeshFunction): Facet-valued boundary tags on
	        ``submesh`` (e.g. from :func:`fenicsoft.io.project_facet_tags`).
	    xdmf_base_path (Path): The base path (no suffix) to write to; the
	        actual files are ``<xdmf_base_path>_domain.xdmf`` and
	        ``<xdmf_base_path>_boundaries.xdmf``, matching
	        :func:`fenicsoft.io.load_mesh_data`'s own naming convention.

	Returns:
	    Path: ``xdmf_base_path``, unchanged -- returned for convenience so it
	    can be passed directly to :func:`fenicsoft.io.load_mesh_data`.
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
	"""Write a Function's exact DOF vector to XDMF via dolfin's checkpoint API.

	Uses ``dolfin.XDMFFile.write_checkpoint`` (not the plain, visualization-
	oriented ``XDMFFile.write``, which some dolfin builds only save at
	reduced/interpolated fidelity): checkpoint I/O is dolfin's documented
	mechanism for an exact, restart-quality round-trip of a Function's
	values, matched here with :func:`read_function_checkpoint`.

	Args:
	    function (dolfin.Function): The field to persist (e.g. the
	        interpolated displacement or fiber-orientation field on the
	        submesh, before it is discarded at the end of the rank-0-only
	        cut step).
	    xdmf_path (Path): Output file path (a dedicated file per field --
	        unlike :func:`write_submesh_to_xdmf`, checkpoint files are not
	        meant to be shared between different fields).
	    name (str): The name tag embedded in the file; :func:`read_function_checkpoint`
	        must be called with the same ``name`` to retrieve it.
	"""
	function.rename(name, name)
	with dolfin.XDMFFile(str(xdmf_path)) as xdmf:
		xdmf.write_checkpoint(function, name, 0.0, dolfin.XDMFFile.Encoding.HDF5, append=False)


def read_function_checkpoint(function: dolfin.Function, xdmf_path: Path, name: str) -> None:
	"""Read a Function's exact DOF vector back from an XDMF checkpoint file.

	Args:
	    function (dolfin.Function): A Function already built on the target
	        ``FunctionSpace`` (on the freshly reloaded mesh); its vector is
	        overwritten in place.
	    xdmf_path (Path): The file written by :func:`write_function_checkpoint`.
	    name (str): The same name passed to :func:`write_function_checkpoint`.
	"""
	with dolfin.XDMFFile(str(xdmf_path)) as xdmf:
		xdmf.read_checkpoint(function, name, 0)
