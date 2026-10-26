r"""Serial-only mesh cut: Stage A's full mesh -> Stage B's CORE-only submesh.

This script is the middle stage of the spherical two-angle microtissue pipeline:

1. ``playground_biaxial_spherical.py`` (run under ``mpirun``, any rank count) --
   Stage A: solves the biaxially-clamped (BMT) problem on the full 3-patch
   mesh, then checkpoints the converged displacement :math:`\mathbf{u}_s`
   and scalar fiber angles :math:`\theta` and :math:`\phi` to XDMF.
2. **This script** (run as plain ``python cut_to_core_spherical.py`` -- **never**
   under ``mpirun``) -- reloads Stage A's mesh and checkpointed fields,
   extracts the ``CORE``-only submesh, projects its facet tags, transfers
   :math:`\mathbf{u}_s`, :math:`\theta`, and :math:`\phi` onto it, and writes
   the result back to XDMF for Stage B to load.
3. ``playground_uniaxial_release_spherical.py`` (run under ``mpirun``, any rank count)
   -- Stage B: loads the CORE submesh and transferred fields written by this
   script (both via ordinary, already-parallel-safe dolfin XDMF I/O) and
   continues the simulation with the side patches released.

Why the cut must be its own, always-serial script
----------------------------------------------------
``dolfin.SubMesh`` (dolfin 2019.2.0.dev0, legacy) is documented to have
parent/child partition mismatches under MPI domain decomposition: when a
``dolfin.Mesh`` is distributed across ranks, each rank only holds its local
partition, and ``dolfin.SubMesh``'s cut is a *per-rank-local* operation with
no cross-rank consistency guarantee.

This script sidesteps the problem entirely instead of solving it: dolfin's
own XDMF/HDF5 I/O is **partition-agnostic** (a mesh or checkpointed Function
written from ``P`` MPI ranks can be read back on ``Q`` ranks, ``P != Q``).
So instead of gathering a distributed mesh to rank 0 in memory, this script
simply *is* a rank-0-only process: run without ``mpirun`` (or with
``mpirun -n 1``), dolfin's ``MPI.comm_world`` has size 1, so the mesh loaded
by :func:`fenicsoft.io.load_mesh_data` is a genuine non-distributed serial
mesh -- and ``dolfin.SubMesh`` is unconditionally safe in serial.

.. warning::

    **Run this script without ``mpirun``.** ``main`` asserts
    ``dolfin.MPI.size(dolfin.MPI.comm_world) == 1`` and raises
    ``RuntimeError`` otherwise, specifically to catch an accidental
    ``mpirun -n P cut_to_core_spherical.py`` invocation early.
"""

import logging
from typing import Optional, Tuple

import dolfin
import playground_biaxial_spherical as stage_a  # noqa: E402
import playground_uniaxial_release_spherical as stage_b  # noqa: E402

import fenicsoft
from fenicsoft.mesh_geometries import MicrotissuePillarsMarker

comm = dolfin.MPI.comm_world

_CORE_TAGS: Tuple[int, int] = (
	int(MicrotissuePillarsMarker.GEL_CORE),
	int(MicrotissuePillarsMarker.PILLAR_CORE),
)


def _assert_serial_execution() -> None:
	"""Raise if this process is one of several MPI ranks.

	dolfin.SubMesh operations are only safe in serial due to partition
	mismatches across ranks. This ensures the script stops immediately
	if accidentally launched with mpirun.

	Raises:
	    RuntimeError: If ``dolfin.MPI.size(dolfin.MPI.comm_world) != 1`` --
	        i.e. this script was launched with ``mpirun -n P`` for ``P > 1``.
	"""
	size = dolfin.MPI.size(comm)
	if size != 1:
		raise RuntimeError(
			f"cut_to_core_spherical.py must run as a single, serial process (got {size} MPI ranks). "
			"Run it as 'python cut_to_core_spherical.py', not under mpirun -- see this module's "
			"docstring for why dolfin.SubMesh is only safe in serial."
		)


def _stage_paths_without_cleanup(user_inputs: stage_a.UserInputs) -> fenicsoft.io.SimulationPaths:
	"""Reconstruct a stage's output path bundle without re-running its cleanup.

	:func:`fenicsoft.io.configure_environment` unconditionally deletes
	``results_folder``/``images_folder`` on rank 0 before returning. This
	script needs to read Stage A's already-written checkpoint files out of
	``results_folder`` without deleting them first.

	Args:
	    user_inputs (playground_biaxial_spherical.UserInputs): The stage's own
	        configuration (``project_prefix``/``stem_name`` determine the paths).

	Returns:
	    fenicsoft.io.SimulationPaths:
	        The same path bundle :func:`fenicsoft.io.configure_environment` would
	        have returned, built directly with no filesystem side effects.
	"""
	project_prefix = user_inputs.project_prefix
	results_folder = project_prefix / "results"
	return fenicsoft.io.SimulationPaths(
		mesh_folder=project_prefix / "mesh",
		results_folder=results_folder,
		images_folder=project_prefix / "images",
		outputs_base_name=project_prefix / user_inputs.stem_name,
		results_base_name=results_folder / user_inputs.stem_name,
	)


def load_stage_a_solution(
	stage_a_inputs: stage_a.UserInputs,
) -> Tuple[dolfin.Mesh, dolfin.MeshFunction, dolfin.MeshFunction, dolfin.Function, dolfin.Function, dolfin.Function]:
	"""Reload Stage A's full mesh, tags, and checkpointed displacement/theta/phi fields.

	Must run in serial (see the module docstring): reads Stage A's mesh fresh via
	:func:`fenicsoft.io.load_mesh_data`, which, run without ``mpirun``, yields a
	genuine non-distributed ``dolfin.Mesh``.

	Args:
	    stage_a_inputs (playground_biaxial_spherical.UserInputs): Stage A's own
	        configuration (must match the run that produced the files on disk:
	        same ``project_prefix``, ``stem_mesh_name``, displacement and theta/phi
	        family/degree, and checkpoint file stems).

	Returns:
	    Tuple[dolfin.Mesh, dolfin.MeshFunction, dolfin.MeshFunction, dolfin.Function, dolfin.Function, dolfin.Function]:
	        ``(mesh, domains_mf, boundaries_mf, u_s, theta, phi)`` -- the full mesh, its cell/facet tags, and
	        Stage A's converged displacement and (possibly remodeled) scalar fiber-angle fields, all defined
	        on ``mesh``.

	Raises:
	    FileNotFoundError: If Stage A's mesh or checkpoint files are missing
	        (i.e. ``playground_biaxial_spherical.py`` has not been run yet, or was
	        pointed at a different ``project_prefix``).
	"""
	stage_a_paths = _stage_paths_without_cleanup(stage_a_inputs)

	mesh, domains_mf, boundaries_mf, _ = fenicsoft.io.load_mesh_data(
		stage_a_paths.mesh_folder / stage_a_inputs.stem_mesh_name
	)

	disp_space = dolfin.VectorFunctionSpace(
		mesh, stage_a_inputs.displacement_family, stage_a_inputs.displacement_degree
	)
	u_s = dolfin.Function(disp_space)
	displacement_checkpoint = stage_a_paths.results_folder / f"{stage_a_inputs.checkpoint_displacement_name}.xdmf"
	if not displacement_checkpoint.exists():
		raise FileNotFoundError(
			f"Stage A displacement checkpoint not found: {displacement_checkpoint}. "
			"Run playground_biaxial_spherical.py to completion first."
		)
	fenicsoft.io.read_function_checkpoint(u_s, displacement_checkpoint, name=stage_a_inputs.displacement_name)

	theta_space = dolfin.FunctionSpace(mesh, stage_a_inputs.theta_family, stage_a_inputs.theta_degree)
	theta = dolfin.Function(theta_space)
	theta_checkpoint = stage_a_paths.results_folder / f"{stage_a_inputs.checkpoint_theta_name}.xdmf"
	if not theta_checkpoint.exists():
		raise FileNotFoundError(
			f"Stage A theta checkpoint not found: {theta_checkpoint}. "
			"Run playground_biaxial_spherical.py to completion first."
		)
	fenicsoft.io.read_function_checkpoint(theta, theta_checkpoint, name=stage_a_inputs.theta_name)

	phi_space = dolfin.FunctionSpace(mesh, stage_a_inputs.phi_family, stage_a_inputs.phi_degree)
	phi = dolfin.Function(phi_space)
	phi_checkpoint = stage_a_paths.results_folder / f"{stage_a_inputs.checkpoint_phi_name}.xdmf"
	if not phi_checkpoint.exists():
		raise FileNotFoundError(
			f"Stage A phi checkpoint not found: {phi_checkpoint}. "
			"Run playground_biaxial_spherical.py to completion first."
		)
	fenicsoft.io.read_function_checkpoint(phi, phi_checkpoint, name=stage_a_inputs.phi_name)

	return mesh, domains_mf, boundaries_mf, u_s, theta, phi


def build_core_submesh(
	mesh: dolfin.Mesh, domains_mf: dolfin.MeshFunction, boundaries_mf: dolfin.MeshFunction
) -> Tuple[dolfin.SubMesh, dolfin.MeshFunction, dolfin.MeshFunction]:
	"""Extract the CORE-only submesh and project the domain/boundary tags onto it.

	Only ever safe to call in serial (see the module docstring) -- this is the
	one place in the whole three-script pipeline where ``dolfin.SubMesh`` is
	actually constructed.

	Args:
	    mesh (dolfin.Mesh): Stage A's full mesh (serial, loaded by
	        :func:`load_stage_a_solution`).
	    domains_mf (dolfin.MeshFunction): Stage A's cell-valued domain tags.
	    boundaries_mf (dolfin.MeshFunction): Stage A's facet-valued boundary tags.

	Returns:
	    Tuple[dolfin.SubMesh, dolfin.MeshFunction, dolfin.MeshFunction]:
	        The ``CORE``-only submesh, its projected domain tags (still distinguishing
	        ``GEL_CORE``/``PILLAR_CORE``), and its projected boundary tags (still carrying
	        ``PILLAR_BASE_CORE``).
	"""
	submesh, sub_domains_mf = fenicsoft.mesh.extract_submesh_by_tags(mesh, domains_mf, tags=_CORE_TAGS)
	sub_boundaries_mf = fenicsoft.mesh.project_facet_tags(submesh, boundaries_mf)
	return submesh, sub_domains_mf, sub_boundaries_mf


def transfer_displacement(
	submesh: dolfin.SubMesh,
	stage_a_displacement: dolfin.Function,
	stage_a_inputs: stage_a.UserInputs,
) -> dolfin.Function:
	"""Interpolate Stage A's converged displacement onto the CORE submesh.

	Args:
	    submesh (dolfin.SubMesh): The extracted ``CORE``-only submesh.
	    stage_a_displacement (dolfin.Function): Stage A's converged displacement
	        field, defined on the full mesh.
	    stage_a_inputs (playground_biaxial_spherical.UserInputs): Configuration
	        dataclass (for the displacement field's own family/degree).

	Returns:
	    dolfin.Function:
	        The transferred field, on a standalone ``VectorFunctionSpace`` over ``submesh``.
	"""
	transfer_space = dolfin.VectorFunctionSpace(
		submesh, stage_a_inputs.displacement_family, stage_a_inputs.displacement_degree
	)
	transferred = dolfin.Function(transfer_space)
	fenicsoft.mesh.transfer_field_by_interpolation(stage_a_displacement, transferred)
	transferred.rename(stage_a_inputs.displacement_name, stage_a_inputs.displacement_name)
	return transferred


def transfer_theta_field(
	submesh: dolfin.SubMesh,
	stage_a_theta: dolfin.Function,
	stage_a_inputs: stage_a.UserInputs,
) -> dolfin.Function:
	r"""Transfer Stage A's (possibly remodeled) polar fiber angle onto the CORE submesh.

	Uses the exact cell-wise DG0 gather (:func:`fenicsoft.mesh.build_dg0_gather_map` /
	:func:`fenicsoft.mesh.transfer_dg0_field`), **not**
	:func:`fenicsoft.mesh.transfer_field_by_interpolation`: :math:`\theta` is
	piecewise-constant per cell, not a coordinate-sampled field, so the exact
	index gather is both the correct *and* the efficient choice.

	Args:
	    submesh (dolfin.SubMesh): The extracted ``CORE``-only submesh.
	    stage_a_theta (dolfin.Function): Stage A's polar fiber-angle field, on
	        the full mesh, after Stage A's solve (and thus after any monolithic
	        remodeling that occurred during it).
	    stage_a_inputs (playground_biaxial_spherical.UserInputs): Configuration
	        dataclass (for the theta field's own family/degree/name).

	Returns:
	    dolfin.Function:
	        The transferred field, on a standalone DG0 ``FunctionSpace`` over ``submesh``.
	"""
	parent_space = stage_a_theta.function_space()
	sub_space = dolfin.FunctionSpace(submesh, stage_a_inputs.theta_family, stage_a_inputs.theta_degree)

	gather_map = fenicsoft.mesh.build_dg0_gather_map(submesh, parent_space, sub_space)
	transferred = dolfin.Function(sub_space)
	fenicsoft.mesh.transfer_dg0_field(stage_a_theta, transferred, gather_map)
	transferred.rename(stage_a_inputs.theta_name, stage_a_inputs.theta_name)
	return transferred


def transfer_phi_field(
	submesh: dolfin.SubMesh,
	stage_a_phi: dolfin.Function,
	stage_a_inputs: stage_a.UserInputs,
) -> dolfin.Function:
	r"""Transfer Stage A's (possibly remodeled) azimuthal fiber angle onto the CORE submesh.

	Uses the exact cell-wise DG0 gather (:func:`fenicsoft.mesh.build_dg0_gather_map` /
	:func:`fenicsoft.mesh.transfer_dg0_field`), **not**
	:func:`fenicsoft.mesh.transfer_field_by_interpolation`: :math:`\phi` is
	piecewise-constant per cell, not a coordinate-sampled field, so the exact
	index gather is both the correct *and* the efficient choice.

	Args:
	    submesh (dolfin.SubMesh): The extracted ``CORE``-only submesh.
	    stage_a_phi (dolfin.Function): Stage A's azimuthal fiber-angle field, on
	        the full mesh, after Stage A's solve (and thus after any monolithic
	        remodeling that occurred during it).
	    stage_a_inputs (playground_biaxial_spherical.UserInputs): Configuration
	        dataclass (for the phi field's own family/degree/name).

	Returns:
	    dolfin.Function:
	        The transferred field, on a standalone DG0 ``FunctionSpace`` over ``submesh``.
	"""
	parent_space = stage_a_phi.function_space()
	sub_space = dolfin.FunctionSpace(submesh, stage_a_inputs.phi_family, stage_a_inputs.phi_degree)

	gather_map = fenicsoft.mesh.build_dg0_gather_map(submesh, parent_space, sub_space)
	transferred = dolfin.Function(sub_space)
	fenicsoft.mesh.transfer_dg0_field(stage_a_phi, transferred, gather_map)
	transferred.rename(stage_a_inputs.phi_name, stage_a_inputs.phi_name)
	return transferred


def cut(
	stage_a_inputs: stage_a.UserInputs = stage_a.UserInputs(),
	stage_b_inputs: Optional["stage_b.UserInputs"] = None,
) -> None:
	"""Run the full serial cut: load Stage A's solution, extract CORE, write Stage B's inputs.

	Args:
	    stage_a_inputs (playground_biaxial_spherical.UserInputs): Stage A's
	        configuration (must match the completed Stage A run).
	    stage_b_inputs (playground_uniaxial_release_spherical.UserInputs): Stage B's
	        configuration (determines where the cut mesh/checkpoints are
	        written). Defaults to a standard
	        ``playground_uniaxial_release_spherical.UserInputs`` instance.

	Raises:
	    RuntimeError: If this process is one of several MPI ranks (see the
	        module docstring).
	    FileNotFoundError: If Stage A's outputs are missing.
	"""
	if stage_b_inputs is None:
		stage_b_inputs = stage_b.UserInputs()

	_assert_serial_execution()

	mesh, domains_mf, boundaries_mf, u_s, theta, phi = load_stage_a_solution(stage_a_inputs)
	submesh, sub_domains_mf, sub_boundaries_mf = build_core_submesh(mesh, domains_mf, boundaries_mf)

	transferred_u_s = transfer_displacement(submesh, u_s, stage_a_inputs)
	transferred_theta = transfer_theta_field(submesh, theta, stage_a_inputs)
	transferred_phi = transfer_phi_field(submesh, phi, stage_a_inputs)

	stage_b_paths = fenicsoft.io.configure_environment(stage_b_inputs.project_prefix, stage_b_inputs.stem_name)

	fenicsoft.io.write_submesh_to_xdmf(
		submesh, sub_domains_mf, sub_boundaries_mf, stage_b_paths.mesh_folder / stage_b_inputs.stem_mesh_name
	)
	fenicsoft.io.write_function_checkpoint(
		transferred_u_s,
		stage_b_paths.mesh_folder / f"{stage_b_inputs.checkpoint_displacement_name}.xdmf",
		name=stage_b_inputs.displacement_name,
	)
	fenicsoft.io.write_function_checkpoint(
		transferred_theta,
		stage_b_paths.mesh_folder / f"{stage_b_inputs.checkpoint_theta_name}.xdmf",
		name=stage_b_inputs.theta_name,
	)
	fenicsoft.io.write_function_checkpoint(
		transferred_phi,
		stage_b_paths.mesh_folder / f"{stage_b_inputs.checkpoint_phi_name}.xdmf",
		name=stage_b_inputs.phi_name,
	)

	logging.getLogger(__name__).info(
		f"CORE submesh + transferred fields written to {stage_b_paths.mesh_folder}. "
		"Stage B (playground_uniaxial_release_spherical.py) can now be run, including under mpirun."
	)


if __name__ == "__main__":
	fenicsoft.io.configure_logging(0)
	cut()
