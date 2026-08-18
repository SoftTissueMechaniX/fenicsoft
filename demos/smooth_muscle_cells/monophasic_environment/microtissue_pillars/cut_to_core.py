r"""Serial-only mesh cut: Stage A's full mesh -> Stage B's CORE-only submesh.

This script is the middle stage of the Mostert et al. (2026) microtissue
reproduction's three-script pipeline:

1. ``playground_biaxial.py`` (run under ``mpirun``, any rank count) --
   Stage A: solves the biaxially-clamped (BMT) problem on the full 3-patch
   mesh, then checkpoints the converged displacement :math:`\mathbf{u}_s`
   and fiber orientation :math:`\mathbf{f}_0` to XDMF
   (``checkpoint_solution``, a normal MPI-collective dolfin write).
2. **This script** (run as plain ``python cut_to_core.py`` -- **never**
   under ``mpirun``) -- reloads Stage A's mesh and checkpointed fields,
   extracts the ``CORE``-only submesh, projects its facet tags, transfers
   :math:`\mathbf{u}_s`/:math:`\mathbf{f}_0` onto it, and writes the result
   back to XDMF for Stage B to load.
3. ``playground_uniaxial_release.py`` (run under ``mpirun``, any rank count)
   -- Stage B: loads the CORE submesh and transferred fields written by this
   script (both via ordinary, already-parallel-safe dolfin XDMF I/O) and
   continues the simulation with the side patches released.

Why the cut must be its own, always-serial script
----------------------------------------------------
``dolfin.SubMesh`` (dolfin 2019.2.0.dev0, legacy) is documented to have
parent/child partition mismatches under MPI domain decomposition: when a
``dolfin.Mesh`` is distributed across ranks, each rank only holds its local
partition, and ``dolfin.SubMesh``'s cut is a *per-rank-local* operation with
no cross-rank consistency guarantee. There is no simple, general dolfin API
to "gather" an arbitrary distributed mesh (plus a Function defined on it)
back onto a single rank in memory. Concretely fixing this within a single
``mpirun`` invocation would mean hand-rolling that gather via global
vertex/cell numbering -- exactly the kind of bespoke, easy-to-get-subtly-wrong
mesh-index bookkeeping that already produced two failed fixes earlier in this
project's history (see ``fenicsoft.io.mesh_transfer``'s module docstring and
``ISSUE_64_description.md``).

This script sidesteps the problem entirely instead of solving it: dolfin's
own XDMF/HDF5 I/O is **partition-agnostic** (a mesh or checkpointed Function
written from ``P`` MPI ranks can be read back on ``Q`` ranks, ``P != Q`` --
this is the documented basis of dolfin's parallel restart mechanism, and
already the mechanism this codebase's own ``fenicsoft.io.load_mesh_data``
relies on for Stage A's own mesh loading). So instead of gathering a
distributed mesh to rank 0 in memory, this script simply *is* a rank-0-only
process: run without ``mpirun`` (or with ``mpirun -n 1``), dolfin's
``MPI.comm_world`` has size 1, so the mesh loaded by
:func:`fenicsoft.io.load_mesh_data` is, by construction, a genuine
non-distributed serial mesh -- and ``dolfin.SubMesh`` is unconditionally safe
in serial (the partition-mismatch failure mode requires more than one rank to
exist in the first place).

See ``run_pipeline.sh`` for a ready-made runner that invokes all three
scripts with the correct MPI usage at each stage (``mpirun`` for Stage A and
Stage B, plain ``python3`` for this script) and stops immediately if any
stage fails -- the safest way to run the full pipeline without risking an
accidental ``mpirun cut_to_core.py``.

.. warning::
    **Run this script without ``mpirun``.** ``main`` asserts
    ``dolfin.MPI.size(dolfin.MPI.comm_world) == 1`` and raises
    ``RuntimeError`` otherwise, specifically to catch an accidental
    ``mpirun -n P cut_to_core.py`` invocation early and loudly rather than
    silently reproducing the exact MPI-unsafety this script exists to avoid.

.. warning::
    **Not yet verified against the actual devcontainer** (dolfin
    2019.2.0.dev0). Unlike ``fenicsoft.io.mesh_transfer`` (whose unit tests
    have been run against the real build after two rounds of real failures --
    see its module docstring), this script's checkpoint round-trip and
    ``configure_environment`` re-use have only been reasoned through against
    documented dolfin XDMF semantics and this codebase's own path
    conventions. Run ``tests/unit/io/test_mesh_checkpoint_unit.py`` first (in
    isolation), then this script against a real Stage A output directory,
    before trusting it in a larger campaign.
"""

import logging
import sys
from pathlib import Path
from typing import Optional, Tuple

import dolfin

import fenicsoft
from fenicsoft.mesh_geometries import MicrotissuePillarsMarker

_DEMO_DIR = Path(__file__).resolve().parent
if str(_DEMO_DIR) not in sys.path:
	sys.path.insert(0, str(_DEMO_DIR))

import playground_biaxial as stage_a  # noqa: E402
import playground_uniaxial_release as stage_b  # noqa: E402

comm = dolfin.MPI.comm_world

_CORE_TAGS: Tuple[int, int] = (
	int(MicrotissuePillarsMarker.GEL_CORE),
	int(MicrotissuePillarsMarker.PILLAR_CORE),
)


def _assert_serial_execution() -> None:
	"""Raise if this process is one of several MPI ranks.

	Raises:
	    RuntimeError: If ``dolfin.MPI.size(dolfin.MPI.comm_world) != 1`` --
	        i.e. this script was launched with ``mpirun -n P`` for ``P > 1``.
	"""
	size = dolfin.MPI.size(comm)
	if size != 1:
		raise RuntimeError(
			f"cut_to_core.py must run as a single, serial process (got {size} MPI ranks). "
			"Run it as 'python cut_to_core.py', not under mpirun -- see this module's "
			"docstring for why dolfin.SubMesh is only safe in serial."
		)


def _stage_paths_without_cleanup(user_inputs: stage_a.UserInputs) -> fenicsoft.io.SimulationPaths:
	"""Reconstruct a stage's output path bundle without re-running its cleanup.

	:func:`fenicsoft.io.configure_environment` unconditionally deletes
	``results_folder``/``images_folder`` on rank 0 before returning -- correct
	for a stage's *own* run, but destructive here: this script needs to read
	Stage A's already-written checkpoint files out of
	``stage_a_paths.results_folder`` without deleting them first.

	Args:
	    user_inputs (stage_a.UserInputs): The stage's own configuration
	        (``project_prefix``/``stem_name`` determine the paths).

	Returns:
	    fenicsoft.io.SimulationPaths: The same path bundle
	    :func:`fenicsoft.io.configure_environment` would have returned, built
	    directly with no filesystem side effects.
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
) -> Tuple[dolfin.Mesh, dolfin.MeshFunction, dolfin.MeshFunction, dolfin.Function, dolfin.Function]:
	"""Reload Stage A's full mesh, tags, and checkpointed displacement/fiber fields.

	Must run in serial (see the module docstring): reads Stage A's mesh fresh
	via :func:`fenicsoft.io.load_mesh_data`, which, run without ``mpirun``,
	yields a genuine non-distributed ``dolfin.Mesh``.

	Args:
	    stage_a_inputs (playground_biaxial.UserInputs): Stage A's own
	        configuration (must match the run that produced the files on
	        disk: same ``project_prefix``, ``stem_mesh_name``, displacement
	        and fiber family/degree, and checkpoint file stems).

	Returns:
	    Tuple[dolfin.Mesh, dolfin.MeshFunction, dolfin.MeshFunction,
	    dolfin.Function, dolfin.Function]: ``(mesh, domains_mf,
	    boundaries_mf, u_s, f0)`` -- the full mesh, its cell/facet tags, and
	    Stage A's converged displacement and (possibly remodeled) fiber
	    fields, all defined on ``mesh``.

	Raises:
	    FileNotFoundError: If Stage A's mesh or checkpoint files are missing
	        (i.e. ``playground_biaxial.py`` has not been run yet, or was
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
			"Run playground_biaxial.py to completion first."
		)
	fenicsoft.io.read_function_checkpoint(u_s, displacement_checkpoint, name=stage_a_inputs.displacement_name)

	fiber_space = dolfin.VectorFunctionSpace(mesh, stage_a_inputs.fiber_family, stage_a_inputs.fiber_degree)
	f0 = dolfin.Function(fiber_space)
	fiber_checkpoint = stage_a_paths.results_folder / f"{stage_a_inputs.checkpoint_fiber_name}.xdmf"
	if not fiber_checkpoint.exists():
		raise FileNotFoundError(
			f"Stage A fiber checkpoint not found: {fiber_checkpoint}. Run playground_biaxial.py to completion first."
		)
	fenicsoft.io.read_function_checkpoint(f0, fiber_checkpoint, name=stage_a_inputs.fiber_name)

	return mesh, domains_mf, boundaries_mf, u_s, f0


def build_core_submesh(
	mesh: dolfin.Mesh, domains_mf: dolfin.MeshFunction, boundaries_mf: dolfin.MeshFunction
) -> Tuple[dolfin.SubMesh, dolfin.MeshFunction, dolfin.MeshFunction]:
	"""Extract the CORE-only submesh and project the domain/boundary tags onto it.

	Only ever safe to call in serial (see the module docstring) -- this is
	the one place in the whole three-script pipeline where ``dolfin.SubMesh``
	is actually constructed.

	Args:
	    mesh (dolfin.Mesh): Stage A's full mesh (serial, loaded by
	        :func:`load_stage_a_solution`).
	    domains_mf (dolfin.MeshFunction): Stage A's cell-valued domain tags.
	    boundaries_mf (dolfin.MeshFunction): Stage A's facet-valued boundary tags.

	Returns:
	    Tuple[dolfin.SubMesh, dolfin.MeshFunction, dolfin.MeshFunction]: The
	    ``CORE``-only submesh, its projected domain tags (still distinguishing
	    ``GEL_CORE``/``PILLAR_CORE``) and its projected boundary tags (still
	    carrying ``PILLAR_BASE_CORE``).
	"""
	submesh, sub_domains_mf = fenicsoft.io.extract_submesh_by_tags(mesh, domains_mf, tags=_CORE_TAGS)
	sub_boundaries_mf = fenicsoft.io.project_facet_tags(submesh, boundaries_mf)
	return submesh, sub_domains_mf, sub_boundaries_mf


def transfer_displacement(
	submesh: dolfin.SubMesh,
	stage_a_displacement: dolfin.Function,
	stage_a_inputs: stage_a.UserInputs,
) -> dolfin.Function:
	"""Interpolate Stage A's converged displacement onto the CORE submesh.

	Args:
	    submesh (dolfin.SubMesh): The extracted ``CORE``-only submesh.
	    stage_a_displacement (dolfin.Function): Stage A's converged
	        displacement field, defined on the full mesh.
	    stage_a_inputs (playground_biaxial.UserInputs): Configuration
	        dataclass (for the displacement field's own family/degree).

	Returns:
	    dolfin.Function: The transferred field, on a standalone
	    ``VectorFunctionSpace`` over ``submesh``.
	"""
	transfer_space = dolfin.VectorFunctionSpace(
		submesh, stage_a_inputs.displacement_family, stage_a_inputs.displacement_degree
	)
	transferred = dolfin.Function(transfer_space)
	fenicsoft.io.transfer_field_by_interpolation(stage_a_displacement, transferred)
	transferred.rename(stage_a_inputs.displacement_name, stage_a_inputs.displacement_name)
	return transferred


def transfer_fiber_field(
	submesh: dolfin.SubMesh,
	stage_a_f0: dolfin.Function,
	stage_a_inputs: stage_a.UserInputs,
) -> dolfin.Function:
	r"""Transfer Stage A's (possibly remodeled) fiber field onto the CORE submesh.

	Uses the exact cell-wise DG0 gather
	(:func:`fenicsoft.io.build_dg0_gather_map` /
	:func:`fenicsoft.io.transfer_dg0_field`), **not**
	:func:`fenicsoft.io.transfer_field_by_interpolation`: :math:`\mathbf{f}_0`
	is piecewise-constant per cell, not a coordinate-sampled field, so the
	exact index gather is both the correct *and* the efficient choice here.

	Args:
	    submesh (dolfin.SubMesh): The extracted ``CORE``-only submesh.
	    stage_a_f0 (dolfin.Function): Stage A's fiber orientation field, on
	        the full mesh, after Stage A's solve (and thus after any
	        remodeling that occurred during it).
	    stage_a_inputs (playground_biaxial.UserInputs): Configuration
	        dataclass (for the fiber field's own family/degree/name).

	Returns:
	    dolfin.Function: The transferred field, on a standalone DG0
	    ``VectorFunctionSpace`` over ``submesh``.
	"""
	parent_space = stage_a_f0.function_space()
	sub_space = dolfin.VectorFunctionSpace(submesh, stage_a_inputs.fiber_family, stage_a_inputs.fiber_degree)

	gather_map = fenicsoft.io.build_dg0_gather_map(submesh, parent_space, sub_space)
	transferred = dolfin.Function(sub_space)
	fenicsoft.io.transfer_dg0_field(stage_a_f0, transferred, gather_map)
	transferred.rename(stage_a_inputs.fiber_name, stage_a_inputs.fiber_name)
	return transferred


def cut(
	stage_a_inputs: stage_a.UserInputs = stage_a.UserInputs(),
	stage_b_inputs: Optional["stage_b.UserInputs"] = None,
) -> None:
	"""Run the full serial cut: load Stage A's solution, extract CORE, write Stage B's inputs.

	Args:
	    stage_a_inputs (playground_biaxial.UserInputs): Stage A's
	        configuration (must match the completed Stage A run).
	    stage_b_inputs (playground_uniaxial_release.UserInputs): Stage B's
	        configuration (determines where the cut mesh/checkpoints are
	        written). Defaults to a standard
	        ``playground_uniaxial_release.UserInputs`` instance.

	Raises:
	    RuntimeError: If this process is one of several MPI ranks (see the
	        module docstring).
	    FileNotFoundError: If Stage A's outputs are missing.
	"""
	if stage_b_inputs is None:
		stage_b_inputs = stage_b.UserInputs()

	_assert_serial_execution()

	mesh, domains_mf, boundaries_mf, u_s, f0 = load_stage_a_solution(stage_a_inputs)
	submesh, sub_domains_mf, sub_boundaries_mf = build_core_submesh(mesh, domains_mf, boundaries_mf)

	transferred_u_s = transfer_displacement(submesh, u_s, stage_a_inputs)
	transferred_f0 = transfer_fiber_field(submesh, f0, stage_a_inputs)

	# configure_environment (re)creates stage_b's mesh/results/images folders;
	# it deletes results_folder/images_folder, but never mesh_folder's
	# existing contents (see fenicsoft.io.environment.configure_environment) --
	# safe to call here since Stage B has not run yet, and this is the same
	# rank-0-creates-directories idiom already used throughout this codebase.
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
		transferred_f0,
		stage_b_paths.mesh_folder / f"{stage_b_inputs.checkpoint_fiber_name}.xdmf",
		name=stage_b_inputs.fiber_name,
	)

	logging.getLogger(__name__).info(
		f"CORE submesh + transferred fields written to {stage_b_paths.mesh_folder}. "
		"Stage B (playground_uniaxial_release.py) can now be run, including under mpirun."
	)


if __name__ == "__main__":
	fenicsoft.io.configure_logging(0)
	cut()
