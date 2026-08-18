r"""Serial-only mesh cut (theta variant, design draft): Stage A's full mesh -> Stage B's CORE submesh.

**Design draft -- see this folder's ``DESIGN.md`` for the full rationale.** Structural
sibling of
``demos/smooth_muscle_cells/monophasic_environment/microtissue_pillars/cut_to_core.py``
(the real, production middle stage of the three-script pipeline), differing only in
which fiber-orientation field is transferred:

- ``cut_to_core.py`` transfers the vector ``f0`` (DG0, 3 components, unit-norm
  constrained) via :func:`fenicsoft.io.build_dg0_gather_map` /
  :func:`fenicsoft.io.transfer_dg0_field`.
- **This script** transfers the scalar ``theta`` (DG0, 1 component, no constraint)
  via the exact same two utilities -- :func:`fenicsoft.io.build_dg0_gather_map` and
  :func:`fenicsoft.io.transfer_dg0_field` already generically support scalar *or*
  vector-valued DG0 fields (confirmed by reading their docstrings in
  ``src/fenicsoft/io/mesh_transfer.py``), so no new ``io`` utility is needed here --
  only a ``FunctionSpace`` instead of a ``VectorFunctionSpace``.

Everything else (serial-only execution requirement, ``dolfin.SubMesh`` extraction of
the ``CORE`` tags, displacement transfer via interpolation, facet-tag projection,
Stage B path setup) is a direct, unmodified mirror of ``cut_to_core.py`` -- see that
module's own docstring for the full rationale on why this cut is its own always-serial
script (``dolfin.SubMesh``'s per-rank-local partition mismatch under MPI) and why
XDMF/HDF5 checkpointing is the mechanism used to move fields between the two stages
without gathering a distributed mesh in memory.

.. warning::
    **Run this script without ``mpirun``**, exactly like ``cut_to_core.py``. ``main``
    asserts ``dolfin.MPI.size(dolfin.MPI.comm_world) == 1`` and raises
    ``RuntimeError`` otherwise.

.. warning::
    **Design draft, not yet run against a real devcontainer** (dolfin 2019.2.0.dev0).
    Depends on ``playground_biaxial_theta.py`` (Stage A) having actually produced a
    ``checkpoint_theta_name`` checkpoint first -- itself unverified. See this folder's
    ``DESIGN.md``, section 6, for the full list of open questions this draft leaves
    unresolved.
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

_MONOPHASIC_DEMO_DIR = _DEMO_DIR.parent / "microtissue_pillars"
if str(_MONOPHASIC_DEMO_DIR) not in sys.path:
	sys.path.insert(0, str(_MONOPHASIC_DEMO_DIR))

import playground_biaxial_theta as stage_a  # noqa: E402
import playground_uniaxial_release_theta as stage_b  # noqa: E402

comm = dolfin.MPI.comm_world

_CORE_TAGS: Tuple[int, int] = (
	int(MicrotissuePillarsMarker.GEL_CORE),
	int(MicrotissuePillarsMarker.PILLAR_CORE),
)


def _assert_serial_execution() -> None:
	"""Raise if this process is one of several MPI ranks.

	Identical check to ``cut_to_core._assert_serial_execution`` -- see that
	function's own docstring for the full rationale.

	Raises:
	    RuntimeError: If ``dolfin.MPI.size(dolfin.MPI.comm_world) != 1`` --
	        i.e. this script was launched with ``mpirun -n P`` for ``P > 1``.
	"""
	size = dolfin.MPI.size(comm)
	if size != 1:
		raise RuntimeError(
			f"cut_to_core_theta.py must run as a single, serial process (got {size} MPI ranks). "
			"Run it as 'python cut_to_core_theta.py', not under mpirun -- see this module's "
			"docstring for why dolfin.SubMesh is only safe in serial."
		)


def _stage_paths_without_cleanup(user_inputs: stage_a.UserInputs) -> fenicsoft.io.SimulationPaths:
	"""Reconstruct a stage's output path bundle without re-running its cleanup.

	Identical in structure to ``cut_to_core._stage_paths_without_cleanup`` -- see
	that function's own docstring for why :func:`fenicsoft.io.configure_environment`
	cannot be reused directly here (it deletes ``results_folder``/``images_folder``,
	which would destroy Stage A's already-written checkpoints).

	Args:
	    user_inputs (playground_biaxial_theta.UserInputs): The stage's own
	        configuration (``project_prefix``/``stem_name`` determine the paths).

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
	"""Reload Stage A's full mesh, tags, and checkpointed displacement/theta fields.

	Must run in serial (see the module docstring): reads Stage A's mesh fresh via
	:func:`fenicsoft.io.load_mesh_data`, which, run without ``mpirun``, yields a
	genuine non-distributed ``dolfin.Mesh``. Mirrors
	``cut_to_core.load_stage_a_solution`` exactly, except the second checkpointed
	field is the scalar ``theta`` (read into a plain ``dolfin.FunctionSpace``)
	rather than the vector ``f0`` (a ``dolfin.VectorFunctionSpace``).

	Args:
	    stage_a_inputs (playground_biaxial_theta.UserInputs): Stage A's own
	        configuration (must match the run that produced the files on disk:
	        same ``project_prefix``, ``stem_mesh_name``, displacement and theta
	        family/degree, and checkpoint file stems).

	Returns:
	    Tuple[dolfin.Mesh, dolfin.MeshFunction, dolfin.MeshFunction,
	    dolfin.Function, dolfin.Function]: ``(mesh, domains_mf, boundaries_mf,
	    u_s, theta)`` -- the full mesh, its cell/facet tags, and Stage A's
	    converged displacement and (possibly remodeled) scalar fiber-angle
	    fields, all defined on ``mesh``.

	Raises:
	    FileNotFoundError: If Stage A's mesh or checkpoint files are missing
	        (i.e. ``playground_biaxial_theta.py`` has not been run yet, or was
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
			"Run playground_biaxial_theta.py to completion first."
		)
	fenicsoft.io.read_function_checkpoint(u_s, displacement_checkpoint, name=stage_a_inputs.displacement_name)

	theta_space = dolfin.FunctionSpace(mesh, stage_a_inputs.theta_family, stage_a_inputs.theta_degree)
	theta = dolfin.Function(theta_space)
	theta_checkpoint = stage_a_paths.results_folder / f"{stage_a_inputs.checkpoint_theta_name}.xdmf"
	if not theta_checkpoint.exists():
		raise FileNotFoundError(
			f"Stage A theta checkpoint not found: {theta_checkpoint}. "
			"Run playground_biaxial_theta.py to completion first."
		)
	fenicsoft.io.read_function_checkpoint(theta, theta_checkpoint, name=stage_a_inputs.theta_name)

	return mesh, domains_mf, boundaries_mf, u_s, theta


def build_core_submesh(
	mesh: dolfin.Mesh, domains_mf: dolfin.MeshFunction, boundaries_mf: dolfin.MeshFunction
) -> Tuple[dolfin.SubMesh, dolfin.MeshFunction, dolfin.MeshFunction]:
	"""Extract the CORE-only submesh and project the domain/boundary tags onto it.

	Byte-for-byte identical to ``cut_to_core.build_core_submesh`` (the cut itself
	has nothing to do with which fiber representation is in use) -- duplicated
	here rather than imported so this script has no runtime dependency on the
	non-theta ``cut_to_core.py`` module.

	Only ever safe to call in serial (see the module docstring) -- this is the
	one place in the whole three-script pipeline where ``dolfin.SubMesh`` is
	actually constructed.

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

	Byte-for-byte identical to ``cut_to_core.transfer_displacement`` (displacement
	is untouched by the theta reparametrization) -- duplicated here for the same
	no-cross-import reason as :func:`build_core_submesh`.

	Args:
	    submesh (dolfin.SubMesh): The extracted ``CORE``-only submesh.
	    stage_a_displacement (dolfin.Function): Stage A's converged displacement
	        field, defined on the full mesh.
	    stage_a_inputs (playground_biaxial_theta.UserInputs): Configuration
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


def transfer_theta_field(
	submesh: dolfin.SubMesh,
	stage_a_theta: dolfin.Function,
	stage_a_inputs: stage_a.UserInputs,
) -> dolfin.Function:
	r"""Transfer Stage A's (possibly remodeled) scalar fiber angle onto the CORE submesh.

	Uses the exact cell-wise DG0 gather (:func:`fenicsoft.io.build_dg0_gather_map` /
	:func:`fenicsoft.io.transfer_dg0_field`), **not**
	:func:`fenicsoft.io.transfer_field_by_interpolation`: :math:`\theta` is
	piecewise-constant per cell, not a coordinate-sampled field, so the exact
	index gather is both the correct *and* the efficient choice -- exactly
	mirroring ``cut_to_core.transfer_fiber_field``'s own reasoning for the vector
	:math:`\mathbf{f}_0`. The only difference is the function space: a scalar
	``FunctionSpace`` here instead of a ``VectorFunctionSpace``, since
	:func:`fenicsoft.io.build_dg0_gather_map`/:func:`fenicsoft.io.transfer_dg0_field`
	already generically support either (confirmed against their docstrings in
	``src/fenicsoft/io/mesh_transfer.py`` -- no new ``io`` code needed for this
	theta variant).

	Args:
	    submesh (dolfin.SubMesh): The extracted ``CORE``-only submesh.
	    stage_a_theta (dolfin.Function): Stage A's scalar fiber-angle field, on
	        the full mesh, after Stage A's solve (and thus after any monolithic
	        remodeling that occurred during it).
	    stage_a_inputs (playground_biaxial_theta.UserInputs): Configuration
	        dataclass (for the theta field's own family/degree/name).

	Returns:
	    dolfin.Function: The transferred field, on a standalone DG0
	    ``FunctionSpace`` over ``submesh``.
	"""
	parent_space = stage_a_theta.function_space()
	sub_space = dolfin.FunctionSpace(submesh, stage_a_inputs.theta_family, stage_a_inputs.theta_degree)

	gather_map = fenicsoft.io.build_dg0_gather_map(submesh, parent_space, sub_space)
	transferred = dolfin.Function(sub_space)
	fenicsoft.io.transfer_dg0_field(stage_a_theta, transferred, gather_map)
	transferred.rename(stage_a_inputs.theta_name, stage_a_inputs.theta_name)
	return transferred


def cut(
	stage_a_inputs: stage_a.UserInputs = stage_a.UserInputs(),
	stage_b_inputs: Optional["stage_b.UserInputs"] = None,
) -> None:
	"""Run the full serial cut: load Stage A's solution, extract CORE, write Stage B's inputs.

	Mirrors ``cut_to_core.cut`` exactly, substituting :func:`transfer_theta_field`
	for ``cut_to_core.transfer_fiber_field``.

	Args:
	    stage_a_inputs (playground_biaxial_theta.UserInputs): Stage A's
	        configuration (must match the completed Stage A run).
	    stage_b_inputs (playground_uniaxial_release_theta.UserInputs): Stage B's
	        configuration (determines where the cut mesh/checkpoints are
	        written). Defaults to a standard
	        ``playground_uniaxial_release_theta.UserInputs`` instance.

	Raises:
	    RuntimeError: If this process is one of several MPI ranks (see the
	        module docstring).
	    FileNotFoundError: If Stage A's outputs are missing.
	"""
	if stage_b_inputs is None:
		stage_b_inputs = stage_b.UserInputs()

	_assert_serial_execution()

	mesh, domains_mf, boundaries_mf, u_s, theta = load_stage_a_solution(stage_a_inputs)
	submesh, sub_domains_mf, sub_boundaries_mf = build_core_submesh(mesh, domains_mf, boundaries_mf)

	transferred_u_s = transfer_displacement(submesh, u_s, stage_a_inputs)
	transferred_theta = transfer_theta_field(submesh, theta, stage_a_inputs)

	# configure_environment (re)creates stage_b's mesh/results/images folders; it
	# deletes results_folder/images_folder, but never mesh_folder's existing
	# contents (see fenicsoft.io.environment.configure_environment) -- safe to
	# call here since Stage B has not run yet, mirroring cut_to_core.cut exactly.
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

	logging.getLogger(__name__).info(
		f"CORE submesh + transferred fields written to {stage_b_paths.mesh_folder}. "
		"Stage B (playground_uniaxial_release_theta.py) can now be run, including under mpirun."
	)


if __name__ == "__main__":
	fenicsoft.io.configure_logging(0)
	cut()
