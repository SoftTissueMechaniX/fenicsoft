r"""Serial-only mesh cut (theta variant): porous Stage A's full mesh -> Stage B's CORE submesh.

Structural sibling of
``demos/smooth_muscle_cells/porous_hydrogel/microtissue_pillars/cut_to_core.py``
(the real, production middle stage of that three-script pipeline) and of
``demos/smooth_muscle_cells/monophasic_environment/microtissue_pillars_theta/cut_to_core_theta.py``
(the monophasic theta sibling's own theta cut), combining both:

- Like the porous ``cut_to_core.py``, this script transfers **four** fields:
  displacement :math:`\mathbf{u}_s` (interpolation), liquid pressure
  :math:`p_l` and cell fraction :math:`\Phi_c` (both :math:`P_1`, exact
  vertex gather via :func:`fenicsoft.io.build_p1_gather_map`/
  :func:`fenicsoft.io.transfer_p1_field` -- see that module's own docstring,
  section 1, for why the exact gather matters for fields entering
  ``ChangeRate`` terms).
- Like the monophasic ``cut_to_core_theta.py``, the fourth field is the
  scalar ``theta`` (DG0, 1 component) rather than the vector ``f0`` (DG0, 3
  components) -- transferred via the exact same
  :func:`fenicsoft.io.build_dg0_gather_map`/:func:`fenicsoft.io.transfer_dg0_field`
  utilities, generic over scalar or vector DG0 fields, just with a
  ``FunctionSpace`` instead of a ``VectorFunctionSpace``.

Everything else (serial-only execution requirement, ``dolfin.SubMesh``
extraction of the ``CORE`` tags, facet-tag projection, Stage B path setup)
is a direct, unmodified mirror of the porous ``cut_to_core.py`` -- see that
module's own docstring for the full rationale on why this cut is its own
always-serial script.

.. warning::
    **Run this script without ``mpirun``**, exactly like ``cut_to_core.py``.
    ``main`` asserts ``dolfin.MPI.size(dolfin.MPI.comm_world) == 1`` and
    raises ``RuntimeError`` otherwise.

.. warning::
    **Design draft -- not yet run against a real devcontainer.** Depends on
    ``playground_biaxial_theta.py`` (this folder's own Stage A) having
    actually produced ``checkpoint_theta_name``/``checkpoint_pressure_name``/
    ``checkpoint_cell_fraction_name`` checkpoints first. Every real-run fix
    already found for the monophasic theta sibling (see this folder's
    ``DESIGN.md``) is applied proactively in ``playground_biaxial_theta.py``,
    but this script's own checkpoint round-trip has only been reasoned
    through against documented dolfin XDMF semantics, not executed.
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

import playground_porous_biaxial_theta as stage_a  # noqa: E402
import playground_porous_uniaxial_release_theta as stage_b  # noqa: E402

comm = dolfin.MPI.comm_world

_CORE_TAGS: Tuple[int, int] = (
	int(MicrotissuePillarsMarker.GEL_CORE),
	int(MicrotissuePillarsMarker.PILLAR_CORE),
)


def _assert_serial_execution() -> None:
	"""Raise if this process is one of several MPI ranks.

	Identical check to the porous ``cut_to_core._assert_serial_execution``.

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

	Identical rationale to the porous ``cut_to_core._stage_paths_without_cleanup``:
	:func:`fenicsoft.io.configure_environment` unconditionally deletes
	``results_folder``/``images_folder`` on rank 0, which would destroy
	Stage A's already-written checkpoints if called again here.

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
) -> Tuple[
	dolfin.Mesh,
	dolfin.MeshFunction,
	dolfin.MeshFunction,
	dolfin.Function,
	dolfin.Function,
	dolfin.Function,
	dolfin.Function,
]:
	"""Reload Stage A's full mesh, tags, and all four checkpointed fields.

	Must run in serial (see the module docstring). Mirrors the porous
	``cut_to_core.load_stage_a_solution`` exactly, except the fourth
	checkpointed field is the scalar ``theta`` (read into a plain
	``dolfin.FunctionSpace``) rather than the vector ``f0`` (a
	``dolfin.VectorFunctionSpace``).

	Args:
	    stage_a_inputs (playground_biaxial_theta.UserInputs): Stage A's own
	        configuration (must match the run that produced the files on
	        disk: same ``project_prefix``, ``stem_mesh_name``, every field's
	        family/degree, and checkpoint file stems).

	Returns:
	    Tuple[dolfin.Mesh, dolfin.MeshFunction, dolfin.MeshFunction,
	    dolfin.Function, dolfin.Function, dolfin.Function, dolfin.Function]:
	    ``(mesh, domains_mf, boundaries_mf, u_s, p_l, phi_c, theta)`` -- the
	    full mesh, its cell/facet tags, and Stage A's converged displacement,
	    liquid pressure, cell fraction, and (possibly remodeled) scalar
	    fiber-angle fields, all defined on ``mesh``.

	Raises:
	    FileNotFoundError: If Stage A's mesh or checkpoint files are missing
	        (i.e. ``playground_biaxial_theta.py`` has not been run yet, or
	        was pointed at a different ``project_prefix``).
	"""
	stage_a_paths = _stage_paths_without_cleanup(stage_a_inputs)

	mesh, domains_mf, boundaries_mf, _ = fenicsoft.io.load_mesh_data(
		stage_a_paths.mesh_folder / stage_a_inputs.stem_mesh_name
	)

	def _read_checkpoint(family: str, degree: int, stem: str, name: str, *, vector: bool) -> dolfin.Function:
		space_cls = dolfin.VectorFunctionSpace if vector else dolfin.FunctionSpace
		space = space_cls(mesh, family, degree)
		function = dolfin.Function(space)
		checkpoint_path = stage_a_paths.results_folder / f"{stem}.xdmf"
		if not checkpoint_path.exists():
			raise FileNotFoundError(
				f"Stage A checkpoint not found: {checkpoint_path}. Run playground_biaxial_theta.py to completion first."
			)
		fenicsoft.io.read_function_checkpoint(function, checkpoint_path, name=name)
		return function

	u_s = _read_checkpoint(
		stage_a_inputs.displacement_family,
		stage_a_inputs.displacement_degree,
		stage_a_inputs.checkpoint_displacement_name,
		stage_a_inputs.displacement_name,
		vector=True,
	)
	p_l = _read_checkpoint(
		stage_a_inputs.pressure_family,
		stage_a_inputs.pressure_degree,
		stage_a_inputs.checkpoint_pressure_name,
		stage_a_inputs.pressure_name,
		vector=False,
	)
	phi_c = _read_checkpoint(
		stage_a_inputs.cell_fraction_family,
		stage_a_inputs.cell_fraction_degree,
		stage_a_inputs.checkpoint_cell_fraction_name,
		stage_a_inputs.cell_fraction_name,
		vector=False,
	)
	theta = _read_checkpoint(
		stage_a_inputs.theta_family,
		stage_a_inputs.theta_degree,
		stage_a_inputs.checkpoint_theta_name,
		stage_a_inputs.theta_name,
		vector=False,
	)

	return mesh, domains_mf, boundaries_mf, u_s, p_l, phi_c, theta


def build_core_submesh(
	mesh: dolfin.Mesh, domains_mf: dolfin.MeshFunction, boundaries_mf: dolfin.MeshFunction
) -> Tuple[dolfin.SubMesh, dolfin.MeshFunction, dolfin.MeshFunction]:
	"""Extract the CORE-only submesh and project the domain/boundary tags onto it.

	Byte-for-byte identical to the porous ``cut_to_core.build_core_submesh``
	(the cut itself has nothing to do with which fiber representation is in
	use) -- duplicated here rather than imported so this script has no
	runtime dependency on the non-theta ``cut_to_core.py`` module, mirroring
	the monophasic theta sibling's own convention.

	Only ever safe to call in serial (see the module docstring).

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

	Byte-for-byte identical to the porous ``cut_to_core.transfer_displacement``.

	Args:
	    submesh (dolfin.SubMesh): The extracted ``CORE``-only submesh.
	    stage_a_displacement (dolfin.Function): Stage A's converged
	        displacement field, defined on the full mesh.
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


def _transfer_p1_scalar(
	submesh: dolfin.SubMesh,
	stage_a_field: dolfin.Function,
	family: str,
	degree: int,
	name: str,
) -> dolfin.Function:
	r"""Transfer a :math:`P_1` scalar field (``p_l`` or ``Phi_c``) onto the CORE submesh.

	Byte-for-byte identical to the porous ``cut_to_core._transfer_p1_scalar``
	-- uses the exact vertex-wise gather
	(:func:`fenicsoft.io.build_p1_gather_map`/:func:`fenicsoft.io.transfer_p1_field`),
	needed because ``p_l``/``Phi_c`` both appear inside ``ChangeRate`` terms
	(see that module's own docstring, section 1, for why a plain
	interpolation would not give the correct zero-initial-rate restart).

	Args:
	    submesh (dolfin.SubMesh): The extracted ``CORE``-only submesh.
	    stage_a_field (dolfin.Function): Stage A's converged field (``p_l``
	        or ``Phi_c``), defined on the full mesh.
	    family (str): The field's finite element family (``"CG"``).
	    degree (int): The field's polynomial degree (``1``).
	    name (str): The name to assign the transferred field.

	Returns:
	    dolfin.Function: The transferred field, on a standalone
	    ``FunctionSpace`` over ``submesh``.
	"""
	parent_space = stage_a_field.function_space()
	sub_space = dolfin.FunctionSpace(submesh, family, degree)

	gather_map = fenicsoft.io.build_p1_gather_map(submesh, parent_space, sub_space)
	transferred = dolfin.Function(sub_space)
	fenicsoft.io.transfer_p1_field(stage_a_field, transferred, gather_map)
	transferred.rename(name, name)
	return transferred


def transfer_theta_field(
	submesh: dolfin.SubMesh,
	stage_a_theta: dolfin.Function,
	stage_a_inputs: stage_a.UserInputs,
) -> dolfin.Function:
	r"""Transfer Stage A's (possibly remodeled) scalar fiber angle onto the CORE submesh.

	Uses the exact cell-wise DG0 gather (:func:`fenicsoft.io.build_dg0_gather_map`/
	:func:`fenicsoft.io.transfer_dg0_field`), **not**
	:func:`fenicsoft.io.transfer_field_by_interpolation`: :math:`\theta` is
	piecewise-constant per cell, not a coordinate-sampled field -- exactly
	mirroring the monophasic theta sibling's own ``transfer_theta_field``.
	The only difference from that function is the module it draws
	``stage_a`` from (this folder's own porous ``playground_biaxial_theta``).

	Args:
	    submesh (dolfin.SubMesh): The extracted ``CORE``-only submesh.
	    stage_a_theta (dolfin.Function): Stage A's scalar fiber-angle field,
	        on the full mesh, after Stage A's solve (and thus after any
	        monolithic remodeling that occurred during it).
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

	Mirrors the porous ``cut_to_core.cut`` exactly, substituting
	:func:`transfer_theta_field` for its ``transfer_fiber_field``.

	Args:
	    stage_a_inputs (playground_biaxial_theta.UserInputs): Stage A's
	        configuration (must match the completed Stage A run).
	    stage_b_inputs (playground_uniaxial_release_theta.UserInputs): Stage
	        B's configuration (determines where the cut mesh/checkpoints are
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

	mesh, domains_mf, boundaries_mf, u_s, p_l, phi_c, theta = load_stage_a_solution(stage_a_inputs)
	submesh, sub_domains_mf, sub_boundaries_mf = build_core_submesh(mesh, domains_mf, boundaries_mf)

	transferred_u_s = transfer_displacement(submesh, u_s, stage_a_inputs)
	transferred_p_l = _transfer_p1_scalar(
		submesh, p_l, stage_a_inputs.pressure_family, stage_a_inputs.pressure_degree, stage_a_inputs.pressure_name
	)
	transferred_phi_c = _transfer_p1_scalar(
		submesh,
		phi_c,
		stage_a_inputs.cell_fraction_family,
		stage_a_inputs.cell_fraction_degree,
		stage_a_inputs.cell_fraction_name,
	)
	transferred_theta = transfer_theta_field(submesh, theta, stage_a_inputs)

	# configure_environment (re)creates stage_b's mesh/results/images folders;
	# it deletes results_folder/images_folder, but never mesh_folder's
	# existing contents -- safe to call here since Stage B has not run yet,
	# mirroring the porous cut_to_core.cut exactly.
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
		transferred_p_l,
		stage_b_paths.mesh_folder / f"{stage_b_inputs.checkpoint_pressure_name}.xdmf",
		name=stage_b_inputs.pressure_name,
	)
	fenicsoft.io.write_function_checkpoint(
		transferred_phi_c,
		stage_b_paths.mesh_folder / f"{stage_b_inputs.checkpoint_cell_fraction_name}.xdmf",
		name=stage_b_inputs.cell_fraction_name,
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
