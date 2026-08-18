r"""Serial-only mesh cut: porous Stage A's full mesh -> Stage B's CORE-only submesh.

Porous sibling of
``demos/smooth_muscle_cells/monophasic_environment/microtissue_pillars/cut_to_core.py``
-- see that module's own docstring for the full rationale behind why this
cut must be its own, always-serial script (``dolfin.SubMesh`` is only safe
in serial under dolfin 2019.2.0.dev0; not repeated here). This script is the
middle stage of the same three-script pipeline, but for the poroelastic
demo:

1. ``playground_biaxial.py`` (run under ``mpirun``, any rank count) --
   solves the biaxially-clamped (BMT) poromechanical problem on the full
   3-patch mesh, then checkpoints the converged displacement
   :math:`\mathbf{u}_s`, fiber orientation :math:`\mathbf{f}_0`, liquid
   pressure :math:`p_l`, and cell fraction :math:`\Phi_c` to XDMF
   (:func:`playground_biaxial.checkpoint_solution`).
2. **This script** (run as plain ``python cut_to_core.py`` -- **never**
   under ``mpirun``) -- reloads Stage A's mesh and all four checkpointed
   fields, extracts the ``CORE``-only submesh, projects its facet tags,
   transfers every field onto it, and writes the result back to XDMF for
   Stage B to load.
3. ``playground_uniaxial_release.py`` (run under ``mpirun``, any rank count)
   -- loads the CORE submesh and transferred fields written by this script
   and continues the simulation with the side patches released.

1. What is genuinely new here, relative to the monophasic cut
------------------------------------------------------------------
The monophasic ``cut_to_core.py`` transfers exactly two fields
(:math:`\mathbf{u}_s`, :math:`\mathbf{f}_0`), neither of which is governed
by a time-derivative (``ChangeRate``) term: the monophasic problem is purely
hyperelastic (stress is an algebraic function of :math:`\mathbf{F}` and
:math:`\mathbf{f}_0`, see that module's own docstring, section 2), and
:math:`\mathbf{f}_0` is mutated by an explicit relaxation ODE with no
"previous value" needed to restart it -- only its current value. This
poro demo's :math:`p_l`/:math:`\Phi_c`, however, both appear inside
:class:`fenicsoft.operators.ChangeRate` terms (:math:`(x - x_{old})/\Delta t`,
backward-Euler), so a fresh :class:`dolfin_mech.problems.Problem` restarting
from a transferred value needs that value's own "previous" state to be
consistent too -- otherwise the very first Stage B time step would see a
spurious rate. This is handled automatically, not by anything in this
script: :class:`dolfin_mech.core.subsol.SubSol.init_with_field` (invoked
whenever ``problem.add_scalar_subsol(..., init_fun=...)`` is used, see
``playground_uniaxial_release.py``'s own ``initialise_problem``) copies the
*same* transferred field into **both** ``func`` and ``func_old`` -- i.e. a
zero initial rate, precisely the correct restart condition for a field that
was itself fully converged at the end of Stage A. Both :math:`p_l` and
:math:`\Phi_c` are :math:`P_1` (linear Lagrange) scalar fields (see
``playground_biaxial.UserInputs.pressure_family``/``cell_fraction_family``),
so :func:`fenicsoft.io.build_p1_gather_map` / :func:`fenicsoft.io.transfer_p1_field`
-- the same exact, :math:`O(N)` vertex-gather already used for any :math:`P_1`
field in this codebase -- applies directly; no new transfer mechanism was
needed, only two more calls to the existing utility.

2. What ``cut_to_core.py`` deliberately does **not** decide
----------------------------------------------------------------
This script only extracts the submesh and transfers field *values* onto it
-- it does not rebuild the domain-restriction ``SubDomain`` helpers
(:class:`playground_biaxial.GelFreeSurface`,
:class:`playground_biaxial.PillarInterior`) or decide the newly-cut gel
face's own hydraulic boundary condition. Both of those are Stage B's own
responsibility, once the transferred fields are reloaded on the actual
``CORE``-only mesh -- see ``playground_uniaxial_release.py``'s module
docstring, section 2, for that discussion.

.. warning::
    **Run this script without ``mpirun``.** ``main`` asserts
    ``dolfin.MPI.size(dolfin.MPI.comm_world) == 1`` and raises
    ``RuntimeError`` otherwise, specifically to catch an accidental
    ``mpirun -n P cut_to_core.py`` invocation early and loudly rather than
    silently reproducing the exact MPI-unsafety this script exists to avoid
    -- identical safeguard to the monophasic sibling's own.

.. warning::
    **Not yet verified against the actual devcontainer** (dolfin
    2019.2.0.dev0), for the same reason as the monophasic sibling's own
    ``cut_to_core.py``: this script's checkpoint round-trip has only been
    reasoned through against documented dolfin XDMF semantics and this
    codebase's own conventions, not executed. Run
    ``tests/unit/io/test_mesh_checkpoint_unit.py`` and
    ``tests/unit/io/test_mesh_transfer_unit.py`` first (in isolation), then
    the full ``playground_biaxial.py`` -> this script ->
    ``playground_uniaxial_release.py`` pipeline against a real Stage A
    output directory, before trusting it in a larger campaign.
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

import playground_porous_biaxial as stage_a  # noqa: E402
import playground_porous_uniaxial_release as stage_b  # noqa: E402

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

	Identical rationale to the monophasic sibling's own helper of the same
	name: :func:`fenicsoft.io.configure_environment` unconditionally deletes
	``results_folder``/``images_folder`` on rank 0, which would destroy
	Stage A's already-written checkpoints if called again here.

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

	Must run in serial (see the module docstring): reads Stage A's mesh
	fresh via :func:`fenicsoft.io.load_mesh_data`, which, run without
	``mpirun``, yields a genuine non-distributed ``dolfin.Mesh``.

	Args:
	    stage_a_inputs (playground_biaxial.UserInputs): Stage A's own
	        configuration (must match the run that produced the files on
	        disk: same ``project_prefix``, ``stem_mesh_name``, every field's
	        family/degree, and checkpoint file stems).

	Returns:
	    Tuple[dolfin.Mesh, dolfin.MeshFunction, dolfin.MeshFunction,
	    dolfin.Function, dolfin.Function, dolfin.Function, dolfin.Function]:
	    ``(mesh, domains_mf, boundaries_mf, u_s, f0, p_l, phi_c)`` -- the full
	    mesh, its cell/facet tags, and Stage A's converged displacement,
	    (possibly remodeled) fiber, liquid pressure, and cell fraction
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

	def _read_checkpoint(family: str, degree: int, stem: str, name: str, *, vector: bool) -> dolfin.Function:
		space_cls = dolfin.VectorFunctionSpace if vector else dolfin.FunctionSpace
		space = space_cls(mesh, family, degree)
		function = dolfin.Function(space)
		checkpoint_path = stage_a_paths.results_folder / f"{stem}.xdmf"
		if not checkpoint_path.exists():
			raise FileNotFoundError(
				f"Stage A checkpoint not found: {checkpoint_path}. Run playground_biaxial.py to completion first."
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
	f0 = _read_checkpoint(
		stage_a_inputs.fiber_family,
		stage_a_inputs.fiber_degree,
		stage_a_inputs.checkpoint_fiber_name,
		stage_a_inputs.fiber_name,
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

	return mesh, domains_mf, boundaries_mf, u_s, f0, p_l, phi_c


def build_core_submesh(
	mesh: dolfin.Mesh, domains_mf: dolfin.MeshFunction, boundaries_mf: dolfin.MeshFunction
) -> Tuple[dolfin.SubMesh, dolfin.MeshFunction, dolfin.MeshFunction]:
	"""Extract the CORE-only submesh and project the domain/boundary tags onto it.

	Identical to the monophasic sibling's own ``build_core_submesh`` -- only
	ever safe to call in serial (see the module docstring).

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

	Identical to the monophasic sibling's own ``transfer_displacement``.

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

	Identical to the monophasic sibling's own ``transfer_fiber_field`` --
	uses the exact cell-wise DG0 gather, not interpolation (see that
	function's own docstring for why).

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


def _transfer_p1_scalar(
	submesh: dolfin.SubMesh,
	stage_a_field: dolfin.Function,
	family: str,
	degree: int,
	name: str,
) -> dolfin.Function:
	r"""Transfer a :math:`P_1` scalar field (``p_l`` or ``Phi_c``) onto the CORE submesh.

	Uses the exact vertex-wise gather
	(:func:`fenicsoft.io.build_p1_gather_map` /
	:func:`fenicsoft.io.transfer_p1_field`) -- see the module docstring,
	section 1, for why this is both correct and sufficient here (no
	"previous value" needs separately carrying: ``problem.add_scalar_subsol``
	's ``init_fun`` path sets both ``func`` and ``func_old`` from this same
	transferred value, giving the correct zero-initial-rate restart).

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

	mesh, domains_mf, boundaries_mf, u_s, f0, p_l, phi_c = load_stage_a_solution(stage_a_inputs)
	submesh, sub_domains_mf, sub_boundaries_mf = build_core_submesh(mesh, domains_mf, boundaries_mf)

	transferred_u_s = transfer_displacement(submesh, u_s, stage_a_inputs)
	transferred_f0 = transfer_fiber_field(submesh, f0, stage_a_inputs)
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

	logging.getLogger(__name__).info(
		f"CORE submesh + transferred fields written to {stage_b_paths.mesh_folder}. "
		"Stage B (playground_uniaxial_release.py) can now be run, including under mpirun."
	)


if __name__ == "__main__":
	fenicsoft.io.configure_logging(0)
	cut()
