r"""Serial-only mesh cut, porous demo: Stage A's full mesh -> Stage B's CORE-only submesh.

Standalone from the monophasic demo: builds its own submesh extraction and
field transfer directly from ``fenicsoft.io``, importing nothing from
``cut_to_core_spherical.py``. Run this without ``mpirun`` (``dolfin.SubMesh``
extraction is only safe in serial).

Transfers all five persistent Stage A fields onto the CORE-only submesh:

* :math:`\mathbf{u}_s,\ \theta,\ \varphi` -- unchanged from the monophasic
  demo's own transfer conventions (:math:`\mathbf{u}_s` and :math:`p_l` are
  CG, transferred by interpolation; :math:`\theta,\varphi` are DG0,
  transferred by an exact per-cell gather).
* :math:`p_l` -- CG, transferred the same way as :math:`\mathbf{u}_s`.
* :math:`\Phi_c` -- now CG too (see
  ``playground_biaxial_porous_spherical.py``'s own module docstring for why),
  so also transferred by interpolation, not the per-cell DG0 gather an
  earlier version of this module used.
"""

import logging
from typing import NamedTuple, Optional, Tuple

import dolfin

import fenicsoft
from fenicsoft.mesh_geometries.microtissue_pillars import MicrotissuePillarsMarker

from . import playground_biaxial_porous_spherical as stage_a
from . import playground_uniaxial_release_porous_spherical as stage_b

comm = dolfin.MPI.comm_world

_CORE_TAGS: Tuple[int, int] = (
	int(MicrotissuePillarsMarker.GEL_CORE),
	int(MicrotissuePillarsMarker.PILLAR_CORE),
)


class StageASolution(NamedTuple):
	"""A container for the mesh data and solution fields resulting from the Stage A solve.

	Attributes:
	    mesh (dolfin.Mesh): The computational domain.
	    domains_mf (dolfin.MeshFunction): Cell-wise domain markers for subregions (e.g., gel vs. pillars).
	    boundaries_mf (dolfin.MeshFunction): Facet-wise boundary markers for applying BCs.
	    u_s (dolfin.Function): The solid displacement field vector.
	    theta (dolfin.Function): The volumetric strain or related scalar field.
	    phi (dolfin.Function): The network/polymer volume fraction field.
	    p_l (dolfin.Function): The liquid/pore pressure field.
	    phi_c (dolfin.Function): The cellular volume fraction field.
	"""

	mesh: dolfin.Mesh
	domains_mf: dolfin.MeshFunction
	boundaries_mf: dolfin.MeshFunction
	u_s: dolfin.Function
	theta: dolfin.Function
	phi: dolfin.Function
	p_l: dolfin.Function
	phi_c: dolfin.Function


def _assert_serial_execution() -> None:
	"""Raise if run under ``mpirun -n P`` for ``P > 1`` (``dolfin.SubMesh`` is serial-only)."""
	if dolfin.MPI.size(comm) != 1:
		raise RuntimeError(
			"cut_to_core_porous_spherical.py must be run in serial (no mpirun): dolfin.SubMesh "
			"extraction across MPI ranks is not supported."
		)


def load_stage_a_solution(stage_a_inputs: stage_a.UserInputs) -> StageASolution:
	"""Reload Stage A's full mesh, tags, and all five checkpointed fields.

	Args:
	    stage_a_inputs (playground_biaxial_porous_spherical.UserInputs): Stage A's own configuration.

	Returns:
	    StageASolution: The full mesh, its tags, and Stage A's converged
	    ``(u_s, theta, phi, p_l, phi_c)`` fields, all defined on ``mesh``.

	Raises:
	    FileNotFoundError: If any checkpoint file is missing.
	"""
	stage_a_paths = fenicsoft.io.configure_environment(stage_a_inputs.project_prefix, stage_a_inputs.stem_name)

	mesh, domains_mf, boundaries_mf, _ = fenicsoft.io.load_mesh_data(
		stage_a_paths.mesh_folder / stage_a_inputs.stem_mesh_name
	)

	def _read(space: dolfin.FunctionSpace, stem: str, name: str) -> dolfin.Function:
		func = dolfin.Function(space)
		checkpoint = stage_a_paths.mesh_folder / f"{stem}.xdmf"
		if not checkpoint.exists():
			raise FileNotFoundError(
				f"Stage A checkpoint not found: {checkpoint}. Run playground_biaxial_porous_spherical.py first."
			)
		fenicsoft.io.read_function_checkpoint(func, checkpoint, name=name)
		return func

	disp_space = dolfin.VectorFunctionSpace(
		mesh, stage_a_inputs.displacement_family, stage_a_inputs.displacement_degree
	)
	u_s = _read(disp_space, stage_a_inputs.checkpoint_displacement_name, stage_a_inputs.displacement_name)

	theta_space = dolfin.FunctionSpace(mesh, stage_a_inputs.theta_family, stage_a_inputs.theta_degree)
	theta = _read(theta_space, stage_a_inputs.checkpoint_theta_name, stage_a_inputs.theta_name)

	phi_space = dolfin.FunctionSpace(mesh, stage_a_inputs.phi_family, stage_a_inputs.phi_degree)
	phi = _read(phi_space, stage_a_inputs.checkpoint_phi_name, stage_a_inputs.phi_name)

	pressure_degree = stage_a_inputs.displacement_degree - 1
	pressure_space = dolfin.FunctionSpace(mesh, stage_a_inputs.pressure_family, pressure_degree)
	p_l = _read(pressure_space, stage_a_inputs.checkpoint_pressure_name, stage_a_inputs.pressure_name)

	phic_space = dolfin.FunctionSpace(mesh, stage_a_inputs.cell_fraction_family, pressure_degree)
	phi_c = _read(phic_space, stage_a_inputs.checkpoint_cell_fraction_name, stage_a_inputs.cell_fraction_name)

	return StageASolution(mesh, domains_mf, boundaries_mf, u_s, theta, phi, p_l, phi_c)


def transfer_cg_field_by_interpolation(
	submesh: dolfin.Mesh, parent_field: dolfin.Function, family: str, degree: int, name: str
) -> dolfin.Function:
	"""Interpolate a CG field (u_s, p_l, or -- now -- Phi_c) from the full mesh onto the CORE submesh.

	Args:
	    submesh (dolfin.Mesh): The extracted CORE submesh.
	    parent_field (dolfin.Function): The Stage A field, defined on the full mesh.
	    family (str): FE family (``"CG"``).
	    degree (int): FE degree.
	    name (str): Name given to the returned field.

	Returns:
	    dolfin.Function: The field interpolated onto ``submesh``.
	"""
	if parent_field.ufl_shape:
		sub_space = dolfin.VectorFunctionSpace(submesh, family, degree)
	else:
		sub_space = dolfin.FunctionSpace(submesh, family, degree)
	transferred = dolfin.Function(sub_space)
	parent_field.set_allow_extrapolation(True)
	transferred.interpolate(parent_field)
	transferred.rename(name, name)
	return transferred


def transfer_dg0_field_by_gather(
	submesh: dolfin.Mesh, parent_field: dolfin.Function, family: str, degree: int, name: str
) -> dolfin.Function:
	"""Exact per-cell gather of a DG0 field (theta, phi) from the full mesh onto the CORE submesh.

	Uses the submesh's own parent-cell index map (built by
	:func:`fenicsoft.io.extract_submesh_by_tags`, stored as
	``submesh.data().array("parent_cell", submesh.topology().dim())`` by
	``dolfin.SubMesh``'s own convention) to copy each submesh cell's DG0 dof
	directly from its parent mesh cell -- exact, not an interpolation, since
	DG0 has one dof per cell with no inter-element coupling.

	Args:
	    submesh (dolfin.Mesh): The extracted CORE submesh.
	    parent_field (dolfin.Function): The Stage A field, defined on the full mesh.
	    family (str): FE family (``"DG"``).
	    degree (int): FE degree (``0``).
	    name (str): Name given to the returned field.

	Returns:
	    dolfin.Function: The field gathered onto ``submesh``.
	"""
	sub_space = dolfin.FunctionSpace(submesh, family, degree)
	transferred = dolfin.Function(sub_space)

	parent_cell_indices = submesh.data().array("parent_cell", submesh.topology().dim())
	sub_dofmap = sub_space.dofmap()
	parent_dofmap = parent_field.function_space().dofmap()

	parent_vec = parent_field.vector().get_local()
	local_vec = transferred.vector().get_local()
	for sub_cell_idx, parent_cell_idx in enumerate(parent_cell_indices):
		sub_dof = sub_dofmap.cell_dofs(sub_cell_idx)[0]
		parent_dof = parent_dofmap.cell_dofs(int(parent_cell_idx))[0]
		local_vec[sub_dof] = parent_vec[parent_dof]

	transferred.vector().set_local(local_vec)
	transferred.vector().apply("insert")
	transferred.rename(name, name)
	return transferred


def cut(
	stage_a_inputs: stage_a.UserInputs = stage_a.UserInputs(),
	stage_b_inputs: Optional["stage_b.UserInputs"] = None,
) -> None:
	"""Run the full serial cut, transferring all five converged Stage A fields.

	Args:
	    stage_a_inputs (playground_biaxial_porous_spherical.UserInputs): Stage A's configuration.
	    stage_b_inputs (playground_uniaxial_release_porous_spherical.UserInputs): Stage B's configuration.

	Raises:
	    RuntimeError: If run under ``mpirun -n P`` for ``P > 1``.
	    FileNotFoundError: If Stage A's outputs are missing.
	"""
	if stage_b_inputs is None:
		stage_b_inputs = stage_b.UserInputs()

	_assert_serial_execution()

	solution = load_stage_a_solution(stage_a_inputs)
	solution = load_stage_a_solution(stage_a_inputs)

	# Extract the submesh and domain (volume) tags
	submesh, sub_domains_mf = fenicsoft.io.extract_submesh_by_tags(solution.mesh, solution.domains_mf, tags=_CORE_TAGS)

	# Project the boundary (facet) tags onto the newly extracted submesh
	sub_boundaries_mf = fenicsoft.io.project_facet_tags(submesh, solution.boundaries_mf)

	pressure_degree = stage_a_inputs.displacement_degree - 1

	transferred_u_s = transfer_cg_field_by_interpolation(
		submesh,
		solution.u_s,
		stage_a_inputs.displacement_family,
		stage_a_inputs.displacement_degree,
		stage_b_inputs.displacement_name,
	)
	transferred_theta = transfer_dg0_field_by_gather(
		submesh, solution.theta, stage_a_inputs.theta_family, stage_a_inputs.theta_degree, stage_b_inputs.theta_name
	)
	transferred_phi = transfer_dg0_field_by_gather(
		submesh, solution.phi, stage_a_inputs.phi_family, stage_a_inputs.phi_degree, stage_b_inputs.phi_name
	)
	transferred_p_l = transfer_cg_field_by_interpolation(
		submesh, solution.p_l, stage_a_inputs.pressure_family, pressure_degree, stage_b_inputs.pressure_name
	)
	transferred_phi_c = transfer_cg_field_by_interpolation(
		submesh, solution.phi_c, stage_a_inputs.cell_fraction_family, pressure_degree, stage_b_inputs.cell_fraction_name
	)

	stage_b_paths = fenicsoft.io.configure_environment(stage_b_inputs.project_prefix, stage_b_inputs.stem_name)

	fenicsoft.io.write_submesh_to_xdmf(
		submesh, sub_domains_mf, sub_boundaries_mf, stage_b_paths.mesh_folder / stage_b_inputs.stem_mesh_name
	)
	for transferred, name, stem in (
		(transferred_u_s, stage_b_inputs.displacement_name, stage_b_inputs.checkpoint_displacement_name),
		(transferred_theta, stage_b_inputs.theta_name, stage_b_inputs.checkpoint_theta_name),
		(transferred_phi, stage_b_inputs.phi_name, stage_b_inputs.checkpoint_phi_name),
		(transferred_p_l, stage_b_inputs.pressure_name, stage_b_inputs.checkpoint_pressure_name),
		(transferred_phi_c, stage_b_inputs.cell_fraction_name, stage_b_inputs.checkpoint_cell_fraction_name),
	):
		fenicsoft.io.write_function_checkpoint(transferred, stage_b_paths.mesh_folder / f"{stem}.xdmf", name=name)

	logging.getLogger(__name__).info(
		f"CORE submesh + transferred fields (u_s, theta, phi, p_l, phi_c) written to {stage_b_paths.mesh_folder}. "
		"Stage B (playground_uniaxial_release_porous_spherical.py) can now be run, including under mpirun."
	)


if __name__ == "__main__":
	fenicsoft.io.configure_logging(0)
	cut()
