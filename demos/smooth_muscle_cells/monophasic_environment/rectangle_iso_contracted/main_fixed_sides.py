r"""Isotropic contraction of a cell-populated gel block clamped on two opposite faces.

Code author: Parsa Namazian, May 2026.

Block :math:`L_x \times L_y \times L_z`, homogeneous cell fraction :math:`\phi_c`, no cell transport. LEFT and RIGHT
are clamped, the other faces are traction-free: the stress concentrates near the clamps. :math:`P_{active}` is
ramped by :math:`P_{active,max}/n` per step over :math:`n` steps (default :math:`n = 5`, to 5000 Pa), then held.

.. image:: /_static/resources/rectangle_iso_contracted_fixed_sides_bcs.svg
	:alt: Block clamped on its LEFT and RIGHT faces, other faces traction-free
	:width: 70%
	:align: center

.. math::
	\Psi = \Psi_{NH}(\bar I_1;\ \mu) + \frac{\kappa}{2} (J - 1)^2, \qquad
	\boldsymbol\sigma_c = \frac{P_{active}(t)\,\phi_c}{1 + \lambda\phi_c}\,\mathbf I, \qquad
	R_u = \int_{\Omega_0} \mathbf P : \nabla\delta\mathbf u \,\mathrm dV = 0

with :math:`\mathbf P` the passive stress plus :math:`J\boldsymbol\sigma_c\mathbf F^{-T}`. Output (DG0): von Mises
stress :math:`\sigma_{VM} = \sqrt{\tfrac{3}{2}\,\mathbf s : \mathbf s}`,
:math:`\mathbf s = \operatorname{dev}\boldsymbol\sigma`.

Notes: ``parsa_namazian_internship_notes/``.
"""

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import dolfin
import dolfin_mech
from dolfin_mech.kinematics import Kinematics

from fenicsoft import integration, io
from fenicsoft.materials.cell.active.activation import ActivatedStep, configs_from_steps
from fenicsoft.materials.cell.active.iso import (
	ActivePowerConfig,
)
from fenicsoft.materials.cell.active.iso import (
	Constitutive as ActiveMaterial,
)
from fenicsoft.materials.cell.active.iso import (
	Parameters as ActiveParams,
)
from fenicsoft.materials.iso.neo_hooke import (
	Constitutive as NeoHookeMaterial,
)
from fenicsoft.materials.iso.neo_hooke import (
	Parameters as NeoHookeParams,
)
from fenicsoft.materials.volumetric import (
	QuadraticVolumetricPenalty,
	VolumetricPenaltyParameters,
)
from fenicsoft.mesh_geometries import (
	BoxGeometry,
	BoxMarker,
	BoxMeshGenerator,
	GmshKeys,
	MeshOptions,
)

# MPI Setup
comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)


@dataclass(frozen=True)
class UserInputs:
	r"""Inputs of the demo (SI units).

	Attributes:
	    project_prefix: Output root folder.
	    stem_name: Base name of the outputs.
	    stem_mesh_name: Base name of the mesh files.
	    regenerate_mesh: Regenerate the mesh even if it exists.
	    lx: :math:`L_x`.
	    ly: :math:`L_y`.
	    lz: :math:`L_z`.
	    min_char_length: Minimal mesh size.
	    max_char_length: Maximal mesh size.
	    young: :math:`E`.
	    poisson: :math:`\nu`.
	    phi_c: :math:`\phi_c`.
	    cil_coeff: :math:`\lambda`.
	    P_active: Maximal :math:`P_{active}` (reached at the end of the ramps).
	    n_ramps: Number :math:`n` of ramp steps (subcritical loading).
	    displacement_family: Element family of :math:`\mathbf u`.
	    displacement_name: Name of :math:`\mathbf u`.
	    displacement_degree: Degree of :math:`\mathbf u`.
	    foi_degree: Degree of the output fields.
	"""

	# File system
	project_prefix: Path = Path("./outputs_active_stress")
	stem_name: str = "contraction_active"
	stem_mesh_name: str = "box_mesh"
	regenerate_mesh: bool = True

	# Geometry
	lx: float = 1.0e-3
	ly: float = 1.0e-3
	lz: float = 1.0e-3
	min_char_length: float = 2.0e-4
	max_char_length: float = 2.0e-4

	# Material
	young: float = 50.0  # Pa
	poisson: float = 0.3

	# Cell
	phi_c: float = 0.8
	cil_coeff: float = 50.0
	P_active: float = 5000.0  # Pa
	n_ramps: int = 5

	# Function spaces
	displacement_family: str = "CG"
	displacement_name: str = "displacement"
	displacement_degree: int = 2
	foi_degree: int = 0


def main(user_inputs: UserInputs = UserInputs()) -> None:
	r"""Run the demo: mesh, problem, solve.

	Args:
	    user_inputs: Inputs.
	"""
	# Mesh
	sim_paths = io.configure_environment(
		user_inputs.project_prefix,
		user_inputs.stem_name,
	)
	mesh_file = sim_paths.mesh_folder / f"{user_inputs.stem_mesh_name}.msh"

	geometry_config = BoxGeometry(
		length=user_inputs.lx,
		width=user_inputs.ly,
		height=user_inputs.lz,
	)

	if not mesh_file.exists() or user_inputs.regenerate_mesh:
		msh_file = None
		if rank == 0:
			if sim_paths.mesh_folder.exists():
				shutil.rmtree(sim_paths.mesh_folder)
			sim_paths.mesh_folder.mkdir(parents=True, exist_ok=True)

			mesh_opts = MeshOptions(
				min_size=user_inputs.min_char_length,
				max_size=user_inputs.max_char_length,
				generate_quads=False,
				extra_opts={GmshKeys.TERMINAL: 0, GmshKeys.OPTIMIZE_NETGEN: 1},
			)
			with BoxMeshGenerator(geometry_config, mesh_opts, sim_paths.mesh_folder) as gen:
				msh_file = gen.generate(mesh_stem_name=user_inputs.stem_mesh_name)

			io.convert_msh_to_xdmf(msh_file, prune_z=False)
			logging.getLogger(__name__).info("Mesh generated.")

		comm.Barrier()
		msh_file = comm.bcast(msh_file, root=0)

	xdmf_base = sim_paths.mesh_folder / user_inputs.stem_mesh_name
	mesh, domains_mf, boundaries_mf, points_mf = io.mesh.load_mesh_data(xdmf_base)

	# Problem setup
	problem = initialise_problem(mesh, domains_mf, boundaries_mf, points_mf, user_inputs)

	# Material
	material = define_material(problem, user_inputs)

	# Boundary conds
	problem = set_boundary_conditions(problem, boundaries_mf)

	# Weak form
	problem = set_weak_form(problem, material, user_inputs)

	# FOIs
	problem = set_qois_fois(problem, material, user_inputs)

	# Solve
	solver = dolfin_mech.core.NonlinearSolver(
		problem=problem,
		parameters={"sol_tol": [1e-8], "n_iter_max": 50},
	)

	integrator = dolfin_mech.core.TimeIntegrator(
		problem=problem,
		solver=solver,
		parameters={
			"n_iter_for_accel": 4,
			"n_iter_for_decel": 16,
			"accel_coeff": 1.5,
			"decel_coeff": 1.5,
		},
		write_sol=str(sim_paths.results_base_name),  # type: ignore
	)

	integrator.integrate()
	integrator.close()


def build_steps(user_inputs: UserInputs) -> tuple[ActivatedStep, ...]:
	r""":math:`n` ramps of :math:`\Delta P = P_{active}/n` each (subcritical loading), then hold.

	Step :math:`k \in [0, n)`: :math:`P_{active}: k\,\Delta P \to (k + 1)\,\Delta P`; step :math:`n`: hold
	:math:`P_{active}`.

	Args:
	    user_inputs: Inputs (:math:`P_{active}`, :math:`n`).

	Returns:
	    The :math:`n + 1` steps with their :math:`P_{active}(t)`.
	"""
	n = user_inputs.n_ramps
	dp = user_inputs.P_active / n
	ramps = tuple(
		ActivatedStep(
			duration=0.2,
			init_dt=0.005,
			min_dt=0.0005,
			activation=ActivePowerConfig.ramp(ini=dp * k, fin=dp * (k + 1)),
		)
		for k in range(n)
	)
	hold = ActivatedStep(
		duration=0.5, init_dt=0.05, min_dt=0.005, activation=ActivePowerConfig.constant(value=user_inputs.P_active)
	)
	return (*ramps, hold)


def initialise_problem(
	mesh: dolfin.Mesh,
	domains_mf: dolfin.MeshFunction,
	boundaries_mf: dolfin.MeshFunction,
	points_mf: dolfin.MeshFunction,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	r"""Build the problem and its :math:`n + 1` steps (:math:`n` ramps, one hold).

	Args:
	    mesh: Mesh.
	    domains_mf: Cell markers.
	    boundaries_mf: Facet markers.
	    points_mf: Point markers.
	    user_inputs: Inputs.

	Returns:
	    Problem with the :math:`\mathbf u` subsol (CG2), kinematics and steps.
	"""
	problem = dolfin_mech.problems.Problem()
	problem.set_mesh(mesh, define_facet_normals=True)
	problem.set_measures(domains=domains_mf, boundaries=boundaries_mf, points=points_mf)

	problem.displacement_subsol = problem.add_vector_subsol(
		name=user_inputs.displacement_name,
		family=user_inputs.displacement_family,
		degree=user_inputs.displacement_degree,
	)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	problem.kinematics = Kinematics(
		U=problem.displacement_subsol.subfunc,
		U_old=problem.displacement_subsol.func_old,
	)

	problem.set_quadrature_degree(quadrature_degree=2)

	integration.add_steps(problem, build_steps(user_inputs))

	return problem


def define_material(problem: dolfin_mech.problems.Problem, user_inputs: UserInputs) -> Any:
	r"""Build the law: Neo-Hooke + volumetric penalty + isotropic cell prestress (:math:`n` ramps, hold).

	Args:
	    problem: Problem (kinematics, steps).
	    user_inputs: Inputs.

	Returns:
	    The composite law.
	"""
	young, poisson = user_inputs.young, user_inputs.poisson
	params_iso = NeoHookeParams.from_young_poisson(young=young, poisson=poisson)
	params_vol = VolumetricPenaltyParameters.from_young_poisson(young=young, poisson=poisson)

	mat_iso = NeoHookeMaterial(problem.kinematics, params_iso, name="collagen_iso")
	mat_vol = QuadraticVolumetricPenalty(problem.kinematics, params_vol, name="collagen_vol")

	active_params = ActiveParams(
		phi_c=dolfin.Constant(user_inputs.phi_c),  # type: ignore
		power_configs=configs_from_steps(build_steps(user_inputs)),
		simulation_steps=problem.steps,
		lmbda=user_inputs.cil_coeff,
	)
	mat_active = ActiveMaterial(problem.kinematics, active_params, name="active_cells")

	return mat_iso + mat_vol + mat_active


def set_boundary_conditions(
	problem: dolfin_mech.problems.Problem, boundaries_mf: dolfin.MeshFunction
) -> dolfin_mech.problems.Problem:
	r"""Apply :math:`\mathbf u = \mathbf 0` on LEFT and RIGHT at every step.

	Args:
	    problem: Problem.
	    boundaries_mf: Facet markers.

	Returns:
	    The problem.
	"""
	fixed_tags = [
		BoxMarker.LEFT,
		BoxMarker.RIGHT,
	]

	for step in range(len(problem.steps)):
		for tag in fixed_tags:
			problem.add_constraint(
				V=problem.displacement_subsol.fs,
				sub_domains=boundaries_mf,
				sub_domain_id=tag,
				val=[0.0, 0.0, 0.0],
				k_step=step,
			)

	return problem


def set_weak_form(
	problem: dolfin_mech.problems.Problem, material: Any, user_inputs: UserInputs
) -> dolfin_mech.problems.Problem:
	r"""Register :math:`R_u` at every step.

	Args:
	    problem: Problem.
	    material: Passive + active law.
	    user_inputs: Inputs.

	Returns:
	    The problem.
	"""
	from fenicsoft.operators.hyper_elasticity.pk1 import HyperElasticity

	for step in range(len(problem.steps)):
		op_mech = HyperElasticity(
			disp=problem.displacement_subsol.subfunc,
			disp_test=problem.displacement_subsol.dsubtest,
			material=material,
			measure=problem.dV,
			k_step=step,
		)
		problem.add_operator(op_mech, k_step=step)

	return problem


def set_qois_fois(
	problem: dolfin_mech.problems.Problem, material: Any, user_inputs: UserInputs
) -> dolfin_mech.problems.Problem:
	r"""Register :math:`\sigma_{VM}` (DG0).

	Args:
	    problem: Problem.
	    material: Law giving the Cauchy stress.
	    user_inputs: Inputs.

	Returns:
	    The problem.
	"""
	problem.set_foi_finite_elements_DG(degree=user_inputs.foi_degree)
	problem.set_foi_function_spaces()

	sigma = material.cauchy
	identity = dolfin.Identity(3)
	dev = sigma - (1.0 / 3.0) * dolfin.tr(sigma) * identity
	von_mises = dolfin.sqrt(3.0 / 2.0 * dolfin.inner(dev, dev))

	problem.add_foi(
		name="von_mises",
		expr=von_mises,
		fs=problem.sfoi_fs,
		update_type="project",
	)

	return problem


if __name__ == "__main__":
	io.configure_logging(rank)
	main(UserInputs())
	io.exit_now(0)
