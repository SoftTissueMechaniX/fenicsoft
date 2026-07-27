r"""Active Stress Contraction Simulation.

Code Author: Parsa Namazian, 2026

This module provides a reference implementation of a finite-strain hyperelastic
simulation for a cell-populated collagen hydrogel. It is designed to isolate the
mechanical effects of active stress generation within a homogeneous medium,
subjected to isotropic active contraction without external mechanical loading.

To study the unconstrained contraction of the medium, the boundaries are treated
as free surfaces. Rigid body motion is explicitly removed using a 3-2-1 pointwise
kinematic constraint approach.

Problem Description
-------------------
The computational domain consists of a rectangular collagen block of dimensions
:math:`L_x \times L_y \times L_z`. A spatially homogeneous distribution of active
cells is assumed, meaning no biological transport, remodeling, or cell population
evolution equations are included.

The loading protocol consists of two sequential phases:

1. **Ramp phase (0.0 to 0.5 s):** Active stress gradually increases from zero to
   its maximum prescribed value, :math:`P_{active}`.
2. **Hold phase (0.5 to 1.0 s):** Active stress remains constant to observe the
   equilibrium contracted state.

Strong Form & Kinematics
------------------------
The simulation is formulated as a nonlinear finite deformation problem. The
deformation kinematics are defined by the mapping from the reference configuration
:math:`\mathbf{X}` to the current configuration :math:`\mathbf{x}` via the
displacement field :math:`\mathbf{u}`:

.. math::
   \mathbf{x} = \mathbf{X} + \mathbf{u}

The deformation gradient tensor is given by:

.. math::
   \mathbf{F} = \mathbf{I} + \nabla_X \mathbf{u}

Neglecting inertial terms (quasi-static assumption) and in the absence of body
forces, the spatial equilibrium equation is:

.. math::
   \nabla_x \cdot \boldsymbol{\sigma} = \mathbf{0}

where :math:`\boldsymbol{\sigma}` is the total Cauchy stress tensor.

Constitutive Model
------------------
The material is modeled with a total strain energy density composed of passive
and active contributions.

**1. Passive Hyperelasticity:**
The passive collagen matrix is split into isochoric and volumetric parts:

.. math::
   W_{passive} = W_{iso}(\bar{I}_1) + W_{vol}(J)

* **Isochoric:** A Neo-Hookean model governed by the shear modulus :math:`\mu`.
* **Volumetric:** A quadratic penalty formulation governed by the bulk modulus
  :math:`\kappa`, enforcing near-incompressibility based on the Poisson ratio.

**2. Active Cell Stress:**
Cell-induced contractility is introduced as an active stress contribution. The
magnitude of the isotropic active stress is dependent on the cell volume
fraction :math:`\phi_c`, the cell interaction parameter :math:`\lambda`, and
the maximum active stress :math:`P_{active}`.

Weak Form
---------
The governing equilibrium equation is derived from the principle of virtual work
and solved in the reference configuration.

**Momentum Balance:**

.. math::
   \mathcal{R}_u = \int_{\Omega_0} \mathbf{P} : \nabla_X (\delta \mathbf{u}) \, d\Omega_0 = 0

where :math:`\mathbf{P}` is the first Piola-Kirchhoff stress tensor and
:math:`\delta \mathbf{u}` is the virtual displacement field. Both the nonlinear
residual and tangent operators are assembled for the monolithic Newton solver.

Boundary Conditions
-------------------
To allow free volumetric contraction while preventing numerical singularities
due to rigid body modes (translations and rotations), a specific set of
pointwise constraints (3-2-1 method) is applied:

* **Point A (Origin, X=(0, 0, 0):** Fixed in X, Y, Z (eliminates all translations).
* **Point B (X-axis, X=(Lx,0,0)):** Fixed in Y, Z (eliminates rotations around Y and Z axes).
* **Point C (Y-axis, X=(0,Ly,0)):** Fixed in Z (eliminates rotation around the X axis).

All other exterior facets are traction-free.

Postprocessing
--------------
Following convergence of the displacement field, the Cauchy stress tensor
:math:`\boldsymbol{\sigma}` is computed. The deviatoric stress is isolated:

.. math::
   \mathbf{s} = \boldsymbol{\sigma} - \frac{1}{3} \text{tr}(\boldsymbol{\sigma}) \mathbf{I}

and the Von Mises stress is evaluated and projected into a Discontinuous
Galerkin (DG0) space for visualization:

.. math::
   \sigma_{VM} = \sqrt{\frac{3}{2} (\mathbf{s} : \mathbf{s})}

"""

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import dolfin
import dolfin_mech
from dolfin_mech.kinematics import Kinematics

from fenicsoft import io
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
	BoxMeshGenerator,
	GmshKeys,
	MeshOptions,
)

# MPI Setup
comm = dolfin.MPI.comm_world
rank = dolfin.MPI.rank(comm)


@dataclass(frozen=True)
class UserInputs:
	r"""Configuration dataclass for the active stress contraction simulation.

	This immutable dataclass encapsulates all user-defined parameters required
	to run the simulation. It centralizes file system paths, geometric dimensions,
	mesh discretization sizes, material properties, and cellular activity variables.

	Attributes:
		project_prefix : pathlib.Path
			The root directory where all simulation outputs and meshes will be saved.
		stem_name : str
			The base name used for generating result folders and output files.
		stem_mesh_name : str
			The base name used for generating the Gmsh mesh files.
		regenerate_mesh : bool
			If True, forces the regeneration of the mesh even if the mesh file already exists.
		lx : float
			Length of the computational domain in the X-direction (meters).
		ly : float
			Width of the computational domain in the Y-direction (meters).
		lz : float
			Height of the computational domain in the Z-direction (meters).
		min_char_length : float
			Minimum characteristic element size for Gmsh (meters).
		max_char_length : float
			Maximum characteristic element size for Gmsh (meters).
		young : float
			Young's modulus of the passive collagen matrix in Pascals (Pa).
		poisson : float
			Poisson's ratio of the passive collagen matrix, governing compressibility.
		phi_c : float
			Volume fraction of the active cells within the medium (:math:`\phi_c`).
		cil_coeff : float
			Cell interaction parameter regulating active stress (:math:`\lambda`).
		P_active : float
			Maximum magnitude of the active isotropic contraction stress in Pascals (Pa).
		displacement_family : str
			Finite element family (e.g. "CG", "DG") for the displacement subsol.
		displacement_name : str
			Name given to the displacement subsol.
		displacement_degree : int
			Polynomial degree for the displacement field.
		foi_degree : int
			Polynomial degree for the fields of interests (foi).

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
	min_char_length: float = 2.0e-04
	max_char_length: float = 2.0e-04

	# Material
	young: float = 50.0  # Pa
	poisson: float = 0.45

	# Cell
	phi_c: float = 0.8
	cil_coeff: float = 50.0
	P_active: float = 1000.0  # Pa

	# Function spaces
	displacement_family: str = "CG"
	displacement_name: str = "displacement"
	displacement_degree: int = 2
	foi_degree: int = 0


def main(user_inputs: UserInputs = UserInputs()) -> None:
	"""Executes the active stress contraction simulation pipeline.

	This function acts as the primary orchestrator for the simulation. It handles
	environment setup, mesh generation (via Gmsh) or loading, and the sequential
	assembly of the finite element problem including materials, boundary conditions,
	and weak forms. Finally, it initializes the nonlinear solver and time integrator
	to compute the solution over the prescribed time steps.

	Args:
		user_inputs : UserInputs, optional
			A dataclass instance containing all geometric, material, cellular, and
			file system parameters. Defaults to the base UserInputs configuration.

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

	# Boundary conds (UPDATED: passing user_inputs)
	problem = set_boundary_conditions(problem, boundaries_mf, user_inputs)

	# Weak form
	problem = set_weak_form(problem, material, user_inputs)

	# FOIs
	problem = set_qois_fois(problem, material, user_inputs)

	# Solve
	solver = dolfin_mech.core.NonlinearSolver(
		problem=problem,
		parameters={"sol_tol": [1e-8], "n_iter_max": 20},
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


def initialise_problem(
	mesh: dolfin.Mesh,
	domains_mf: dolfin.MeshFunction,
	boundaries_mf: dolfin.MeshFunction,
	points_mf: dolfin.MeshFunction,
	user_inputs: UserInputs,
) -> dolfin_mech.problems.Problem:
	"""Initializes the finite element problem, function spaces, and kinematics.

	Configures a continuous Galerkin (CG) function space of degree 2 for the
	displacement field. It also sets up the kinematic mapping between the reference
	and current configurations, and defines the temporal loading protocol
	(a ramp phase followed by a hold phase).

	Args:
		mesh : dolfin.Mesh
			The computational mesh representing the domain.
		domains_mf : dolfin.MeshFunction
			Mesh function marking volumetric subdomains.
		boundaries_mf : dolfin.MeshFunction
			Mesh function marking boundary facets.
		points_mf : dolfin.MeshFunction
			Mesh function marking specific vertices/points.
		user_inputs : UserInputs
			Dataclass containing simulation configuration parameters.

	Returns:
		dolfin_mech.problems.Problem
			The initialized FEniCS mechanical problem object.

	"""
	problem = dolfin_mech.problems.Problem()
	problem.set_mesh(mesh, define_facet_normals=True)
	problem.set_measures(domains=domains_mf, boundaries=boundaries_mf, points=points_mf)

	# Displacement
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

	problem.add_step(Deltat=0.5, dt_ini=0.01, dt_min=0.001)  # ramp
	problem.add_step(Deltat=0.5, dt_ini=0.05, dt_min=0.005)  # hold

	return problem


def define_material(problem: dolfin_mech.problems.Problem, user_inputs: UserInputs) -> Any:
	"""Constructs the hyperelastic and active constitutive material model.

	The total strain energy is composed of three parts:

	1. An isochoric passive response (Neo-Hookean).
	2. A volumetric penalty (Quadratic) to enforce near-incompressibility based
	   on the prescribed Poisson ratio.
	3. An active stress response simulating isotropic cellular contraction.

	Args:
		problem : dolfin_mech.problems.Problem
			The initialized mechanical problem containing kinematics and step data.
		user_inputs : UserInputs
			Dataclass containing material parameters (Young's modulus, Poisson ratio,
			active stress magnitude, etc.).

	Returns:
		Constitutive
			The combined constitutive material model object.

	"""
	young = user_inputs.young
	poisson = user_inputs.poisson
	mu = young / (2.0 * (1.0 + poisson))

	params_iso = NeoHookeParams.from_shear_modulus(mu=mu)
	params_vol = VolumetricPenaltyParameters.from_young_poisson(young=young, poisson=poisson)

	mat_iso = NeoHookeMaterial(problem.kinematics, params_iso, name="collagen_iso")
	mat_vol = QuadraticVolumetricPenalty(problem.kinematics, params_vol, name="collagen_vol")

	# phi_c is constant — no transport equation needed
	active_params = ActiveParams(
		phi_c=dolfin.Constant(user_inputs.phi_c),  # type: ignore
		power_configs=[
			ActivePowerConfig.ramp(k_step=0, ini=0.0, fin=user_inputs.P_active),
			ActivePowerConfig.constant(k_step=1, value=user_inputs.P_active),
		],
		simulation_steps=problem.steps,
		lmbda=user_inputs.cil_coeff,
	)
	mat_active = ActiveMaterial(problem.kinematics, active_params, name="active_cells")

	return mat_iso + mat_vol + mat_active


def set_boundary_conditions(
	problem: dolfin_mech.problems.Problem, boundaries_mf: dolfin.MeshFunction, user_inputs: UserInputs
) -> dolfin_mech.problems.Problem:
	"""Applies pointwise constraints to eliminate rigid body motion.

	Implements a 3-2-1 kinematic constraint method on three specific corner points
	of the block. This setup allows the rectangular domain to contract freely
	in all directions due to active stresses without artificially restricting
	the displacement at boundary faces.

	* Point A (0, 0, 0): Fixed in X, Y, Z.
	* Point B (lx, 0, 0): Fixed in Y, Z.
	* Point C (0, ly, 0): Fixed in Z.

	Args:
		problem : dolfin_mech.problems.Problem
			The mechanical problem where constraints will be added.
		boundaries_mf : dolfin.MeshFunction
			Mesh function for boundaries.
		user_inputs : UserInputs
			Dataclass containing the domain dimensions to locate the boundary points.

	Returns:
		dolfin_mech.problems.Problem
			The updated problem object with boundary conditions applied.

	"""
	# Define the three points based on your geometry
	lx, ly, _ = user_inputs.lx, user_inputs.ly, user_inputs.lz
	tol = 1e-7

	# 1. Point A: Origin (0, 0, 0)
	class PointA(dolfin.SubDomain):  # type: ignore
		def inside(self, x, on_boundary):  # type: ignore
			return dolfin.near(x[0], 0.0, tol) and dolfin.near(x[1], 0.0, tol) and dolfin.near(x[2], 0.0, tol)

	# 2. Point B: Point on X-axis (lx, 0, 0)
	class PointB(dolfin.SubDomain):  # type: ignore
		def inside(self, x, on_boundary):  # type: ignore
			return dolfin.near(x[0], lx, tol) and dolfin.near(x[1], 0.0, tol) and dolfin.near(x[2], 0.0, tol)

	# 3. Point C: Point on Y-axis (0, ly, 0)
	class PointC(dolfin.SubDomain):  # type: ignore
		def inside(self, x, on_boundary):  # type: ignore
			return dolfin.near(x[0], 0.0, tol) and dolfin.near(x[1], ly, tol) and dolfin.near(x[2], 0.0, tol)

	pt_a = PointA()
	pt_b = PointB()
	pt_c = PointC()

	for step in range(len(problem.steps)):
		# 3 DOFs at Point A: Fix X, Y, Z
		problem.add_constraint(
			V=problem.displacement_subsol.fs, sub_domain=pt_a, val=[0.0, 0.0, 0.0], k_step=step, method="pointwise"
		)

		# 2 DOFs at Point B: Fix Y, Z
		problem.add_constraint(
			V=problem.displacement_subsol.fs.sub(1),  # Y
			sub_domain=pt_b,
			val=0.0,
			k_step=step,
			method="pointwise",
		)
		problem.add_constraint(
			V=problem.displacement_subsol.fs.sub(2),  # Z
			sub_domain=pt_c,
			val=0.0,
			k_step=step,
			method="pointwise",
		)

		# 1 DOF at Point C: Fix Z
		problem.add_constraint(
			V=problem.displacement_subsol.fs.sub(2),  # Z
			sub_domain=pt_c,
			val=0.0,
			k_step=step,
			method="pointwise",
		)

	return problem


def set_weak_form(
	problem: dolfin_mech.problems.Problem, material: Any, user_inputs: UserInputs
) -> dolfin_mech.problems.Problem:
	r"""Assembles the variational weak form of the equilibrium equation.

	Defines the virtual work equation for the hyperelastic material using the
	first Piola-Kirchhoff stress tensor :math:`\mathbf{P}`. The operator is
	added to all simulation steps to assemble the nonlinear residual and tangent
	matrices for the Newton solver.

	Args:
		problem : dolfin_mech.problems.Problem
			The mechanical problem containing the test and trial functions.
		material : Constitutive
			The combined constitutive material model.
		user_inputs : UserInputs
			Dataclass containing simulation configurations.

	Returns:
		dolfin_mech.problems.Problem
			The updated problem object with the mechanical operator added.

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
	r"""Configures Fields of Interest (FOIs) for postprocessing.

	Calculates the Cauchy stress tensor :math:`\boldsymbol{\sigma}`, extracts
	its deviatoric component :math:`\mathbf{s}`, and computes the Von Mises
	stress. The resulting scalar field is projected onto a degree 0
	Discontinuous Galerkin (DG0) function space for visualization.

	Args:
		problem : dolfin_mech.problems.Problem
			The mechanical problem object to attach the FOI to.
		material : Constitutive
			The material model used to extract the Cauchy stress tensor.
		user_inputs : UserInputs
			Dataclass containing simulation configurations.

	Returns:
		dolfin_mech.problems.Problem
			The updated problem object containing the projection expression.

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
