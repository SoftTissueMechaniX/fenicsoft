r"""Transverse gradient :math:`g \in [0, 1]` across the cornea, from its bottom face (0) to its top face (1).

Linear gradient, solution of a Laplace problem (``DarcyGradient`` with :math:`\mathbf K = \mathbf I`):

.. math::
	R_g = \int_{\Omega} \nabla g \cdot \nabla \delta g \,\mathrm dV = 0, \qquad g = 0 \text{ on BOTTOM}, \quad
	g = 1 \text{ on TOP}

.. image:: /_static/resources/cornea_gradient_linear.png
	:align: center
	:alt: Cut of the cornea geometry with a linear gradient
	:width: 600px

Square gradient :math:`g^2`:

.. image:: /_static/resources/cornea_gradient_square.png
	:align: center
	:alt: Cut of the cornea geometry with a square gradient
	:width: 600px

Exponential gradient :math:`(e^{g} - 1)/(e - 1)`:

.. image:: /_static/resources/conrea_gradient_exponential.png
	:align: center
	:alt: Cut of the cornea geometry with a exponential gradient
	:width: 600px
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

import dolfin
import dolfin_mech

import fenicsoft
from fenicsoft.mesh_geometries import (
	Bicone,
	CorneaGeometry,
	CorneaMarker,
	CorneaMeshGenerator,
	GmshKeys,
	MeshOptions,
)


@dataclass(slots=True, frozen=True)
class UserInputs:
	r"""Inputs of the demo.

	Attributes:
	    project_prefix: Output root folder.
	    stem_name: Base name of the outputs.
	    stem_mesh_name: Base name of the mesh files.
	    geometry: Cornea geometry.
	    mesh_min_size: Minimal mesh size.
	    mesh_max_size: Maximal mesh size.
	    gradient_family: Element family of :math:`g`.
	    gradient_name: Name of :math:`g`.
	    gradient_degree: Degree of :math:`g`.
	    foi_degree: Degree of the output fields.
	    square_gradient_name: Name of :math:`g^2`.
	    exponential_gradient_name: Name of the exponential gradient.
	    step: Single pseudo-time step (duration, increments).
	    top_val: :math:`g` on TOP.
	    bottom_val: :math:`g` on BOTTOM.
	    solver_parameters: Newton parameters.
	    integrator_parameters: Adaptive time-stepping parameters.
	"""

	project_prefix: Path = Path("outputs")
	stem_name: str = "cornea"
	stem_mesh_name: str = "cornea_mesh"

	geometry: CorneaGeometry = field(
		default_factory=lambda: CorneaGeometry(
			bicone_bot=Bicone(6.5, 5.8, -0.85, -0.65),
			bicone_top=Bicone(7.5, 6.8, -0.7, -0.9),
			a0=11 / 2,
			b0=5,
			a1=11.85 / 2,
			b1=5.25,
			spacing=0.581,
		)
	)
	mesh_min_size: float = 0.20
	mesh_max_size: float = 0.25

	gradient_family: str = "CG"
	gradient_name: str = "LinearGradient"
	gradient_degree: int = 2
	foi_degree: int = 0
	square_gradient_name: str = "SquareGradient"
	exponential_gradient_name: str = "ExponentialGradient"

	step: fenicsoft.integration.Step = fenicsoft.integration.Step(duration=1.0, init_dt=1.0, min_dt=1.0)
	top_val: float = 1.0
	bottom_val: float = 0.0

	solver_parameters: Dict[str, Any] = field(
		default_factory=lambda: {
			"sol_tol": [1e-6],
			"n_iter_max": 32,
		}
	)

	integrator_parameters: Dict[str, Any] = field(
		default_factory=lambda: {
			"n_iter_for_accel": 4,
			"n_iter_for_decel": 16,
			"accel_coeff": 2.0,
			"decel_coeff": 2.0,
		}
	)


def normalised_function(x: Any, f: Any):
	r"""Rescale :math:`f` so that :math:`[0, 1] \mapsto [0, 1]`.

	.. math::
		f_{norm}(x) = \frac{f(x) - f(0)}{f(1) - f(0)}

	Args:
	    x: Argument (UFL or float).
	    f: Function, e.g. ``dolfin.exp``.

	Returns:
	    :math:`f_{norm}(x)`.
	"""
	return (f(x) - f(0)) / (f(1) - f(0))


def main():
	r"""Run the demo: mesh, Laplace problem, output of the three gradients."""
	user_inputs = UserInputs()

	mesh_options = MeshOptions(
		min_size=user_inputs.mesh_min_size,
		max_size=user_inputs.mesh_max_size,
		extra_opts={
			GmshKeys.OPTIMIZE_NETGEN: 1,  # Legacy format
		},
	)

	simulation_paths = fenicsoft.io.configure_environment(user_inputs.project_prefix, user_inputs.stem_name)

	with CorneaMeshGenerator(user_inputs.geometry, mesh_options, simulation_paths.mesh_folder) as generator:
		msh_file = generator.generate(user_inputs.stem_mesh_name)

	fenicsoft.io.convert_msh_to_xdmf(msh_file)

	mesh, domains, boundaries, points = fenicsoft.io.load_mesh_data(
		simulation_paths.mesh_folder / user_inputs.stem_mesh_name
	)

	problem = dolfin_mech.problems.Problem()

	problem.set_mesh(mesh=mesh, define_facet_normals=True)
	problem.set_measures(domains=domains, boundaries=boundaries, points=points)

	problem.gradient_subsol = problem.add_scalar_subsol(
		name=user_inputs.gradient_name, family=user_inputs.gradient_family, degree=user_inputs.gradient_degree
	)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	problem.set_quadrature_degree(None)
	problem.set_foi_finite_elements_DG(user_inputs.foi_degree)
	problem.set_foi_function_spaces()

	fenicsoft.integration.add_step(problem, user_inputs.step)

	problem.add_operator(
		fenicsoft.operators.DarcyGradient(
			function=problem.gradient_subsol.subfunc,
			test=problem.gradient_subsol.dsubtest,
			conductivity=dolfin.Identity(3),
			dx=problem.dV,
		)
	)

	problem.add_constraint(
		V=problem.gradient_subsol.fs,
		sub_domains=boundaries,
		sub_domain_id=CorneaMarker.TOP,
		val=user_inputs.top_val,
	)

	problem.add_constraint(
		V=problem.gradient_subsol.fs,
		sub_domains=boundaries,
		sub_domain_id=CorneaMarker.BOTTOM,
		val=user_inputs.bottom_val,
	)

	# Square gradient
	problem.add_foi(
		expr=problem.gradient_subsol.subfunc**2,
		fs=problem.sol_fs,
		name=user_inputs.square_gradient_name,
	)

	# Exponential Gradient.
	problem.add_foi(
		expr=normalised_function(problem.gradient_subsol.subfunc, dolfin.exp),
		fs=problem.sol_fs,
		name=user_inputs.exponential_gradient_name,
	)

	integrator = dolfin_mech.core.TimeIntegrator(
		problem=problem,
		solver=dolfin_mech.core.NonlinearSolver(
			problem=problem,
			parameters=user_inputs.solver_parameters,
		),
		parameters=user_inputs.integrator_parameters,
		print_sta=str(simulation_paths.outputs_base_name),  # type:ignore
		write_qois=str(simulation_paths.results_base_name),  # type:ignore
		write_sol=str(simulation_paths.results_base_name),  # type:ignore
	)

	try:
		integrator.integrate()
	finally:
		integrator.close()  # flush and release the results XDMF/HDF5 and the .dat files


if __name__ == "__main__":
	main()
	fenicsoft.io.exit_now(0)
