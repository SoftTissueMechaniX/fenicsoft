r"""Default push-cornea problem: displacement, BCs, pressure loading, QOIs (no material).

Cornea held on its WALL (blue), pressure :math:`P` on its BOTTOM face (red), apex displacement monitored (green):

.. image:: /_static/resources/push_cornea_diagram.svg
	:alt: Cornea held on its wall, pressure on its bottom face, apex displacement monitored
	:width: 100%
	:align: center

.. math::
	R_u = \int_{\Omega_0} \mathbf P : \nabla\delta\mathbf u \,\mathrm dV
	      + \int_{\Gamma_{bot}} P\, J \mathbf F^{-T} \mathbf N \cdot \delta\mathbf u \,\mathrm dS = 0
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Dict

import dolfin_mech
from dolfin_mech.problems import Problem

import fenicsoft
from fenicsoft.mesh_geometries import CorneaMarker

project_root = str(Path(__file__).resolve().parents[4])
if project_root not in sys.path:
	sys.path.insert(0, project_root)


if TYPE_CHECKING:
	from demos.applications.push_cornea.src.user_inputs import UserInputs  # isort: skip # noqa: E402


def initialize_default_problem(
	_material_parameters: Dict[str, float],
	xdmf_base_filepath: Path,
	user_inputs: UserInputs,
) -> Problem:
	r"""Build the :math:`\mathbf u` problem without its material operator.

	:math:`\mathbf u = \mathbf 0` on WALL; pressure :math:`P` ramped from 0 to ``pressure_final`` on BOTTOM in one step.
	FOIs: :math:`\mathbf F, J, \mathbf C, \mathbf E, \bar I_C - 3`. QOIs: apex :math:`u_z` at
	:math:`(0, 0, \text{spacing})`, :math:`P`.

	Args:
	    _material_parameters: Unused (common constructor signature).
	    xdmf_base_filepath: Base path of the mesh files.
	    user_inputs: Inputs.

	Returns:
	    The problem.
	"""
	mesh, domains, boundaries, points = fenicsoft.io.load_mesh_data(xdmf_base_filepath)

	# "Exploding" the dolfin_mech.problems.Hyperelasticity to be able to use the in_house version of `material_factory`
	problem = dolfin_mech.problems.Problem()

	problem.set_mesh(mesh=mesh, define_facet_normals=True)
	problem.set_measures(domains=domains, boundaries=boundaries, points=points)

	problem.displacement_subsol = problem.add_vector_subsol(
		name=user_inputs.displacement_name,
		family=user_inputs.displacement_family,
		degree=user_inputs.displacement_degree,
	)

	problem.set_solution_finite_element()
	problem.set_solution_function_space()
	problem.set_solution_functions()

	problem.set_quadrature_degree(user_inputs.quadrature_degree)
	problem.set_foi_finite_elements_DG(user_inputs.foi_degree)
	problem.set_foi_function_spaces()

	problem.kinematics = dolfin_mech.kinematics.Kinematics(
		U=problem.displacement_subsol.subfunc, U_old=problem.displacement_subsol.func_old, Q_expr=problem.Q_expr
	)
	problem.add_foi(expr=problem.kinematics.F, fs=problem.mfoi_fs, name="F")
	problem.add_foi(expr=problem.kinematics.J, fs=problem.sfoi_fs, name="J")
	problem.add_foi(expr=problem.kinematics.C, fs=problem.mfoi_fs, name="C")
	problem.add_foi(expr=problem.kinematics.E, fs=problem.mfoi_fs, name="E")
	problem.add_foi(expr=(problem.kinematics.IC_bar - 3), fs=problem.sfoi_fs, name="IC_bar - 3")

	step = problem.add_step(
		Deltat=user_inputs.nb_steps,
		dt_ini=1.0,
	)

	problem.add_constraint(
		V=problem.displacement_subsol.fs,
		sub_domains=boundaries,
		sub_domain_id=CorneaMarker.WALL,
		val=[0.0, 0.0, 0.0],
	)

	pressure_operator = problem.add_surface_pressure_loading_operator(
		measure=problem.dS(int(CorneaMarker.BOTTOM)),
		P_ini=0.0,
		P_fin=user_inputs.pressure_final,
		k_step=step,
	)

	problem.displacement_subsol.subfunc.set_allow_extrapolation(True)

	problem.add_qoi(
		name="apex_displacement",
		expr=problem.displacement_subsol.subfunc[2],
		point=[0, 0, user_inputs.geometry.spacing],
		update_type="direct",
	)

	problem.add_qoi(
		name="internal_pressure",
		expr=pressure_operator.tv_P.val,
		update_type="direct",
	)

	return problem
