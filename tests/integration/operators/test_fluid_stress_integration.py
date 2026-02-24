"""Integration tests for the FluidStress operator assembly.

Validates the numerical consistency between PK1 and PK2 formulations
under simple deformation states.
"""

import dolfin
import pytest
from dolfin_mech.kinematics import Kinematics

from rosaly_hydrogels.operators.fluid_stress import FluidStress


def test_fluid_stress_assembly_equivalence() -> None:
	"""Verify that PK1 and PK2 formulations yield the same result at rest.

	Under zero displacement (F=I, J=1, C_inv=I), both formulations
	should produce an identical internal force vector for a given pressure.
	"""
	# 1. Setup
	mesh = dolfin.UnitCubeMesh(2, 2, 2)
	v_space = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	p_space = dolfin.FunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_space)  # Zero displacement
	p = dolfin.interpolate(dolfin.Constant(10.0), p_space)  # 10 Pa pressure
	v = dolfin.TestFunction(v_space)
	dx = dolfin.Measure("dx", domain=mesh)

	kin = Kinematics(u)

	# 2. Compute PK1 Residual
	op_pk1 = FluidStress(kin, p, u, v, dx, formulation="PK1")
	res_pk1 = dolfin.assemble(op_pk1.res_form)

	# 3. Compute PK2 Residual
	op_pk2 = FluidStress(kin, p, u, v, dx, formulation="PK2")
	res_pk2 = dolfin.assemble(op_pk2.res_form)

	# 4. Compare norms of the resulting force vectors
	assert pytest.approx(res_pk1.norm("l2")) == res_pk2.norm("l2")

	# The pressure is uniform and the domain is symmetric;
	# internal forces should sum to zero globally but have local components.
	assert res_pk1.norm("l2") > 0


def test_fluid_stress_directionality() -> None:
	"""Verify that positive pressure induces a 'compressive' residual.

	In a weak form, the internal residual is R = - Integral( stress : grad_test ).
	For p > 0, the fluid stress is -pI. We verify the sign logic.
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_space = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	u = dolfin.Function(v_space)
	p = dolfin.Constant(1.0)

	# Test function that represents a uniform expansion: v = x
	v_expr = dolfin.Expression(("x[0]", "x[1]", "x[2]"), degree=1)
	v_test = dolfin.TestFunction(v_space)

	op = FluidStress(Kinematics(u), p, u, v_test, dolfin.Measure("dx", domain=mesh))

	# Assemble and perform inner product with the expansion field
	# Replace test function with our expansion expression
	expansion_v = dolfin.interpolate(v_expr, v_space)
	work_done = dolfin.assemble(dolfin.action(op.res_form, expansion_v))

	# For p=1, J=1, F=I: R = -Integral( 1.0 * I : I ) = -Integral(3) = -3.0
	assert pytest.approx(work_done) == -3.0
