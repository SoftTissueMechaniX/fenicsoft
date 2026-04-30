"""Unit tests for the Ogden Volumetric Penalty material law."""

import math
from unittest.mock import MagicMock, patch

import dolfin
import pytest
from dolfin_mech.kinematics import Kinematics

from rosaly_hydrogels.materials.volumetric import (
	OgdenVolumetricPenalty,
	VolumetricPenaltyParameters,
)

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def penalty_parameters() -> VolumetricPenaltyParameters:
	"""Provides a basic VolumetricPenaltyParameters instance."""
	return VolumetricPenaltyParameters(kappa=1000.0)


@pytest.fixture
def unit_cube_kinematics() -> Kinematics:
	"""Provides a real Kinematics object based on a 1x1x1 FEniCS Mesh."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	u = dolfin.Function(v_vec)
	return Kinematics(U=u)


def create_mock_kinematics() -> MagicMock:
	"""Helper to generate a mock Kinematics object."""
	kin = MagicMock()
	kin.J = MagicMock()
	kin.C_inv = MagicMock()
	kin.F = MagicMock()
	kin.F.T = MagicMock()
	return kin


# =============================================================================
# Tests: Numerical Verification (Actual Values)
# =============================================================================


def test_ogden_assembly_exact(
	unit_cube_kinematics: Kinematics, penalty_parameters: VolumetricPenaltyParameters
) -> None:
	r"""Verifies the numerical output of the Ogden law against an analytical solution.

	We prescribe a uniform displacement:
	.. math::
	    \mathbf{u} = [0.1x, 0, 0]^T \implies J = 1.1

	With :math:`\kappa = 1000`, the expected volumetric Cauchy stress is:
	.. math::
	    \sigma_{xx} = \frac{\kappa (J^2 - 1)}{2J} = \frac{1000 (1.21 - 1)}{2.2} \approx 95.4545
	"""
	# 1. Prescribe displacement u = [0.1*x, 0, 0]
	v_space = unit_cube_kinematics.U.function_space()
	u_expr = dolfin.Expression(("0.1*x[0]", "0.0", "0.0"), degree=1)
	unit_cube_kinematics.U.assign(dolfin.interpolate(u_expr, v_space))

	law = OgdenVolumetricPenalty(kinematics=unit_cube_kinematics, parameters=penalty_parameters)

	# 2. Hand-calculate expected values
	kappa = float(penalty_parameters.kappa)
	jacob = 1.1
	expected_ener = 0.5 * kappa * (0.5 * (jacob**2 - 1) - math.log(jacob))
	expected_cauchy_xx = (kappa * (jacob**2 - 1)) / (2 * jacob)

	# 3. Assemble from the UFL expressions
	dx = dolfin.dx(domain=v_space.mesh())

	# Verify Energy Density
	actual_ener = dolfin.assemble(law.ener * dx)
	assert actual_ener == pytest.approx(expected_ener, rel=1e-6)

	# Verify Cauchy Stress (Component 0,0)
	extract_xx = dolfin.Constant(((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
	actual_cauchy_xx = dolfin.assemble(dolfin.inner(law.cauchy, extract_xx) * dx)
	assert actual_cauchy_xx == pytest.approx(expected_cauchy_xx, rel=1e-6)


# =============================================================================
# Tests: Initialization & Mocked Graph Assembly
# =============================================================================


def test_ogden_initialization(penalty_parameters: VolumetricPenaltyParameters) -> None:
	"""Tests that the Ogden penalty law initializes its base attributes correctly."""
	kin = create_mock_kinematics()
	law = OgdenVolumetricPenalty(kinematics=kin, parameters=penalty_parameters, name="ogden_penalty")

	assert law.name == "ogden_penalty"
	assert law.kinematics is kin
	assert law.parameters is penalty_parameters


@patch("rosaly_hydrogels.materials.volumetric.ogden.dolfin.ln")
def test_ogden_tensors(mock_dolfin_ln: MagicMock, penalty_parameters: VolumetricPenaltyParameters) -> None:
	"""Tests that tensors assemble without Python errors using mocks."""
	mock_ln_result = MagicMock()
	mock_dolfin_ln.return_value = mock_ln_result

	kin = create_mock_kinematics()
	law = OgdenVolumetricPenalty(kinematics=kin, parameters=penalty_parameters)

	assert law.ener is not None
	mock_dolfin_ln.assert_called_once_with(kin.J)

	assert law.pk2 is not None
	assert law.pk1 is not None
	assert law.cauchy is not None


# =============================================================================
# Tests: Mathematical Singularities
# =============================================================================


@patch("rosaly_hydrogels.materials.volumetric.ogden.dolfin.ln")
def test_ogden_jacobian_singularity(mock_dolfin_ln: MagicMock, penalty_parameters: VolumetricPenaltyParameters) -> None:
	"""Tests that non-physical J <= 0 propagates errors via the ln() call."""
	mock_dolfin_ln.side_effect = ValueError("math domain error: J <= 0")

	kin = create_mock_kinematics()
	law = OgdenVolumetricPenalty(kinematics=kin, parameters=penalty_parameters)

	with pytest.raises(ValueError, match="math domain error: J <= 0"):
		_ = law.ener
