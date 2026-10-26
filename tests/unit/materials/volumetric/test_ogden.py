r"""Unit tests for the Ogden volumetric penalty. Requires ``dolfin``."""

import math
from unittest.mock import MagicMock, patch

import dolfin
import pytest
from dolfin_mech.kinematics import Kinematics

from fenicsoft.materials.volumetric import (
	OgdenVolumetricPenalty,
	VolumetricPenaltyParameters,
)

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def penalty_parameters() -> VolumetricPenaltyParameters:
	r"""Penalty parameters with :math:`\kappa = 1000`."""
	return VolumetricPenaltyParameters(kappa=1000.0)


@pytest.fixture
def unit_cube_kinematics() -> Kinematics:
	r"""Kinematics on a ``UnitCubeMesh(1, 1, 1)`` with a CG1 displacement."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	u = dolfin.Function(v_vec)
	return Kinematics(U=u)


def create_mock_kinematics() -> MagicMock:
	r"""MagicMock kinematics with ``J``, ``C_inv``, ``F``."""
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
	r"""J = 1.1, :math:`\kappa = 1000`: energy and :math:`\sigma_{xx} = \kappa(J^2 - 1)/(2J) \approx 95.45` match."""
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
	r"""The law stores name, kinematics and parameters."""
	kin = create_mock_kinematics()
	law = OgdenVolumetricPenalty(kinematics=kin, parameters=penalty_parameters, name="ogden_penalty")

	assert law.name == "ogden_penalty"
	assert law.kinematics is kin
	assert law.parameters is penalty_parameters


@patch("fenicsoft.materials.volumetric.ogden.dolfin.ln")
def test_ogden_tensors(mock_dolfin_ln: MagicMock, penalty_parameters: VolumetricPenaltyParameters) -> None:
	r"""ener, pk2, pk1, cauchy build on mocked kinematics; ener calls :math:`\ln J`."""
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


@patch("fenicsoft.materials.volumetric.ogden.dolfin.ln")
def test_ogden_jacobian_singularity(mock_dolfin_ln: MagicMock, penalty_parameters: VolumetricPenaltyParameters) -> None:
	r"""An error from :math:`\ln J` (J <= 0) propagates out of ener."""
	mock_dolfin_ln.side_effect = ValueError("math domain error: J <= 0")

	kin = create_mock_kinematics()
	law = OgdenVolumetricPenalty(kinematics=kin, parameters=penalty_parameters)

	with pytest.raises(ValueError, match="math domain error: J <= 0"):
		_ = law.ener
