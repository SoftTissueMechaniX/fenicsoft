r"""Unit tests for the log-quadratic volumetric penalty: storage and closed-form values. Requires ``dolfin``."""

import math
from typing import Any, Callable
from unittest.mock import MagicMock

import numpy as np
import pytest
from dolfin_mech.kinematics import Kinematics

from fenicsoft.materials.volumetric import (
	LogQuadraticVolumetricPenalty,
	VolumetricPenaltyParameters,
)

KAPPA = 1000.0
GRAD_DEF = ((1.1, 0.05, 0.0), (0.02, 0.95, 0.03), (0.0, -0.04, 1.05))  # non-symmetric, J != 1


def _law(state: tuple[Kinematics, Any]) -> tuple[LogQuadraticVolumetricPenalty, Any]:
	r"""Log-quadratic penalty (:math:`\kappa = 1000`) on ``state = (kinematics, mesh)``."""
	kin, mesh = state
	return LogQuadraticVolumetricPenalty(kinematics=kin, parameters=VolumetricPenaltyParameters(kappa=KAPPA)), mesh


def test_log_quadratic_initialization(mock_kinematics: MagicMock) -> None:
	r"""The law stores name, kinematics and parameters."""
	parameters = VolumetricPenaltyParameters(kappa=KAPPA)
	law = LogQuadraticVolumetricPenalty(kinematics=mock_kinematics, parameters=parameters, name="vol_penalty")

	assert law.name == "vol_penalty"
	assert law.kinematics is mock_kinematics
	assert law.parameters is parameters


def test_log_quadratic_values(
	deform: Callable[..., tuple[Kinematics, Any]],
	ref_kin: Callable[..., Any],
	mean: Callable[..., float],
	tensor_mean: Callable,
) -> None:
	r"""Closed forms on :data:`GRAD_DEF`.

	.. math::
		\Psi = \tfrac{\kappa}{2}(\ln J)^2, \quad \mathbf S = \kappa\ln J\,\mathbf C^{-1}, \quad
		\mathbf P = \mathbf F\mathbf S, \quad \boldsymbol\sigma = \mathbf P\mathbf F^T/J = \kappa J^{-1}\ln J\,\mathbf I
	"""
	law, mesh = _law(deform(GRAD_DEF))
	ref = ref_kin(GRAD_DEF)
	log_j = math.log(ref.J)
	pk2 = KAPPA * log_j * ref.C_inv

	assert mean(law.ener, mesh) == pytest.approx(0.5 * KAPPA * log_j**2, rel=1e-12, abs=0.0)
	np.testing.assert_allclose(tensor_mean(law.pk2, mesh), pk2, rtol=1e-12, atol=1e-12)
	np.testing.assert_allclose(tensor_mean(law.pk1, mesh), ref.F @ pk2, rtol=1e-12, atol=1e-12)
	np.testing.assert_allclose(tensor_mean(law.cauchy, mesh), KAPPA * log_j / ref.J * ref.I, rtol=1e-12, atol=1e-12)


def test_log_quadratic_small_strain_bulk_modulus_is_kappa(
	dilate: Callable[[float], tuple[Kinematics, Any]], mean: Callable[..., float]
) -> None:
	r"""Near :math:`J = 1`, :math:`\sigma_{xx} = \kappa\ln J / J \approx \kappa(J - 1)`."""
	jac = 1.0 + 1e-6
	law, mesh = _law(dilate(jac))
	assert mean(law.cauchy[0, 0], mesh) == pytest.approx(KAPPA * (jac - 1.0), rel=1e-5, abs=0.0)


def test_log_quadratic_pk1_derives_from_energy(
	deform: Callable[..., tuple[Kinematics, Any]], virtual_work: Callable
) -> None:
	r""":math:`D\Psi[\mathbf u](\delta\mathbf u) = \int \mathbf P : \nabla\delta\mathbf u` (UFL derivative)."""
	energy_derivative, work = virtual_work(*_law(deform(GRAD_DEF)))
	assert energy_derivative == pytest.approx(work, rel=1e-12, abs=1e-12)
