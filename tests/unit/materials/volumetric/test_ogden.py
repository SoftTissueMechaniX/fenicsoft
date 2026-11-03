r"""Unit tests for the Ogden volumetric penalty: storage and closed-form values. Requires ``dolfin``."""

import math
from typing import Any, Callable
from unittest.mock import MagicMock

import numpy as np
import pytest
from dolfin_mech.kinematics import Kinematics

from fenicsoft.materials.volumetric import (
	OgdenVolumetricPenalty,
	VolumetricPenaltyParameters,
)

KAPPA = 1000.0
GRAD_DEF = ((1.1, 0.05, 0.0), (0.02, 0.95, 0.03), (0.0, -0.04, 1.05))  # non-symmetric, J != 1


def _law(state: tuple[Kinematics, Any]) -> tuple[OgdenVolumetricPenalty, Any]:
	r"""Ogden penalty (:math:`\kappa = 1000`) on ``state = (kinematics, mesh)``."""
	kin, mesh = state
	return OgdenVolumetricPenalty(kinematics=kin, parameters=VolumetricPenaltyParameters(kappa=KAPPA)), mesh


def test_ogden_initialization(mock_kinematics: MagicMock) -> None:
	r"""The law stores name, kinematics and parameters."""
	parameters = VolumetricPenaltyParameters(kappa=KAPPA)
	law = OgdenVolumetricPenalty(kinematics=mock_kinematics, parameters=parameters, name="ogden_penalty")

	assert law.name == "ogden_penalty"
	assert law.kinematics is mock_kinematics
	assert law.parameters is parameters


def test_ogden_uniaxial_stretch(deform: Callable[..., tuple[Kinematics, Any]], mean: Callable[..., float]) -> None:
	r"""Uniaxial :math:`\mathbf F = \operatorname{diag}(J, 1, 1)`: :math:`\sigma_{xx} = \kappa(J^2 - 1)/(2J)`."""
	jac = 1.1
	law, mesh = _law(deform(np.diag([jac, 1.0, 1.0])))

	assert mean(law.ener, mesh) == pytest.approx(0.25 * KAPPA * (jac**2 - 1 - 2 * math.log(jac)), rel=1e-12, abs=0.0)
	assert mean(law.cauchy[0, 0], mesh) == pytest.approx(KAPPA * (jac**2 - 1) / (2 * jac), rel=1e-12, abs=0.0)


def test_ogden_values(
	deform: Callable[..., tuple[Kinematics, Any]],
	ref_kin: Callable[..., Any],
	mean: Callable[..., float],
	tensor_mean: Callable,
) -> None:
	r"""Closed forms on :data:`GRAD_DEF`.

	.. math::
		\Psi = \tfrac{\kappa}{4}(J^2 - 1 - 2\ln J), \quad \mathbf S = \tfrac{\kappa}{2}(J^2 - 1)\mathbf C^{-1}, \quad
		\mathbf P = \mathbf F\mathbf S, \quad \boldsymbol\sigma = \tfrac{\kappa}{2}(J - J^{-1})\mathbf I
	"""
	law, mesh = _law(deform(GRAD_DEF))
	ref = ref_kin(GRAD_DEF)
	pk2 = 0.5 * KAPPA * (ref.J**2 - 1.0) * ref.C_inv
	ener = 0.25 * KAPPA * (ref.J**2 - 1.0 - 2.0 * math.log(ref.J))

	assert mean(law.ener, mesh) == pytest.approx(ener, rel=1e-10, abs=0.0)
	np.testing.assert_allclose(tensor_mean(law.pk2, mesh), pk2, rtol=1e-12, atol=1e-12)
	np.testing.assert_allclose(tensor_mean(law.pk1, mesh), ref.F @ pk2, rtol=1e-12, atol=1e-12)
	cauchy = 0.5 * KAPPA * (ref.J - 1.0 / ref.J) * ref.I
	np.testing.assert_allclose(tensor_mean(law.cauchy, mesh), cauchy, rtol=1e-12, atol=1e-12)


def test_ogden_pk1_derives_from_energy(deform: Callable[..., tuple[Kinematics, Any]], virtual_work: Callable) -> None:
	r""":math:`D\Psi[\mathbf u](\delta\mathbf u) = \int \mathbf P : \nabla\delta\mathbf u` (UFL derivative)."""
	energy_derivative, work = virtual_work(*_law(deform(GRAD_DEF)))
	assert energy_derivative == pytest.approx(work, rel=1e-12, abs=1e-12)
