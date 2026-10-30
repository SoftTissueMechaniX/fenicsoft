r"""Alignment potential :func:`~fenicsoft.operators.cell.rotation.orientation_change.build_alignment_potential`.

Claim: :math:`Q(\theta) = \mathbf f_0(\theta)\cdot\mathbf C\,\mathbf f_0(\theta)` (Rayleigh quotient of the
in-plane block of :math:`\mathbf C`) is stationary and maximal along its dominant eigenvector, with

.. math::
	Q(\theta) = c_{11}\cos^2\theta + 2c_{12}\sin\theta\cos\theta + c_{22}\sin^2\theta, \qquad
	\frac{\partial Q}{\partial\theta} = -(c_{11} - c_{22})\sin 2\theta + 2c_{12}\cos 2\theta

Uniform :math:`\mathbf C` and :math:`\theta` (``dolfin.Constant``): the unit-square / unit-cube average of the UFL
expressions is their value. Requires ``dolfin``.
"""

import functools
import math
from typing import Any, Callable

import dolfin
import numpy as np
import pytest

from fenicsoft.materials.orientation.planar import f0_from_theta
from fenicsoft.operators.cell.rotation.orientation_change import build_alignment_potential


def _potential(cauchy_green: np.ndarray, theta: float) -> tuple[Any, Any, Any]:
	r"""UFL :math:`(Q, \partial Q/\partial\theta)` for a uniform ``cauchy_green`` (2x2 or 3x3), and its mesh."""
	dim = cauchy_green.shape[0]
	mesh = dolfin.UnitSquareMesh(1, 1) if dim == 2 else dolfin.UnitCubeMesh(1, 1, 1)
	builder = functools.partial(f0_from_theta, dim=dim)
	q, dq = build_alignment_potential(dolfin.Constant(theta), dolfin.Constant(cauchy_green), builder)  # type: ignore
	return q, dq, mesh


def _random_cauchy_green(rng: np.random.Generator, dim: int) -> np.ndarray:
	r"""Random SPD :math:`\mathbf C = \mathbf F^T\mathbf F` with :math:`\mathbf F = \mathbf I + \mathbf H`."""
	grad_def = np.eye(dim) + rng.uniform(-0.3, 0.3, (dim, dim))
	return grad_def.T @ grad_def


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_closed_form(dim: int, seed: int, mean: Callable[..., float]) -> None:
	r""":math:`Q` and :math:`\partial Q/\partial\theta` match the closed forms (module docstring) at a random angle."""
	rng = np.random.default_rng(seed)
	c = _random_cauchy_green(rng, dim)
	theta = float(rng.uniform(0.0, 2.0 * math.pi))
	q, dq, mesh = _potential(c, theta)
	c11, c22, c12 = c[0, 0], c[1, 1], c[0, 1]

	q_ref = c11 * math.cos(theta) ** 2 + 2 * c12 * math.sin(theta) * math.cos(theta) + c22 * math.sin(theta) ** 2
	dq_ref = -(c11 - c22) * math.sin(2 * theta) + 2 * c12 * math.cos(2 * theta)
	assert mean(q, mesh) == pytest.approx(q_ref, rel=1e-12, abs=1e-14)
	assert mean(dq, mesh) == pytest.approx(dq_ref, rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_dominant_eigenvector_is_stationary_maximum(seed: int, mean: Callable[..., float]) -> None:
	r"""At the dominant eigenvector angle of the in-plane block: :math:`Q = c_{max}`, :math:`\partial_\theta Q = 0`."""
	rng = np.random.default_rng(seed)
	c = _random_cauchy_green(rng, 2)
	eigvals, eigvecs = np.linalg.eigh(c)
	theta_max = math.atan2(eigvecs[1, -1], eigvecs[0, -1])

	q, dq, mesh = _potential(c, theta_max)
	assert mean(q, mesh) == pytest.approx(eigvals[-1], rel=1e-12, abs=0.0)
	assert mean(dq, mesh) == pytest.approx(0.0, rel=0.0, abs=1e-12)
	for shift in (-0.3, 0.3, 0.5 * math.pi):
		q_shifted, _, mesh_shifted = _potential(c, theta_max + shift)
		assert mean(q_shifted, mesh_shifted) < mean(q, mesh)


@pytest.mark.parametrize("theta", [0.0, 0.4, 1.3, 2.9])
def test_isotropic_block_has_no_torque(theta: float, mean: Callable[..., float]) -> None:
	r""":math:`\mathbf C = c\mathbf I`: :math:`Q = c` and :math:`\partial Q/\partial\theta = 0` for every angle."""
	q, dq, mesh = _potential(1.7 * np.eye(2), theta)
	assert mean(q, mesh) == pytest.approx(1.7, rel=1e-12, abs=0.0)
	assert mean(dq, mesh) == pytest.approx(0.0, rel=0.0, abs=1e-12)
