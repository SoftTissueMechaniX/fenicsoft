r"""``numpy``-only check of the alignment potential of :mod:`fenicsoft.materials.orientation.planar` (no ``dolfin``).

Claim: the maximizer of :math:`Q(\theta) = \mathbf f_0(\theta) \cdot \mathbf C\, \mathbf f_0(\theta)` is the
dominant eigenvector direction of :math:`\mathbf C` (see :mod:`fenicsoft.operators.cell.rotation.orientation_change`).
"""

import math

import numpy as np
import pytest


def _principal_angle_from_eigh(c11: float, c22: float, c12: float) -> float:
	r"""Reference: angle of the dominant eigenvector of ``[[c11, c12], [c12, c22]]``."""
	c = np.array([[c11, c12], [c12, c22]])
	eigvals, eigvecs = np.linalg.eigh(c)
	v_max = eigvecs[:, -1]
	return float(np.arctan2(v_max[1], v_max[0]))


def _principal_angle_from_stationary_q(c11: float, c22: float, c12: float) -> float:
	r"""Angle maximizing :math:`Q(\theta)` among its stationary points (0 for an isotropic block).

	.. math::
		\frac{dQ}{d\theta} = -(c_{11} - c_{22}) \sin 2\theta + 2 c_{12} \cos 2\theta = 0
	"""
	if abs(c11 - c22) < 1e-12 and abs(c12) < 1e-12:
		# Isotropic in-plane block: every angle is stationary (Q is constant).
		# dQ/dtheta then vanishes smoothly (no hard trigger_threshold gate needed).
		return 0.0
	base_angle = 0.5 * math.atan2(2.0 * c12, c11 - c22)
	candidates = [base_angle, base_angle + math.pi / 2.0]

	def quadratic_form(theta: float) -> float:
		f0 = np.array([math.cos(theta), math.sin(theta)])
		c = np.array([[c11, c12], [c12, c22]])
		return float(f0 @ c @ f0)

	return max(candidates, key=quadratic_form)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_stationary_q_matches_eigh_dominant_direction(seed: int) -> None:
	r"""Argmax Q(theta) equals the eigh dominant direction (mod pi) on 2000 random blocks per seed."""
	rng = np.random.default_rng(seed)
	max_error_deg = 0.0
	for _ in range(2000):
		c11, c22, c12 = rng.uniform(-3.0, 3.0, 3)
		if abs(c11 - c22) < 1e-9 and abs(c12) < 1e-9:
			continue  # isotropic in-plane block: angle is undefined, skip (see helper above)
		theta_eig = _principal_angle_from_eigh(c11, c22, c12)
		theta_q = _principal_angle_from_stationary_q(c11, c22, c12)
		# Directors are pi-periodic and sign-ambiguous (v and -v are the same axis):
		# compare modulo pi, wrapped into (-pi/2, pi/2].
		diff = (theta_q - theta_eig + math.pi / 2.0) % math.pi - math.pi / 2.0
		max_error_deg = max(max_error_deg, abs(math.degrees(diff)))
	assert max_error_deg < 1e-9


def test_stationary_q_isotropic_case_is_gated_smoothly() -> None:
	r""":math:`dQ/d\theta` vanishes continuously as the in-plane block becomes isotropic."""
	for c11, c22, c12 in [(1.0, 1.0, 0.0), (2.0, 2.0, 0.0), (0.5, 0.5, 1e-6)]:

		def dq_dtheta(theta: float, c11: float = c11, c22: float = c22, c12: float = c12) -> float:
			return -(c11 - c22) * math.sin(2 * theta) + 2 * c12 * math.cos(2 * theta)

		sample_thetas = np.linspace(0.0, math.pi, 9)
		max_amplitude = max(abs(dq_dtheta(t)) for t in sample_thetas)
		assert max_amplitude < 1e-3
