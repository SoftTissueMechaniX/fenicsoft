"""Pure-``numpy`` verification of the theta-reparametrization's mathematical core.

Deliberately has **no** ``dolfin``/``dolfin_mech`` import anywhere in this file, so it
runs in any Python environment, including a sandbox with no FEniCS install -- unlike
``test_theta.py`` (materials-level) and
``tests/unit/operators/cell/rotation/test_orientation_change.py`` (operator-level) in this
project, which need ``dolfin`` and are skipped without it. See ``DESIGN.md``, section 4, for the claim
being verified: that the stationary angle of
``Q(theta) = f0(theta)^T . C . f0(theta)`` (a plain quadratic form, no
eigen-decomposition) matches ``C``'s own dominant-eigenvalue eigenvector direction.
"""

import math

import numpy as np
import pytest


def _principal_angle_from_eigh(c11: float, c22: float, c12: float) -> float:
	"""Reference: dominant-eigenvalue eigenvector angle of ``[[c11, c12], [c12, c22]]``."""
	c = np.array([[c11, c12], [c12, c22]])
	eigvals, eigvecs = np.linalg.eigh(c)
	v_max = eigvecs[:, -1]
	return float(np.arctan2(v_max[1], v_max[0]))


def _principal_angle_from_stationary_q(c11: float, c22: float, c12: float) -> float:
	"""The theta-reparametrization's own candidate: argmax over stationary points of Q(theta).

	Mirrors exactly what ``build_alignment_potential``'s ``dQ/dtheta`` would give in
	UFL, but computed here in plain numpy so it can run without ``dolfin``:
	``dQ/dtheta = -(c11 - c22) * sin(2*theta) + 2*c12*cos(2*theta) = 0``.
	"""
	if abs(c11 - c22) < 1e-12 and abs(c12) < 1e-12:
		# Isotropic in-plane block: every angle is stationary (Q is constant).
		# Physically this is exactly where remodel_fibers_strain's own
		# trigger_threshold gate would suppress remodeling -- see DESIGN.md
		# section 4 on the smooth analog this reformulation provides instead.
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
	"""Verify the core design claim: argmax of Q(theta) == eigh's dominant eigenvector.

	This is the pure-numpy version of the 20000-sample check described in
	``DESIGN.md``/``fenicsoft.materials.orientation.planar``'s own module docstring,
	reduced here to a smaller, seeded, CI-friendly sample per parametrized case.
	"""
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
	"""Verify dQ/dtheta vanishes (not just its magnitude gated by a hard mask) at isotropy.

	This is the "smooth analog of trigger_threshold" claim from DESIGN.md section 4:
	unlike remodel_fibers_strain's hard boolean active_mask, the driving term here is
	continuous and passes through zero as the in-plane block becomes isotropic.
	"""
	for c11, c22, c12 in [(1.0, 1.0, 0.0), (2.0, 2.0, 0.0), (0.5, 0.5, 1e-6)]:

		def dq_dtheta(theta: float, c11: float = c11, c22: float = c22, c12: float = c12) -> float:
			return -(c11 - c22) * math.sin(2 * theta) + 2 * c12 * math.cos(2 * theta)

		sample_thetas = np.linspace(0.0, math.pi, 9)
		max_amplitude = max(abs(dq_dtheta(t)) for t in sample_thetas)
		assert max_amplitude < 1e-3
