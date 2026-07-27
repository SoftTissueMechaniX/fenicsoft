"""Unit tests for the analytical four-point bending solution.

These tests exercise the pure-NumPy scalar analytics (moment, shear,
rotation, deflection, stresses, and the pointwise rigid cross-section
displacement helper) and therefore do not require FEniCS.
"""

import math

import numpy as np
import pytest

from fenicsoft.analytics import beam_bending

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def config() -> beam_bending.FourPointBendingConfig:
	"""A representative four-point bending configuration for a slender circular rod."""
	return beam_bending.FourPointBendingConfig(
		length=5.0,
		load_span=1.5,
		point_load=2.0,
		young_modulus=10.0,
		radius=0.5,
	)


# =============================================================================
# Tests: Configuration validation
# =============================================================================


@pytest.mark.parametrize(
	("length", "load_span", "point_load", "young_modulus", "radius"),
	[
		(0.0, 1.0, 1.0, 10.0, 0.5),  # non-positive length
		(5.0, 1.0, 1.0, 10.0, 0.0),  # non-positive radius
		(5.0, 1.0, 1.0, 0.0, 0.5),  # non-positive young modulus
		(5.0, 2.5, 1.0, 10.0, 0.5),  # load_span == L/2 (not strictly less)
		(5.0, 3.0, 1.0, 10.0, 0.5),  # load_span > L/2
		(5.0, 0.0, 1.0, 10.0, 0.5),  # load_span == 0
	],
)
def test_invalid_configs_raise(
	length: float, load_span: float, point_load: float, young_modulus: float, radius: float
) -> None:
	"""Verifies that non-admissible geometric/material configurations are rejected."""
	with pytest.raises(ValueError):
		beam_bending.FourPointBendingConfig(
			length=length, load_span=load_span, point_load=point_load, young_modulus=young_modulus, radius=radius
		)


def test_second_moment_and_area_and_rigidity(config: beam_bending.FourPointBendingConfig) -> None:
	"""Verifies the solid circular section properties against their closed forms."""
	expected_i = math.pi * config.radius**4 / 4.0
	expected_area = math.pi * config.radius**2

	assert config.second_moment_of_area == pytest.approx(expected_i)
	assert config.cross_section_area == pytest.approx(expected_area)
	assert config.flexural_rigidity == pytest.approx(config.young_modulus * expected_i)


# =============================================================================
# Tests: from_target_end_rotation factory
# =============================================================================


@pytest.mark.parametrize("target_deg", [1.0, 5.0, 10.0, 30.0])
def test_from_target_end_rotation_matches_target(target_deg: float) -> None:
	"""Verifies the solved point_load reproduces the requested end rotation magnitude."""
	target_rad = math.radians(target_deg)

	config = beam_bending.FourPointBendingConfig.from_target_end_rotation(
		length=5.0,
		load_span=1.5,
		young_modulus=10.0,
		radius=0.5,
		target_end_rotation=target_rad,
	)

	assert abs(beam_bending.rotation(0.0, config)) == pytest.approx(target_rad, rel=1e-10)


def test_from_target_end_rotation_scales_linearly_with_target() -> None:
	"""Doubling the target rotation should double the solved point load (linear elasticity)."""
	config_small = beam_bending.FourPointBendingConfig.from_target_end_rotation(
		length=5.0, load_span=1.5, young_modulus=10.0, radius=0.5, target_end_rotation=0.05
	)
	config_large = beam_bending.FourPointBendingConfig.from_target_end_rotation(
		length=5.0, load_span=1.5, young_modulus=10.0, radius=0.5, target_end_rotation=0.10
	)

	assert config_large.point_load == pytest.approx(2.0 * config_small.point_load)


def test_from_target_end_rotation_stays_reasonable_for_the_demo_defaults() -> None:
	"""Guards against the regression that motivated this factory: P=1.0 gave abs(theta(0)) ~5.3 rad.

	Reproduces the demo's actual default geometry (radius=0.5, height=5.0,
	load_span_ratio=0.3, young=10.0) and checks that targeting a 5 degree
	end rotation keeps the point load small, instead of the wildly
	excessive raw point load (1.0) originally hardcoded as a default.
	"""
	length, load_span, young, radius = 5.0, 0.3 * 5.0, 10.0, 0.5

	unsafe_config = beam_bending.FourPointBendingConfig(
		length=length, load_span=load_span, point_load=1.0, young_modulus=young, radius=radius
	)
	assert abs(beam_bending.rotation(0.0, unsafe_config)) > 1.0  # > ~57 degrees: unphysical for this demo

	safe_config = beam_bending.FourPointBendingConfig.from_target_end_rotation(
		length=length, load_span=load_span, young_modulus=young, radius=radius, target_end_rotation=math.radians(5.0)
	)
	assert abs(beam_bending.rotation(0.0, safe_config)) == pytest.approx(math.radians(5.0))
	assert safe_config.point_load < unsafe_config.point_load


# =============================================================================
# Tests: Internal-force diagram
# =============================================================================


def test_moment_is_continuous_and_matches_known_values(config: beam_bending.FourPointBendingConfig) -> None:
	"""Verifies M(x) at supports, load points and mid-span."""
	length, a, load = config.length, config.load_span, config.point_load

	assert beam_bending.bending_moment(0.0, config) == pytest.approx(0.0)
	assert beam_bending.bending_moment(length, config) == pytest.approx(0.0)
	assert beam_bending.bending_moment(a, config) == pytest.approx(load * a)
	assert beam_bending.bending_moment(length - a, config) == pytest.approx(load * a)
	# Pure bending: constant moment across the whole central span.
	assert beam_bending.bending_moment(length / 2.0, config) == pytest.approx(load * a)


def test_shear_force_is_constant_per_span_and_zero_at_center(config: beam_bending.FourPointBendingConfig) -> None:
	"""Verifies V(x): +P in the left span, 0 in the pure-bending span, -P in the right span."""
	length, a, load = config.length, config.load_span, config.point_load

	assert beam_bending.shear_force(a / 2.0, config) == pytest.approx(load)
	assert beam_bending.shear_force(length / 2.0, config) == pytest.approx(0.0)
	assert beam_bending.shear_force(length - a / 2.0, config) == pytest.approx(-load)


def test_moment_and_shear_are_symmetric(config: beam_bending.FourPointBendingConfig) -> None:
	"""Verifies M(x) = M(L-x) and V(x) = -V(L-x), as expected for symmetric loading."""
	length = config.length
	x = np.linspace(0.0, length, 101)

	moment = beam_bending.bending_moment(x, config)
	moment_mirrored = beam_bending.bending_moment(length - x, config)
	np.testing.assert_allclose(moment, moment_mirrored, atol=1e-10)

	shear = beam_bending.shear_force(x, config)
	shear_mirrored = beam_bending.shear_force(length - x, config)
	np.testing.assert_allclose(shear, -shear_mirrored, atol=1e-10)


# =============================================================================
# Tests: Euler-Bernoulli displacement field (against closed-form references)
# =============================================================================


def test_deflection_vanishes_at_supports(config: beam_bending.FourPointBendingConfig) -> None:
	"""The beam is simply supported: w(0) = w(L) = 0."""
	assert beam_bending.deflection(0.0, config) == pytest.approx(0.0, abs=1e-10)
	assert beam_bending.deflection(config.length, config) == pytest.approx(0.0, abs=1e-10)


def test_end_rotation_matches_closed_form(config: beam_bending.FourPointBendingConfig) -> None:
	r"""theta(0) = -theta(L) = -P a (L - a) / (2 EI)."""
	length, a, load = config.length, config.load_span, config.point_load
	ei = config.flexural_rigidity

	expected_theta_0 = -load * a * (length - a) / (2.0 * ei)

	assert beam_bending.rotation(0.0, config) == pytest.approx(expected_theta_0)
	assert beam_bending.rotation(length, config) == pytest.approx(-expected_theta_0)


def test_midspan_deflection_matches_closed_form(config: beam_bending.FourPointBendingConfig) -> None:
	r"""w(L/2) = -P a (3 L^2 - 4 a^2) / (24 EI), the standard four-point bending result."""
	length, a, load = config.length, config.load_span, config.point_load
	ei = config.flexural_rigidity

	expected_w_mid = -load * a * (3.0 * length**2 - 4.0 * a**2) / (24.0 * ei)

	assert beam_bending.deflection(length / 2.0, config) == pytest.approx(expected_w_mid)


def test_rotation_vanishes_at_midspan_by_symmetry(config: beam_bending.FourPointBendingConfig) -> None:
	"""theta(L/2) = 0 for symmetric four-point bending."""
	assert beam_bending.rotation(config.length / 2.0, config) == pytest.approx(0.0, abs=1e-10)


def test_deflection_and_rotation_are_continuous_across_span_boundaries(
	config: beam_bending.FourPointBendingConfig,
) -> None:
	"""Verifies there is no jump in w or theta at x=a and x=L-a (piecewise continuity)."""
	length, a = config.length, config.load_span
	eps = 1e-7

	for station in (a, length - a):
		w_minus = beam_bending.deflection(station - eps, config)
		w_plus = beam_bending.deflection(station + eps, config)
		assert w_minus == pytest.approx(w_plus, rel=1e-5)

		theta_minus = beam_bending.rotation(station - eps, config)
		theta_plus = beam_bending.rotation(station + eps, config)
		assert theta_minus == pytest.approx(theta_plus, rel=1e-5)


def test_vectorized_evaluation_matches_scalar_evaluation(config: beam_bending.FourPointBendingConfig) -> None:
	"""Verifies that array inputs give the same result as looping over scalar calls."""
	x = np.linspace(0.0, config.length, 37)

	vectorized = beam_bending.deflection(x, config)
	scalar_loop = np.array([beam_bending.deflection(float(xi), config) for xi in x])

	np.testing.assert_allclose(vectorized, scalar_loop, atol=1e-12)


# =============================================================================
# Tests: Cross-sectional stress state
# =============================================================================


def test_bending_stress_sign_and_zero_at_neutral_axis(config: beam_bending.FourPointBendingConfig) -> None:
	"""sigma_xx = 0 at y=0, and has opposite sign above/below the neutral axis."""
	x_mid = config.length / 2.0
	radius = config.radius

	assert beam_bending.axial_bending_stress(x_mid, 0.0, config) == pytest.approx(0.0)

	sigma_top = beam_bending.axial_bending_stress(x_mid, radius, config)
	sigma_bottom = beam_bending.axial_bending_stress(x_mid, -radius, config)

	assert sigma_top == pytest.approx(-sigma_bottom)
	assert sigma_top != pytest.approx(0.0)


def test_shear_stress_is_maximal_at_neutral_axis_and_zero_at_surface(
	config: beam_bending.FourPointBendingConfig,
) -> None:
	"""Verifies the classical circular-section shear profile: max at y=0, zero at y=+-R."""
	x_outer = config.load_span / 2.0  # inside a span with non-zero shear

	tau_center = beam_bending.shear_stress(x_outer, 0.0, config)
	tau_surface = beam_bending.shear_stress(x_outer, config.radius, config)

	assert tau_surface == pytest.approx(0.0, abs=1e-10)
	assert abs(tau_center) > abs(tau_surface)


def test_shear_stress_at_neutral_axis_matches_four_thirds_average(
	config: beam_bending.FourPointBendingConfig,
) -> None:
	r"""tau_max = (4/3) * V / A, the classical result for a solid circular section."""
	x_outer = config.load_span / 2.0
	shear = beam_bending.shear_force(x_outer, config)

	expected_tau_max = (4.0 / 3.0) * shear / config.cross_section_area
	tau_max = beam_bending.shear_stress(x_outer, 0.0, config)

	assert tau_max == pytest.approx(expected_tau_max)


def test_shear_stress_vanishes_in_pure_bending_span(config: beam_bending.FourPointBendingConfig) -> None:
	"""V(x) = 0 in the central span, so tau(x, y) must vanish there for any y."""
	x_mid = config.length / 2.0

	for y in (0.0, config.radius / 2.0, -config.radius / 2.0):
		assert beam_bending.shear_stress(x_mid, y, config) == pytest.approx(0.0)


# =============================================================================
# Tests: Rigid cross-section point displacement (pointwise BC helper)
# =============================================================================


def test_rigid_point_displacement_matches_exact_rotation_formula(
	config: beam_bending.FourPointBendingConfig,
) -> None:
	"""Verifies u = (0, w(x0) + y*(cos(theta0)-1), -y*sin(theta0)) at an arbitrary station/coordinate."""
	x0 = config.load_span / 2.0
	y = config.radius
	w0 = beam_bending.deflection(x0, config)
	theta0 = beam_bending.rotation(x0, config)

	ux, uy, uz = beam_bending.rigid_cross_section_point_displacement(x0, y, config)

	assert ux == pytest.approx(0.0)
	assert uy == pytest.approx(w0 + y * (math.cos(theta0) - 1.0))
	assert uz == pytest.approx(-y * math.sin(theta0))


def test_rigid_point_displacement_reduces_to_small_angle_approximation(
	config: beam_bending.FourPointBendingConfig,
) -> None:
	"""For a tiny rotation, the exact formula must match the small-angle linearization u ~= (0, w, -y*theta)."""
	tiny_config = beam_bending.FourPointBendingConfig.from_target_end_rotation(
		length=config.length,
		load_span=config.load_span,
		young_modulus=config.young_modulus,
		radius=config.radius,
		target_end_rotation=1e-4,
	)
	x0 = 0.0
	y = tiny_config.radius
	w0 = beam_bending.deflection(x0, tiny_config)
	theta0 = beam_bending.rotation(x0, tiny_config)

	_, uy, uz = beam_bending.rigid_cross_section_point_displacement(x0, y, tiny_config)

	assert uy == pytest.approx(w0, abs=1e-8)
	assert uz == pytest.approx(-y * theta0, rel=1e-6)


def test_rigid_point_displacement_preserves_distance_to_rotation_center(
	config: beam_bending.FourPointBendingConfig,
) -> None:
	"""A genuinely rigid rotation must keep abs(offset) equal to abs(y) for every bending coordinate and station.

	This is the key invariant the earlier small-angle linearization violated:
	imposing it at many neighboring points with no elastic slack to absorb the
	violation was what made the FE solve ill-conditioned at realistic rotation
	amplitudes (see the Note in :func:`rigid_cross_section_point_displacement`).
	"""
	for x0 in (0.0, config.length):
		for y in (config.radius, -config.radius, config.radius / 3.0):
			w0 = beam_bending.deflection(x0, config)
			_, uy, uz = beam_bending.rigid_cross_section_point_displacement(x0, y, config)

			# New position relative to the *current* (translated) rotation
			# center (0, w0, x0): the bending-direction offset is the point's
			# new absolute y-coordinate (y + uy) minus the center's new
			# y-coordinate (w0); the axial offset is simply uz, since the
			# center's z-coordinate is unchanged (x0).
			offset_y = (y + uy) - w0
			assert math.hypot(offset_y, uz) == pytest.approx(abs(y))


def test_rigid_point_displacement_at_supports_matches_closed_form(
	config: beam_bending.FourPointBendingConfig,
) -> None:
	"""At the two supports, w=0 and theta = +/- the closed-form end rotation."""
	length, a, load = config.length, config.load_span, config.point_load
	ei = config.flexural_rigidity
	expected_theta_0 = -load * a * (length - a) / (2.0 * ei)

	ux0, uy0, uz0 = beam_bending.rigid_cross_section_point_displacement(0.0, config.radius, config)
	uxl, uyl, uzl = beam_bending.rigid_cross_section_point_displacement(length, config.radius, config)

	assert (ux0, uxl) == (pytest.approx(0.0), pytest.approx(0.0))
	assert uy0 == pytest.approx(config.radius * (math.cos(expected_theta_0) - 1.0))
	assert uyl == pytest.approx(config.radius * (math.cos(-expected_theta_0) - 1.0))
	assert uz0 == pytest.approx(-config.radius * math.sin(expected_theta_0))
	assert uzl == pytest.approx(config.radius * math.sin(expected_theta_0))


def test_rigid_point_displacement_vanishes_on_neutral_axis(config: beam_bending.FourPointBendingConfig) -> None:
	"""Both in-plane components vanish at y=0 (neutral axis / rotation center)."""
	x0 = config.length / 2.0
	w0 = beam_bending.deflection(x0, config)

	_, uy, uz = beam_bending.rigid_cross_section_point_displacement(x0, 0.0, config)

	assert uy == pytest.approx(w0)
	assert uz == pytest.approx(0.0)
