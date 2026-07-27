r"""Closed-form Euler-Bernoulli four-point bending solution for a circular beam.

This module recalls, and implements, the analytical solution of a straight
elastic beam of solid circular cross-section subjected to symmetric
**four-point bending**: two simple supports at the beam ends and two equal
point loads :math:`P` applied symmetrically at a distance :math:`a` from
each support. It is used to build the *imposed* displacement field applied
as a boundary condition in the ``hill_cylinder_flexion_remodelling`` demo,
in place of simulating the loading rig (rollers) through contact.

Internal-force diagram
-----------------------
For a beam of length :math:`L`, simply supported at :math:`x=0` and
:math:`x=L`, with two equal downward point loads :math:`P` applied at
:math:`x=a` and :math:`x=L-a` (:math:`0 < a < L/2`), symmetry gives equal
support reactions :math:`R_0 = R_L = P`. The bending moment and shear force
follow directly from equilibrium:

.. math::

    M(x) =
    \begin{cases}
        P\,x, & 0 \le x \le a \\
        P\,a, & a \le x \le L-a \\
        P\,(L-x), & L-a \le x \le L
    \end{cases}
    \qquad
    V(x) = \frac{dM}{dx} =
    \begin{cases}
        P, & 0 \le x < a \\
        0, & a < x < L-a \\
        -P, & L-a < x \le L
    \end{cases}

The central span is therefore in **pure bending** (:math:`V=0`, constant
:math:`M`), while the two outer spans combine bending *and* shear. This is
precisely why four-point bending is used here: it superposes both loading
modes within a single specimen.

Cross-sectional stress state
-----------------------------
For the solid circular cross-section of radius :math:`R` used by this demo
(second moment of area :math:`I = \pi R^4 / 4`), the bending (axial) stress
is linear across the section,

.. math::

    \sigma_{xx}(x, y) = -\frac{M(x)\, y}{I},

giving traction on one side of the neutral axis (:math:`y=0`) and
compression on the other. The shear stress follows the
Zhuravskii/Jouravskii formula :math:`\tau(x,y) = V(x) Q(y) / (I\, b(y))`
which, for a solid circle with chord width :math:`b(y) = 2\sqrt{R^2-y^2}`
and first moment of area above :math:`y`,
:math:`Q(y) = \tfrac{2}{3}(R^2-y^2)^{3/2}`, simplifies to

.. math::

    \tau(x, y) = \frac{V(x)\,(R^2 - y^2)}{3\,I},
    \qquad \tau_{max} = \tau(x, 0) = \frac{4}{3}\frac{V(x)}{A},

with :math:`A=\pi R^2`, recovering the classical :math:`4/3` factor for the
maximum shear stress at the neutral axis of a circular section.

Displacement field (Euler-Bernoulli)
-------------------------------------
Neglecting shear deformation (Euler-Bernoulli), the deflection :math:`w(x)`
satisfies :math:`EI\, w''(x) = M(x)`, with :math:`w` measured such that a
positive (sagging) moment produces positive curvature. Integrating twice
per span and enforcing the support conditions :math:`w(0)=w(L)=0` together
with continuity of :math:`w` and :math:`w'=\theta` at :math:`x=a` and
:math:`x=L-a` gives, using the mid-span symmetry :math:`\theta(L/2)=0`:

.. math::

    EI\,\theta(x) = EI\,w'(x) =
    \begin{cases}
        \dfrac{P x^2}{2} + \dfrac{Pa}{2}(a-L), & 0 \le x \le a \\[6pt]
        P a \left(x - \dfrac{L}{2}\right), & a \le x \le L-a \\[6pt]
        -EI\,\theta(L-x), & L-a \le x \le L
    \end{cases}

.. math::

    EI\,w(x) =
    \begin{cases}
        \dfrac{P x^3}{6} + \dfrac{Pa}{2}(a-L)\,x, & 0 \le x \le a \\[6pt]
        \dfrac{Pa}{2}\left(x^2 - Lx\right) + \dfrac{Pa^3}{6}, & a \le x \le L-a \\[6pt]
        EI\,w(L-x), & L-a \le x \le L
    \end{cases}

Two closed-form values used throughout the demo follow directly: the end
rotation and the mid-span deflection,

.. math::

    \theta(0) = -\theta(L) = -\frac{Pa(L-a)}{2EI},
    \qquad
    w\!\left(\frac{L}{2}\right) = -\frac{Pa\left(3L^2-4a^2\right)}{24EI}.

Imposed displacement field
----------------------------
The full 3D displacement of a beam material point is reconstructed from the
Euler-Bernoulli kinematic assumption (plane sections remain plane and
rotate *rigidly* by :math:`\theta(x)` about the cross-section's own
out-of-plane axis, no out-of-plane bending):

.. math::

    u_{axial}(x, y) = -y\,\sin\theta(x), \qquad
    u_{bending}(x, y) = w(x) + y\bigl(\cos\theta(x) - 1\bigr), \qquad
    u_{out-of-plane} = 0.

Since the FE demo imposes this field only at the beam's two flat end
cross-sections (:math:`x=0` and :math:`x=L`, mapped there to the cylinder's
``BOTTOM``/``TOP`` markers), :math:`\theta` and :math:`w` need only be
evaluated once per face; see :func:`rigid_cross_section_point_displacement`.
Using the exact :math:`\cos\theta`/:math:`\sin\theta` rotation (rather than
the small-angle linearization :math:`u_{bending}\approx w(x)`,
:math:`u_{axial}\approx -y\theta(x)`) matters once the field is imposed
densely across the whole face: the linearization error is second-order
small in :math:`\theta` but non-zero, and pinning it at many neighboring
points with no slack to absorb the inconsistency was enough to make the FE
solve ill-conditioned at realistic rotation amplitudes -- see the Note in
:func:`rigid_cross_section_point_displacement`.

Note:
    Prescribing the end-face rotation predicted by the analytical solution
    is a deliberate modeling simplification: a real simple support leaves
    the cross-section free to rotate (:math:`M(0)=M(L)=0` is a *natural*
    boundary condition there). Imposing :math:`\theta(0)` and
    :math:`\theta(L)` as *essential* (Dirichlet) conditions instead is a
    common "kinematically-consistent" way to drive a beam-like FE bending
    test without modeling roller contact, and is adopted here to keep the
    first version of this demo simple. It reproduces the correct
    traction/compression/shear pattern inside the domain; revisit if the
    reaction moments at the end faces turn out to matter.

Note:
    ``dolfin_mech``'s ``Constraint``/``TimeVaryingConstant`` only support
    *uniform* (space-independent) Dirichlet values -- there is no way to
    hand a spatially-varying ``dolfin.Expression`` such as
    :math:`-y\,\theta(x_0)` to ``problem.add_constraint`` as a single
    whole-face condition. The demo works around this by evaluating
    :func:`rigid_cross_section_point_displacement` at every actual mesh
    vertex on a given end face and pinning each vertex individually
    (``method="pointwise"``), which reconstructs the exact rigid-body field
    at the mesh's own resolution and keeps the entire face rigid rather
    than only a handful of representative points.
"""

import math
from dataclasses import dataclass
from typing import Union

import numpy as np
from numpy.typing import NDArray

ArrayOrFloat = Union[float, NDArray[np.float64]]


@dataclass(frozen=True)
class FourPointBendingConfig:
	"""Geometric, material and loading parameters of the four-point bending problem.

	Attributes:
	    length (float): Total beam length :math:`L` (mapped to the cylinder height).
	    load_span (float): Distance :math:`a` from each support to the nearest
	        point load, with :math:`0 < a < L/2`.
	    point_load (float): Magnitude :math:`P` of each of the two applied loads.
	    young_modulus (float): Young's modulus :math:`E` used for the analytical estimate.
	    radius (float): Radius :math:`R` of the solid circular cross-section.
	"""

	length: float
	load_span: float
	point_load: float
	young_modulus: float
	radius: float

	def __post_init__(self) -> None:
		"""Validates that the configuration describes an admissible four-point bending setup.

		Raises:
		    ValueError: If any dimension/modulus is non-positive, or if
		        ``load_span`` does not satisfy :math:`0 < a < L/2`.
		"""
		if self.length <= 0.0:
			raise ValueError(f"length must be strictly positive, got {self.length}.")
		if self.radius <= 0.0:
			raise ValueError(f"radius must be strictly positive, got {self.radius}.")
		if self.young_modulus <= 0.0:
			raise ValueError(f"young_modulus must be strictly positive, got {self.young_modulus}.")
		if not (0.0 < self.load_span < self.length / 2.0):
			raise ValueError(f"load_span (a={self.load_span}) must satisfy 0 < a < L/2 (L/2={self.length / 2.0}).")

	@property
	def second_moment_of_area(self) -> float:
		r"""float: Second moment of area of the solid circular section, :math:`I=\pi R^4/4`."""
		return math.pi * self.radius**4 / 4.0

	@property
	def cross_section_area(self) -> float:
		r"""float: Cross-sectional area of the solid circle, :math:`A=\pi R^2`."""
		return math.pi * self.radius**2

	@property
	def flexural_rigidity(self) -> float:
		r"""float: Flexural rigidity :math:`EI`."""
		return self.young_modulus * self.second_moment_of_area

	@classmethod
	def from_target_end_rotation(
		cls,
		length: float,
		load_span: float,
		young_modulus: float,
		radius: float,
		target_end_rotation: float,
	) -> "FourPointBendingConfig":
		r"""Builds a configuration whose point load gives a prescribed end rotation magnitude.

		Because :math:`\theta(0) = -Pa(L-a)/(2EI)` scales with the beam's
		flexural rigidity :math:`EI` (itself a steep function of the radius,
		:math:`I \propto R^4`), a fixed raw ``point_load`` can correspond to
		wildly different rotations -- from negligible to many radians --
		depending on the geometry/stiffness. Picking ``point_load`` directly
		is therefore fragile; this factory instead inverts the closed-form
		end rotation for :math:`P`, so the amplitude stays physically
		sensible (small-rotation regime, consistent with Euler-Bernoulli
		theory) regardless of :math:`L`, :math:`a`, :math:`E`, or :math:`R`.

		Args:
		    length (float): Total beam length :math:`L`.
		    load_span (float): Distance :math:`a` from each support to the
		        nearest point load, with :math:`0 < a < L/2`.
		    young_modulus (float): Young's modulus :math:`E`.
		    radius (float): Radius :math:`R` of the solid circular cross-section.
		    target_end_rotation (float): Desired magnitude of the end
		        rotation :math:`|\theta(0)|`, in radians. Should stay small
		        (e.g. below ~0.2 rad, about 11 degrees) for the underlying
		        small-rotation beam theory -- and the FE model it drives --
		        to remain physically meaningful.

		Returns:
		    FourPointBendingConfig: A configuration with ``point_load`` set
		    so that :func:`rotation` evaluated at ``x=0`` has magnitude
		    ``abs(target_end_rotation)``.
		"""
		second_moment = math.pi * radius**4 / 4.0
		flexural_rigidity = young_modulus * second_moment
		point_load = abs(target_end_rotation) * 2.0 * flexural_rigidity / (load_span * (length - load_span))

		return cls(
			length=length,
			load_span=load_span,
			point_load=point_load,
			young_modulus=young_modulus,
			radius=radius,
		)


def bending_moment(x: ArrayOrFloat, config: FourPointBendingConfig) -> ArrayOrFloat:
	r"""Evaluates the bending moment :math:`M(x)` of the four-point bending problem.

	Args:
	    x (ArrayOrFloat): Axial position(s) along the beam, in :math:`[0, L]`.
	    config (FourPointBendingConfig): The bending problem configuration.

	Returns:
	    ArrayOrFloat: The bending moment at ``x``, with the same shape as ``x``.
	"""
	x_arr = np.asarray(x, dtype=float)
	length, a, load = config.length, config.load_span, config.point_load

	moment = np.where(
		x_arr <= a,
		load * x_arr,
		np.where(x_arr <= length - a, load * a, load * (length - x_arr)),
	)
	return moment if x_arr.ndim > 0 else float(moment)


def shear_force(x: ArrayOrFloat, config: FourPointBendingConfig) -> ArrayOrFloat:
	r"""Evaluates the shear force :math:`V(x) = dM/dx` of the four-point bending problem.

	Args:
	    x (ArrayOrFloat): Axial position(s) along the beam, in :math:`[0, L]`.
	    config (FourPointBendingConfig): The bending problem configuration.

	Returns:
	    ArrayOrFloat: The shear force at ``x``. Zero in the central (pure
	    bending) span, :math:`\pm P` in the two outer spans.
	"""
	x_arr = np.asarray(x, dtype=float)
	length, a, load = config.length, config.load_span, config.point_load

	shear = np.where(
		x_arr < a,
		load,
		np.where(x_arr <= length - a, 0.0, -load),
	)
	return shear if x_arr.ndim > 0 else float(shear)


def rotation(x: ArrayOrFloat, config: FourPointBendingConfig) -> ArrayOrFloat:
	r"""Evaluates the cross-section rotation :math:`\theta(x) = w'(x)`.

	Args:
	    x (ArrayOrFloat): Axial position(s) along the beam, in :math:`[0, L]`.
	    config (FourPointBendingConfig): The bending problem configuration.

	Returns:
	    ArrayOrFloat: The Euler-Bernoulli rotation at ``x`` (radians).
	"""
	x_arr = np.asarray(x, dtype=float)
	length, a, load = config.length, config.load_span, config.point_load
	ei = config.flexural_rigidity

	theta_left = (load * x_arr**2 / 2.0 + (load * a / 2.0) * (a - length)) / ei
	theta_mid = (load * a * (x_arr - length / 2.0)) / ei
	# Anti-symmetric mirror of the left span about mid-span for the right span.
	mirrored_x = length - x_arr
	theta_right = -(load * mirrored_x**2 / 2.0 + (load * a / 2.0) * (a - length)) / ei

	theta = np.where(x_arr <= a, theta_left, np.where(x_arr <= length - a, theta_mid, theta_right))
	return theta if x_arr.ndim > 0 else float(theta)


def deflection(x: ArrayOrFloat, config: FourPointBendingConfig) -> ArrayOrFloat:
	r"""Evaluates the transverse deflection :math:`w(x)`.

	Args:
	    x (ArrayOrFloat): Axial position(s) along the beam, in :math:`[0, L]`.
	    config (FourPointBendingConfig): The bending problem configuration.

	Returns:
	    ArrayOrFloat: The Euler-Bernoulli deflection at ``x``, zero at the
	    two supports (``x=0`` and ``x=L``).
	"""
	x_arr = np.asarray(x, dtype=float)
	length, a, load = config.length, config.load_span, config.point_load
	ei = config.flexural_rigidity

	w_left = (load * x_arr**3 / 6.0 + (load * a / 2.0) * (a - length) * x_arr) / ei
	w_mid = ((load * a / 2.0) * (x_arr**2 - length * x_arr) + load * a**3 / 6.0) / ei
	# Symmetric mirror of the left span about mid-span for the right span.
	mirrored_x = length - x_arr
	w_right = (load * mirrored_x**3 / 6.0 + (load * a / 2.0) * (a - length) * mirrored_x) / ei

	w = np.where(x_arr <= a, w_left, np.where(x_arr <= length - a, w_mid, w_right))
	return w if x_arr.ndim > 0 else float(w)


def _chord_width(y: ArrayOrFloat, radius: float) -> ArrayOrFloat:
	r"""Local chord width :math:`b(y) = 2\sqrt{R^2 - y^2}` of a solid circular section."""
	y_arr = np.asarray(y, dtype=float)
	return 2.0 * np.sqrt(np.clip(radius**2 - y_arr**2, 0.0, None))


def _first_moment_of_area(y: ArrayOrFloat, radius: float) -> ArrayOrFloat:
	r"""First moment of area above ``y``, :math:`Q(y) = \tfrac{2}{3}(R^2-y^2)^{3/2}`, for a solid circle."""
	y_arr = np.asarray(y, dtype=float)
	return (2.0 / 3.0) * np.clip(radius**2 - y_arr**2, 0.0, None) ** 1.5


def axial_bending_stress(x: ArrayOrFloat, y: ArrayOrFloat, config: FourPointBendingConfig) -> ArrayOrFloat:
	r"""Evaluates the bending (axial) stress :math:`\sigma_{xx}(x,y) = -M(x)\,y / I`.

	Args:
	    x (ArrayOrFloat): Axial position(s) along the beam.
	    y (ArrayOrFloat): Transverse (bending-direction) position(s) within the cross-section.
	    config (FourPointBendingConfig): The bending problem configuration.

	Returns:
	    ArrayOrFloat: The bending stress, with traction and compression of
	    opposite sign on either side of the neutral axis :math:`y=0`.
	"""
	moment = bending_moment(x, config)
	return -np.asarray(moment) * np.asarray(y) / config.second_moment_of_area


def shear_stress(x: ArrayOrFloat, y: ArrayOrFloat, config: FourPointBendingConfig) -> ArrayOrFloat:
	r"""Evaluates the transverse shear stress via Jourawski's formula :math:`\tau(x,y) = V(x)\,Q(y) / (I\,b(y))`.

	:math:`Q(y)` (:func:`_first_moment_of_area`) and :math:`b(y)`
	(:func:`_chord_width`) are the first moment of area above :math:`y` and
	the local chord width of the solid circular cross-section,
	respectively. For a circle these combine algebraically to the familiar
	closed form :math:`Q(y)/b(y) = \tfrac{1}{3}(R^2-y^2)`, giving
	:math:`\tau(x,y) = V(x)(R^2-y^2)/(3I)`. Both :math:`Q` and :math:`b`
	vanish together at the outer fibers (:math:`y=\pm R`); their ratio has
	a removable singularity there with limit zero, so the naive
	floating-point ``0.0 / 0.0`` is guarded against explicitly.

	Args:
	    x (ArrayOrFloat): Axial position(s) along the beam.
	    y (ArrayOrFloat): Transverse (bending-direction) position(s) within the cross-section.
	    config (FourPointBendingConfig): The bending problem configuration.

	Returns:
	    ArrayOrFloat: The shear stress, maximal at the neutral axis
	    (:math:`y=0`) and zero at the outer fibers (:math:`y=\pm R`). Zero
	    everywhere in the central pure-bending span, where :math:`V(x)=0`.
	"""
	shear = shear_force(x, config)
	y_arr = np.asarray(y, dtype=float)
	chord_width = _chord_width(y_arr, config.radius)
	first_moment = _first_moment_of_area(y_arr, config.radius)

	with np.errstate(invalid="ignore", divide="ignore"):
		q_over_b = np.where(chord_width > 0.0, np.asarray(first_moment) / np.asarray(chord_width), 0.0)

	tau = np.asarray(shear) * q_over_b / config.second_moment_of_area
	return tau if y_arr.ndim > 0 else float(tau)


def rigid_cross_section_point_displacement(
	axial_position: float,
	bending_coordinate: float,
	config: FourPointBendingConfig,
) -> tuple[float, float, float]:
	r"""Evaluates the rigid *finite-rotation* cross-section kinematics at a single point.

	Reconstructs the displacement of a material point at transverse
	(bending-direction) coordinate :math:`y`, on the rigid cross-section at
	axial station :math:`x_0` (typically :math:`x_0=0` or
	:math:`x_0=L`), that results from that cross-section rotating rigidly
	by the Euler-Bernoulli angle :math:`\theta(x_0)` about its own
	out-of-plane axis while its centroid translates by :math:`w(x_0)`:

	.. math::

		\mathbf{u}(y) = \Bigl(0,\ \ w(x_0) + y\bigl(\cos\theta(x_0) - 1\bigr),\ \ -y\,\sin\theta(x_0)\Bigr)

	following the demo's axis convention: the beam/cylinder axis is global
	:math:`z`, the bending direction is global :math:`y`, and the
	out-of-plane direction is global :math:`x`.

	Note:
		An earlier version of this function used the linearized
		small-rotation form :math:`\mathbf{u} = (0,\, w(x_0),\,
		-y\,\theta(x_0))` -- i.e. :math:`u_y` held uniform across the face
		and :math:`\sin\theta` replaced by :math:`\theta`. That is only
		exact as :math:`\theta \to 0`; the :math:`y(\cos\theta - 1)` term
		dropped from :math:`u_y` is second-order small (:math:`\approx
		-y\theta^2/2`) but not zero, and it grows with both :math:`y` and
		:math:`\theta`. When only a handful of points were pinned to this
		field (e.g. the extrados/intrados) the surrounding elastic
		continuum had enough freedom to absorb that small inconsistency
		unnoticed. Once :func:`~fenicsoft...set_weak_form_and_bcs`'s
		per-vertex pinning was densified to keep the whole end face rigid,
		that same linearization error -- now imposed at many neighboring
		points simultaneously, with no slack left to absorb it -- was
		enough to make the assembled tangent stiffness ill-conditioned at
		realistic rotation amplitudes (:math:`\theta_0 \sim 10^\circ`),
		manifesting as "linear solver failed" partway through the ramp
		once accumulated rotation grew large enough. Using the exact
		:math:`\cos\theta`/:math:`\sin\theta` form removes that
		inconsistency at any rotation amplitude.

	This returns plain floats (no FEniCS dependency) because
	``dolfin_mech``'s ``Constraint``/``TimeVaryingConstant`` only support
	uniform Dirichlet values: the demo calls this once per actual mesh
	vertex on a given end face (using each vertex's own :math:`y`
	coordinate) and pins every one of them individually via
	``problem.add_constraint(..., method="pointwise")``, so the whole face
	stays rigid rather than only a handful of representative points.

	Args:
	    axial_position (float): The axial station :math:`x_0` at which to
	        evaluate the rigid cross-section kinematics (e.g. ``0.0`` or
	        ``config.length``).
	    bending_coordinate (float): The transverse (bending-direction)
	        coordinate :math:`y` of the point (e.g. ``+config.radius`` for
	        the extrados, ``-config.radius`` for the intrados, ``0.0`` for
	        a point on the neutral axis).
	    config (FourPointBendingConfig): The bending problem configuration.

	Returns:
	    tuple[float, float, float]: The ``(u_x, u_y, u_z)`` displacement at
	    that point, i.e. ``(0.0, w(x0) + y*(cos(theta(x0)) - 1), -y * sin(theta(x0)))``.
	"""
	w0 = float(deflection(axial_position, config))
	theta0 = float(rotation(axial_position, config))
	# `bending_coordinate` may be a numpy scalar (e.g. a row picked out of
	# `mesh.coordinates()`, such as `vertex[1]`), whose arithmetic result
	# would be `numpy.float64` rather than a plain Python `float`. Casting
	# here guarantees a plain float regardless of the caller's input type --
	# `dolfin_mech`'s `TimeVaryingConstant` asserts `type(val) in (int, float)`
	# (an exact-type check, not `isinstance`), which rejects `numpy.float64`
	# even though it is numerically a float subtype.
	bending_coordinate = float(bending_coordinate)

	u_y = w0 + bending_coordinate * (math.cos(theta0) - 1.0)
	u_z = -bending_coordinate * math.sin(theta0)

	return (0.0, u_y, u_z)
