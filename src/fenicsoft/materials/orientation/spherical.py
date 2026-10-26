r"""Monolithic fiber-orientation remodeling via a 3D direction, parametrized by scalar angles :math:`(\theta, \phi)`.

This is the 3D generalization of ``planar.py``. Everything
in that module's docstring (sections 1-3: why a scalar-angle reparametrization instead
of a raw vector subsol, the Rayleigh-quotient alignment potential, the backward-Euler
weak-form residual) carries over unchanged in spirit -- only the *number* of scalar
angles needed to parametrize a general 3D unit vector changes, from one to two.

1. Parametrization
-------------------
.. math::
    \mathbf{f}_0(\theta, \phi) = \big(\cos\theta \sin\phi,\ \sin\theta \sin\phi,\ \cos\phi\big)

with :math:`\theta` the azimuthal angle (in-plane, period :math:`2\pi`) and
:math:`\phi` the polar/inclination angle measured from the z-axis (period... see
below). As before this is unit-norm *by construction*, for any real
:math:`(\theta, \phi)` -- no separate renormalization step is needed anywhere
:math:`\mathbf{f}_0` is consumed.

2. The head/tail (director) symmetry in spherical coordinates
---------------------------------------------------------------
A fiber has no head or tail: :math:`\mathbf{f}_0` and :math:`-\mathbf{f}_0` are
physically identical (exactly as :math:`\theta` and :math:`\theta+\pi` were in the
purely in-plane module). In spherical coordinates this symmetry is

.. math::
    \mathbf{f}_0(\theta, \phi) = -\mathbf{f}_0(\theta + \pi,\ \pi - \phi)

(check: :math:`\cos(\theta+\pi)\sin(\pi-\phi) = -\cos\theta\sin\phi`, and
:math:`\cos(\pi-\phi) = -\cos\phi`, matching every component of
:math:`-\mathbf{f}_0(\theta,\phi)`). So, unlike the purely in-plane case, the
redundancy here is *not* a simple additive shift of one angle -- it mixes both.
:func:`canonical_theta_phi` below picks a single, smooth representative of each
equivalence class (the one with :math:`\phi \in [0, \pi/2]`, i.e. the upper
hemisphere) for display/diagnostics, exactly as
``planar.wrapped_theta_degrees`` did for the 2D case.

Also note the ordinary spherical-coordinate degeneracy at the poles
(:math:`\phi = 0` or :math:`\phi = \pi`, where :math:`\theta` becomes
meaningless) -- an unavoidable feature of any two-angle parametrization of the
sphere (there is no singularity-free global chart, matching the sphere's
nonzero Euler characteristic), not a defect specific to this module.

3. The alignment potential, now over both angles
------------------------------------------------------
The Rayleigh quotient itself is unchanged:

.. math::
    Q(\theta, \phi; \mathbf{C}) = \mathbf{f}_0(\theta, \phi) \cdot \mathbf{C} \cdot \mathbf{f}_0(\theta, \phi)

Maximizing over *both* angles selects :math:`\mathbf{C}`'s dominant eigenvector in full
3D (rather than only within a pre-assumed plane), via the coupled gradient
:math:`(\partial Q/\partial\theta,\ \partial Q/\partial\phi)` -- see
:func:`fenicsoft.operators.cell.rotation.orientation_change.build_alignment_potential` for how these are obtained via
``dolfin.diff``.

**How the coupled pair is actually solved.** There is no dedicated 3D operator:
:class:`fenicsoft.operators.cell.rotation.orientation_change.OrientationChange` --
the same single-angle operator :mod:`planar` relies on -- is instantiated *twice*
per (marker, step), once with ``angle=theta`` (holding the current ``phi`` fixed
inside its own ``f0_builder``) and once with ``angle=phi`` (holding ``theta``
fixed). Since ``dolfin.diff`` only differentiates the ``dolfin.variable``-wrapped
argument passed to it, each call symbolically recovers exactly one of
:math:`\partial Q/\partial\theta` or :math:`\partial Q/\partial\phi` from the
very same :math:`Q(\theta,\phi)` above -- two independent scalar residuals that
are, term for term, identical to what a single monolithic two-angle operator
would assemble. See
:class:`~fenicsoft.operators.cell.rotation.orientation_change.OrientationChange`'s
own module docstring (its warning section) for the full worked equations and the
``f0_builder`` wiring.

4. Direct isotropic seeding (no vector-field round trip)
----------------------------------------------------------
The 2D module seeded ``theta`` by building an explicit vector field
(:func:`fenicsoft.materials.fiber_orientation.from_random_planar_field`) and then
converting it to an angle. That two-step route exists there only because sampling a
2D isotropic *angle* directly is trivial (uniform on :math:`[0, 2\pi)`) and the
existing vector-field utility was already available/tested -- not because the vector
detour is somehow required.

In 3D the direct route is *more* attractive because the corresponding vector-field
utility only supports isotropic-on-the-sphere sampling anyway
(:func:`fenicsoft.materials.orientation.generic.from_random_field`, per this
project's own existing code), so nothing is lost by sampling
:math:`(\theta, \phi)` directly -- see :func:`sample_isotropic_theta_phi_dg0`.

**The pole-clustering trap** (flagged correctly in the prior discussion of this
module): the spherical-coordinate area element is :math:`\sin\phi\, d\phi\, d\theta`,
*not* :math:`d\phi\, d\theta`. Sampling :math:`\phi` uniformly on :math:`[0, \pi)`
over-weights the poles (where a whole range of :math:`\theta` collapses onto a single
physical direction) relative to the equator. The standard fix, used here, is:

.. math::
    \theta \sim \mathrm{Uniform}[0, 2\pi), \qquad
    \phi = \arccos(u), \quad u \sim \mathrm{Uniform}[-1, 1]

which gives a *bona fide* uniform (isotropic) distribution of directions on the unit
sphere. Restricting the initial *sampling* range of ``theta``/``phi`` to
:math:`[0, \pi)` (as one might naively try, mirroring the 2D module's *display*
range) does **not** produce an isotropic 3D state: it would additionally throw away
half the sphere along an arbitrary cut. The :math:`[0,\pi)`-valued, single-branch
representation is only ever appropriate for the *display* quantity
(:func:`canonical_theta_phi`), never for the seed distribution or for the genuine
solved unknowns themselves (which -- exactly as in the 2D module, see
``planar``'s own docstring, section 4 -- have no reason to
stay in any fixed window once ``OrientationChange`` starts evolving them).

5. Azimuthal-only wrap, for a single plane/slice in ParaView
--------------------------------------------------------------
:func:`canonical_theta_phi_degrees` above is the *complete*, physically exact
display pair: it resolves the full 3D head/tail symmetry
:math:`\mathbf{f}_0(\theta,\phi) = -\mathbf{f}_0(\theta+\pi,\pi-\phi)` (section 2), at the
cost of a branch cut that can run across the *whole domain* wherever a cell's raw
:math:`\phi` happens to straddle the equator (:math:`\phi=\pi/2`): two physically
adjacent cells, one just above and one just below that threshold, get folded into
*different* hemispheres and so can end up roughly :math:`180^\circ` apart in
:math:`\theta_{disp}` even though their fiber directions barely differ -- exactly the
"double direction" seam a ParaView colormap of ``theta_disp_degrees`` can show near
the equator.

When the region actually being inspected is a single plane -- a ParaView Slice/Plane
widget, or (as here) a nearly-planar (oblate) region where :math:`\phi` stays close to
a roughly fixed value across the whole cut -- the physically relevant symmetry
collapses back to the purely in-plane one already solved by the 2D module: within
that plane, :math:`\theta` and :math:`\theta+\pi` describe the same *axis* (no
head/tail), exactly as :mod:`planar`'s own module docstring, section 4, argues for
the purely-2D case. :func:`wrapped_theta_degrees` below simply re-applies that
existing, already-tested 2D formula directly to the raw, unwrapped :math:`\theta` --
deliberately ignoring :math:`\phi` -- giving a single, :math:`[0,180)`-degree,
period-:math:`\pi` field with its lone branch cut fixed at
:math:`0^\circ`/:math:`180^\circ` (not scattered wherever :math:`\phi` crosses the
equator), with no logic beyond what :func:`planar.wrapped_theta_degrees` already
provides. It is a genuine UFL expression, so it registers as its own FOI exactly like
:func:`canonical_theta_phi_degrees`'s own pair (see e.g.
``playground_biaxial_spherical.set_weak_form_and_bcs``).

.. warning::
    This purposefully drops the hemisphere information :math:`\phi` carries -- two
    fibers with the same :math:`\theta` but opposite :math:`\phi` (e.g. one tilted
    toward :math:`+z`, one toward :math:`-z`) map to the *same* value here. Use
    :func:`canonical_theta_phi_degrees` (or the raw ``phi``/``phi_disp_degrees`` FOI
    alongside this one) whenever the out-of-plane tilt itself matters, not just the
    in-plane axis.
"""

import math
from typing import Any, Tuple, Union

import dolfin
import numpy as np
import ufl_legacy

from fenicsoft.materials.orientation import planar as planar_mod

ExprType = Union[float, dolfin.Constant, dolfin.Expression, dolfin.Function, ufl_legacy.core.expr.Expr]


def f0_from_theta_phi(theta: ExprType, phi: ExprType) -> Any:
	r"""Builds the full 3D unit fiber-direction vector from two scalar angles.

	.. math::
	    \mathbf{f}_0(\theta, \phi) = \big(\cos\theta \sin\phi,\ \sin\theta \sin\phi,\ \cos\phi\big)

	Unit-norm for any real :math:`(\theta, \phi)`, by construction -- see the module
	docstring, section 1.

	Args:
	    theta (ExprType): Azimuthal angle, radians.
	    phi (ExprType): Polar (inclination) angle from the z-axis, radians.

	Returns:
	    Any: A 3-component UFL vector expression, drop-in for
	    ``fenicsoft.materials.cell.active.aniso.law.Parameters.f0`` exactly like
	    ``planar.f0_from_theta`` (typed ``UflExpr``, not
	    ``dolfin.Function``, at that interface).
	"""
	return dolfin.as_vector(
		(
			dolfin.cos(theta) * dolfin.sin(phi),
			dolfin.sin(theta) * dolfin.sin(phi),
			dolfin.cos(phi),
		)
	)


def theta_phi_from_vector(f0_vector: Any) -> Tuple[Any, Any]:
	r"""Recovers :math:`(\theta, \phi)` from an existing 3D unit vector field.

	.. math::
	    \phi = \arccos(f_{0,z}), \qquad \theta = \operatorname{atan2}(f_{0,y}, f_{0,x})

	Only meaningful for genuinely unit-norm ``f0_vector`` (``phi``'s formula relies on
	it). Kept only for symmetry / for callers that already have a vector field on hand
	(e.g. a legacy checkpoint); fresh seeding should prefer
	:func:`sample_isotropic_theta_phi_dg0` instead (see the module docstring, section 4).

	Uses ``ufl_legacy.atan_2`` rather than ``dolfin.atan_2`` for the same reason
	documented in ``planar.theta_from_planar_vector``:
	``dolfin`` (2019.2.0.dev0) does not re-export the two-argument arctangent at its
	own top level.

	Args:
	    f0_vector (Any): A 3-component UFL/``dolfin`` expression for an existing unit
	        fiber vector.

	Returns:
	    Tuple[Any, Any]: ``(theta, phi)`` UFL scalar expressions.
	"""
	theta = ufl_legacy.atan_2(f0_vector[1], f0_vector[0])
	phi = dolfin.acos(f0_vector[2])
	return theta, phi


def sample_isotropic_theta_phi_dg0(
	mesh: dolfin.Mesh, seed: int = 0, family: str = "DG", degree: int = 0
) -> Tuple[dolfin.Function, dolfin.Function]:
	r"""Directly seeds ``(theta, phi)`` DG0 fields from a per-cell isotropic 3D draw.

	Bypasses the "build a vector field, then take its angle" round trip the 2D
	module needed (see the module docstring, section 4) by sampling each cell's
	:math:`(\theta,\phi)` independently and directly:

	.. math::
	    \theta \sim \mathrm{Uniform}[0, 2\pi), \qquad
	    \phi = \arccos(u),\ u \sim \mathrm{Uniform}[-1, 1]

	which is uniform on the sphere (unlike uniform-in-:math:`\phi` sampling -- see the
	module docstring's warning about pole clustering).

	**Partition-independent, reproducible seeding.** Each process only owns a subset
	of the mesh's cells (an MPI partition), and *which* cells a given rank owns is a
	mesh-partitioner implementation detail, not something this function should leak
	into the physical result. So instead of seeding a single global RNG stream and
	consuming it cell-by-cell in local order (which would give a different physical
	field under a different partition/process count for the exact same ``seed``),
	each cell draws from its *own* independent RNG stream keyed on
	``seed`` + that cell's global (partition-independent) index
	(``dolfin.Cell.global_index()``). This exactly mirrors the reproducibility this
	project's own :func:`fenicsoft.materials.orientation.generic.from_random_planar_field`
	achieves by drawing on a continuous field *before* the (partition-dependent) DG0
	projection -- just without needing that continuous intermediate.

	Args:
	    mesh (dolfin.Mesh): The computational domain mesh.
	    seed (int): Base random seed. Combined with each cell's global index to seed
	        that cell's own independent draw.
	    family (str): Finite element family; must be a cell-wise-constant space
	        (default ``"DG"``), matching ``theta``/``phi``'s own subsol space.
	    degree (int): Polynomial degree; must be 0.

	Returns:
	    Tuple[dolfin.Function, dolfin.Function]: ``(theta_fun, phi_fun)``, each a
	    scalar DG0 ``dolfin.Function`` with one independent isotropic draw per cell.

	Raises:
	    ValueError: If ``degree`` is not 0 (this function only samples one value per
	        cell; a higher-order cell-wise-constant space does not exist).
	"""
	if degree != 0:
		raise ValueError(f"sample_isotropic_theta_phi_dg0 only supports degree=0 (cell-wise constant), got {degree}.")

	space = dolfin.FunctionSpace(mesh, family, degree)
	theta_fun = dolfin.Function(space)
	phi_fun = dolfin.Function(space)

	dofmap = space.dofmap()
	num_local_cells = mesh.num_cells()

	theta_local = np.empty(num_local_cells, dtype=np.float64)
	phi_local = np.empty(num_local_cells, dtype=np.float64)
	local_dofs = np.empty(num_local_cells, dtype=np.int64)

	for cell in dolfin.cells(mesh):
		local_i = cell.index()
		global_i = cell.global_index()
		rng = np.random.default_rng(seed + int(global_i))
		theta_local[local_i] = rng.uniform(0.0, 2.0 * math.pi)
		u = rng.uniform(-1.0, 1.0)
		phi_local[local_i] = math.acos(u)
		# DG0 has exactly one dof per cell; cell_dofs returns process-local dof indices.
		local_dofs[local_i] = dofmap.cell_dofs(local_i)[0]

	theta_vec = theta_fun.vector()
	phi_vec = phi_fun.vector()
	full_theta = theta_vec.get_local()
	full_phi = phi_vec.get_local()
	full_theta[local_dofs] = theta_local
	full_phi[local_dofs] = phi_local
	theta_vec.set_local(full_theta)
	phi_vec.set_local(full_phi)
	theta_vec.apply("insert")
	phi_vec.apply("insert")

	return theta_fun, phi_fun


def _wrap_to_0_2pi(angle: ExprType) -> Any:
	r"""Wraps an arbitrary real UFL angle expression into :math:`[0, 2\pi)`, without ``floor``.

	Neither ``dolfin`` nor this project's pinned ``ufl_legacy`` re-exports a ``floor``
	function (unlike, say, ``numpy`` or plain Python's ``math``), so the usual
	``x - 2*pi*floor(x/(2*pi))`` reduction isn't available here. Instead this uses the
	same ``atan2(sin, cos)`` trick already relied on elsewhere in this module (see
	:func:`theta_phi_from_vector`'s own use of ``ufl_legacy.atan_2``): ``atan2`` returns
	the principal value of its inputs' angle in :math:`(-\pi, \pi]` for *any* real
	input, however large, since it only ever depends on ``angle`` through
	:math:`(\cos(angle), \sin(angle))` -- both exactly :math:`2\pi`-periodic. Shifting
	that principal value up by :math:`2\pi` whenever it's negative then lands in
	:math:`[0, 2\pi)`, exactly matching what a ``floor``-based reduction would give.

	Args:
	    angle (ExprType): Raw (possibly unwrapped, arbitrarily large) angle, radians.

	Returns:
	    Any: UFL scalar expression, in :math:`[0, 2\pi)`.
	"""
	principal = ufl_legacy.atan_2(dolfin.sin(angle), dolfin.cos(angle))  # in (-pi, pi]
	return dolfin.conditional(principal < 0.0, principal + 2.0 * math.pi, principal)


def canonical_theta_phi(theta: ExprType, phi: ExprType) -> Tuple[Any, Any]:
	r"""Branch-collapsed :math:`(\theta, \phi)` representative.

	Resolves the :math:`\mathbf{f}_0 \leftrightarrow -\mathbf{f}_0` redundancy.

	See the module docstring, section 2, for the full :math:`(\theta,\phi) \to
	(\theta+\pi, \pi-\phi)` symmetry this collapses. Picks the representative with
	:math:`\phi \in [0, \pi/2]`  (upper hemisphere) by flipping to the antipodal
	representative whenever the raw, unwrapped :math:`\phi` (first reduced mod
	:math:`2\pi` into :math:`[0,\pi]`... in practice ``phi`` stays near its physical
	range under the relaxation dynamics, but is not hard-clamped there -- see
	``planar``'s module docstring, section 4, for why the
	*genuine* solved unknowns are left unclamped) puts it in the lower hemisphere.

	This is the 3D analog of ``planar.wrapped_theta_degrees``,
	built the same way: as a genuine UFL expression (via ``dolfin.conditional``), so it
	can be registered as its own FOI pair and inspected directly in ParaView, with no
	post-processing step.

	Uses :func:`_wrap_to_0_2pi` (an ``atan2``-based reduction) rather than an explicit
	``floor``-based one for the :math:`2\pi` periodicity reductions below: neither
	``dolfin`` nor this project's pinned ``ufl_legacy`` exposes a ``floor`` function at
	all -- see :func:`_wrap_to_0_2pi`'s own docstring for why the ``atan2`` route is an
	exact, floor-free substitute for any real input.

	Args:
	    theta (ExprType): Raw (possibly unwrapped) azimuthal angle, radians.
	    phi (ExprType): Raw (possibly unwrapped) polar angle, radians.

	Returns:
	    Tuple[Any, Any]: ``(theta_disp, phi_disp)`` UFL scalar expressions, in
	    radians, with :math:`\phi_{disp} \in [0, \pi/2]` and
	    :math:`\theta_{disp} \in [0, 2\pi)`.

	.. warning::
	    Exactly one branch cut remains, at the equator (:math:`\phi_{disp} = \pi/2`)
	    -- unavoidable for any single-valued representation of the head/tail-symmetric
	    direction (:math:`\mathbb{RP}^2`, the real projective plane, is not
	    orientable/globally chartable by two continuous real numbers -- the exact 3D
	    analog of the single branch cut ``wrapped_theta_degrees`` has in 2D). A second,
	    coordinate (not physical) branch cut also exists at :math:`\theta = 0/2\pi`,
	    from the ``atan2``-style wrap of ``theta`` itself, and the usual pole
	    degeneracy remains at :math:`\phi_{disp} = 0` (theta undefined there).
	"""
	two_pi = 2.0 * math.pi

	phi_mod = _wrap_to_0_2pi(phi)  # in [0, 2*pi)
	phi_needs_reflection = phi_mod > math.pi
	phi_principal = dolfin.conditional(phi_needs_reflection, two_pi - phi_mod, phi_mod)  # in [0, pi]

	theta_mod = _wrap_to_0_2pi(theta)  # in [0, 2*pi)
	theta_principal = dolfin.conditional(phi_needs_reflection, theta_mod + math.pi, theta_mod)

	in_lower_hemisphere = phi_principal > (math.pi / 2.0)
	phi_disp = dolfin.conditional(in_lower_hemisphere, math.pi - phi_principal, phi_principal)
	theta_shifted = dolfin.conditional(in_lower_hemisphere, theta_principal + math.pi, theta_principal)
	theta_disp = _wrap_to_0_2pi(theta_shifted)  # re-wrap into [0, 2*pi)

	return theta_disp, phi_disp


def canonical_theta_phi_degrees(theta: ExprType, phi: ExprType) -> Tuple[Any, Any]:
	r"""Degrees-valued convenience wrapper around :func:`canonical_theta_phi`.

	Args:
	    theta (ExprType): Raw azimuthal angle, radians.
	    phi (ExprType): Raw polar angle, radians.

	Returns:
	    Tuple[Any, Any]: ``(theta_disp_deg, phi_disp_deg)``, in
	    :math:`[0, 360)` and :math:`[0, 90]` degrees respectively.
	"""
	theta_disp, phi_disp = canonical_theta_phi(theta, phi)
	to_deg = 180.0 / math.pi
	return theta_disp * to_deg, phi_disp * to_deg


def wrapped_theta_degrees(theta: ExprType) -> Any:
	r"""Azimuthal-only, period-:math:`\pi` display angle, for a single plane/slice in ParaView.

	Thin re-export of :func:`fenicsoft.materials.orientation.planar.wrapped_theta_degrees`,
	applied directly to the raw azimuthal angle :math:`\theta` alone -- deliberately
	ignoring :math:`\phi`. See the module docstring, section 5, for the full motivation
	(why this, and not :func:`canonical_theta_phi_degrees`, is the right display quantity
	when the region of interest is a single plane/slice) and for the formula itself
	(:func:`planar.wrapped_theta_degrees`'s own docstring, section 4).

	Meant purely for visualization/diagnostics (registered as its own FOI alongside
	:func:`canonical_theta_phi_degrees`'s pair, see e.g.
	``playground_biaxial_spherical.set_weak_form_and_bcs``) -- the genuine solved
	unknown remains the raw, unwrapped ``theta`` subsol; this function never replaces
	it, only adds a display-friendly derived quantity alongside it.

	Args:
	    theta (ExprType): Raw (possibly unwrapped) azimuthal angle, radians -- typically
	        ``problem.theta_subsol.subfunc`` or ``problem.theta_initial``, exactly as fed
	        to :func:`canonical_theta_phi_degrees`'s own ``theta`` argument.

	Returns:
	    Any: A UFL scalar expression, in :math:`[0, 180)` degrees. :math:`\theta` and
	    :math:`\theta + \pi` (holding :math:`\phi` fixed) always map to the same value.

	.. warning::
	    Drops :math:`\phi` entirely -- two fibers with the same :math:`\theta` but
	    opposite :math:`\phi` map to the same output here. See the module docstring,
	    section 5, and this function's own module-level warning there for when to
	    prefer :func:`canonical_theta_phi_degrees` instead (or alongside this one).
	"""
	return planar_mod.wrapped_theta_degrees(theta)
