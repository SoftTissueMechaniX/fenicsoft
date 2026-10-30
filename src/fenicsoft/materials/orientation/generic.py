r"""Unit fiber direction :math:`\mathbf{f}_0` as a UFL vector: fixed, from angles, random, dispersed; remodeling.

Every factory returns :math:`\mathbf{v}/\lVert\mathbf{v}\rVert` (:func:`from_vector`). Explicit remodeling updates a
DG0 ``f0`` in place towards the principal direction of :math:`\mathbf{C}` or of a driving tensor (stress):

.. math::
	\mathbf{f}_0 \leftarrow \frac{\mathbf{f}_0 + \alpha (\mathbf{v}_{target} - \mathbf{f}_0)}
	{\lVert \mathbf{f}_0 + \alpha (\mathbf{v}_{target} - \mathbf{f}_0) \rVert}, \qquad
	\alpha = \min(\Delta t / \tau_{eff}, 1)
"""

import math
from typing import Any, Union

import dolfin
import numpy as np
import ufl_legacy
from ufl_legacy.core.expr import Expr as UflExpr

from ...ufl_functions import macaulay

# Type alias for acceptable input expression types
ExprType = Union[
	float,
	dolfin.Constant,
	dolfin.Expression,
	dolfin.Function,
	dolfin.MultiMeshFunction,
	UflExpr,
]

VectorInputType = Union[
	tuple[ExprType, ExprType, ExprType],
	dolfin.Constant,  # To allow dolfin.Constant((1.0, 0.0, 0.0))
	dolfin.Expression,  # To allow vector-valued Expressions
	dolfin.Function,  # To allow Functions from VectorFunctionSpaces
	UflExpr,
]


def _to_expr(val: ExprType) -> UflExpr:
	r"""Wrap an ``int``/``float`` in a ``dolfin.Constant``; return other values unchanged."""
	if isinstance(val, (int, float)):
		return dolfin.Constant(val)
	return val


def _scalar_random_field(
	mesh: dolfin.Mesh,
	min_val: float,
	max_val: float,
	seed: int | None = None,
	family: str = "DG",
	degree: int = 0,
) -> dolfin.Function:
	r"""Scalar field with i.i.d. :math:`\mathcal{U}(min, max)` values drawn on the locally owned DOFs.

	``"DG"`` gives one value per cell (no spatial correlation); a continuous family (``"CG"``) gives one value per node,
	correlated over about one element size by the interpolation.

	Each process draws its own owned DOFs from the global ``numpy`` generator, so it runs in parallel without
	communication, but the field depends on the MPI partition (and every rank restarts from the same ``seed``). It is
	reproducible only for a fixed number of processes and partition.

	Args:
	    mesh: Mesh.
	    min_val: Lower bound of the uniform law.
	    max_val: Upper bound of the uniform law.
	    seed: ``numpy`` seed.
	    family: Element family.
	    degree: Element degree.

	Returns:
	    ``dolfin.Function`` of random values.
	"""
	if seed is not None:
		np.random.seed(seed)

	space = dolfin.FunctionSpace(mesh, family, degree)
	f_rand = dolfin.Function(space)

	local_size = f_rand.vector().local_size()
	random_values = np.random.uniform(min_val, max_val, local_size)

	f_rand.vector().set_local(random_values)
	f_rand.vector().apply("insert")

	return f_rand


def from_vector(vector: VectorInputType) -> UflExpr:
	r"""Normalized fiber direction :math:`\mathbf{v}/\lVert\mathbf{v}\rVert`.

	``v`` is returned unnormalized where :math:`\lVert\mathbf{v}\rVert \le` ``DOLFIN_EPS`` (no division by 0).

	Args:
	    vector: ``(x, y, z)`` components or a UFL vector (``Constant``, ``Expression``, ``Function``).

	Returns:
	    UFL unit vector.
	"""
	if isinstance(vector, (tuple, list)):
		v = dolfin.as_vector([_to_expr(comp) for comp in vector])
	else:
		v = vector

	# Normalize using UFL tensor algebra to enforce mathematically valid fibers
	norm = dolfin.sqrt(dolfin.inner(v, v))
	return dolfin.conditional(norm > dolfin.DOLFIN_EPS, v / norm, v)


def from_direction_angles(
	alpha: ExprType,
	beta: ExprType,
	gamma: ExprType,
	in_degrees: bool = True,
) -> UflExpr:
	r"""Fiber direction from the direction angles to the X, Y, Z axes, normalized.

	.. math::
		\mathbf{f}_0 \propto (\cos\alpha, \cos\beta, \cos\gamma)

	Args:
	    alpha: Angle to the X axis.
	    beta: Angle to the Y axis.
	    gamma: Angle to the Z axis.
	    in_degrees: Angles in degrees (else radians).

	Returns:
	    UFL unit vector.
	"""
	a = _to_expr(alpha)
	b = _to_expr(beta)
	g = _to_expr(gamma)

	if in_degrees:
		factor = dolfin.Constant(math.pi / 180.0)
		a = a * factor
		b = b * factor
		g = g * factor

	vx = dolfin.cos(a)
	vy = dolfin.cos(b)
	vz = dolfin.cos(g)

	return from_vector(dolfin.as_vector((vx, vy, vz)))


def from_spherical_angles(
	polar_angle: ExprType,
	azimuth_angle: ExprType,
	in_degrees: bool = True,
) -> UflExpr:
	r"""Fiber direction from spherical angles (polar :math:`\theta` from Z, azimuth :math:`\phi` from X).

	.. math::
		\mathbf{f}_0 = (\sin\theta \cos\phi, \sin\theta \sin\phi, \cos\theta)

	.. warning::
		Physics (ISO 80000-2) convention, opposite to :mod:`~fenicsoft.materials.orientation.spherical` where
		:math:`\theta` is the azimuth and :math:`\phi` the polar angle. Equivalence (radians):
		``from_spherical_angles(phi, theta, in_degrees=False) == spherical.f0_from_theta_phi(theta, phi)``.

	Args:
	    polar_angle: :math:`\theta` (may be a UFL expression of the coordinates).
	    azimuth_angle: :math:`\phi`.
	    in_degrees: Angles in degrees (else radians).

	Returns:
	    UFL unit vector.
	"""
	theta = _to_expr(polar_angle)
	phi = _to_expr(azimuth_angle)

	if in_degrees:
		factor = dolfin.Constant(math.pi / 180.0)
		theta = theta * factor
		phi = phi * factor

	vx = dolfin.sin(theta) * dolfin.cos(phi)
	vy = dolfin.sin(theta) * dolfin.sin(phi)
	vz = dolfin.cos(theta)

	return from_vector(dolfin.as_vector((vx, vy, vz)))


def from_random_field(
	mesh: dolfin.Mesh,
	family: str = "DG",
	degree: int = 0,
	seed: int | None = None,
) -> UflExpr:
	r"""Random fiber field: each vector DOF component :math:`\sim \mathcal{U}(-1, 1)`, then normalized.

	The vector has ``mesh.geometry().dim()`` components (2 on a 2D mesh, 3 on a 3D mesh), as built by
	``dolfin.VectorFunctionSpace``. Normalizing a uniform draw in the cube is not uniform on the sphere (directions
	are biased towards the diagonals); use
	:func:`~fenicsoft.materials.orientation.spherical.sample_isotropic_theta_phi_dg0` for an isotropic field.

	The values are drawn on the locally owned DOFs as in :func:`_scalar_random_field`: no communication, but the field
	depends on the MPI partition (reproducible only for a fixed number of processes); the partition-independent
	alternative is :func:`~fenicsoft.materials.orientation.spherical.sample_isotropic_theta_phi_dg0`.

	Args:
	    mesh: Mesh.
	    family: Element family (``"DG"``: per cell).
	    degree: Element degree.
	    seed: ``numpy`` seed (same on every rank).

	Returns:
	    UFL unit vector of size ``mesh.geometry().dim()``.
	"""
	if seed is not None:
		np.random.seed(seed)

	# Initialize the space and function
	space = dolfin.VectorFunctionSpace(mesh, family, degree)
	f_rand = dolfin.Function(space)

	# Owned DOFs only: no communication, but the values depend on the MPI partition
	# We sample between -1 and 1 for all components
	local_size = f_rand.vector().local_size()
	random_values = np.random.uniform(-1.0, 1.0, local_size)

	# Assign local values and update ghost values
	f_rand.vector().set_local(random_values)
	f_rand.vector().apply("insert")

	# Delegate to from_vector to apply the UFL normalization constraint
	return from_vector(f_rand)


def from_random_planar_field(
	mesh: dolfin.Mesh,
	normal_axis: int = 2,
	family: str = "CG",
	degree: int = 1,
	seed: int | None = None,
) -> UflExpr:
	r"""Random in-plane isotropic fiber field, orthogonal to ``normal_axis``.

	.. math::
		\mathbf{f}_0 = \cos\theta\, \mathbf{e}_1 + \sin\theta\, \mathbf{e}_2, \qquad \theta \sim \mathcal{U}(0, 2\pi)

	with :math:`(\mathbf{e}_1, \mathbf{e}_2)` the two other Cartesian axes. For thin tissue slabs (e.g.
	:mod:`fenicsoft.mesh_geometries.microtissue_pillars`) whose reference state has no preferred direction, as in the
	biaxially constrained state of Mostert et al. (2026), Commun Biol, https://doi.org/10.1038/s42003-026-10121-2
	(modeling choice: the paper's seeding procedure was not checked). Use :func:`from_dispersed_direction` instead when
	there is a mean direction.

	The default ``"CG"`` angle field is spatially correlated over about one element (``"DG"`` would give uncorrelated
	cells); project afterwards to the space the material needs (e.g. DG0).

	Args:
	    mesh: Mesh.
	    normal_axis: Index (0, 1, 2) of the thickness axis.
	    family: Element family of :math:`\theta`.
	    degree: Element degree of :math:`\theta`.
	    seed: ``numpy`` seed.

	Returns:
	    UFL unit vector with zero ``normal_axis`` component.

	Raises:
	    ValueError: If ``normal_axis`` is not 0, 1 or 2.
	"""
	axes = [0, 1, 2]
	if normal_axis not in axes:
		raise ValueError(f"normal_axis must be 0, 1, or 2; got {normal_axis}.")
	axes.remove(normal_axis)
	in_plane_axis_1, in_plane_axis_2 = axes

	theta = _scalar_random_field(mesh, 0.0, 2.0 * math.pi, seed, family=family, degree=degree)

	components: list[ExprType] = [dolfin.Constant(0.0), dolfin.Constant(0.0), dolfin.Constant(0.0)]
	components[in_plane_axis_1] = dolfin.cos(theta)  # type: ignore
	components[in_plane_axis_2] = dolfin.sin(theta)  # type: ignore

	# cos(theta)^2 + sin(theta)^2 == 1 already, but routing through
	# from_vector keeps this function consistent with every other factory
	# method's normalization convention and stays robust to future edits.
	return from_vector(tuple(components))  # type: ignore


def from_dispersed_direction(
	mean_direction: VectorInputType,
	mesh: dolfin.Mesh,
	max_angle: ExprType,
	in_degrees: bool = True,
	seed: int | None = None,
) -> UflExpr:
	r"""Fiber direction drawn uniformly in a cone of half-angle :math:`\theta_{max}` around a mean direction.

	With :math:`(\mathbf{t}_1, \mathbf{t}_2, \mathbf{f}_0)` an orthonormal basis built in UFL (so ``mean_direction``
	may vary in space) and :math:`u, v \sim \mathcal{U}(0, 1)` per DG0 cell (uniform on the spherical cap):

	.. math::
		\cos\theta = 1 - u (1 - \cos\theta_{max}), \quad \phi = 2\pi v, \qquad
		\mathbf{f} = \sin\theta \cos\phi\, \mathbf{t}_1 + \sin\theta \sin\phi\, \mathbf{t}_2 + \cos\theta\, \mathbf{f}_0

	:math:`\mathbf{t}_1` uses :math:`\mathbf{e}_y` instead of :math:`\mathbf{e}_x` when :math:`|f_{0,x}| > 0.95`
	(avoids a zero cross product). ``v`` uses ``seed + 1`` so that ``u`` and ``v`` are uncorrelated.

	Args:
	    mean_direction: Mean direction (tuple or UFL vector).
	    mesh: Mesh of the random fields.
	    max_angle: :math:`\theta_{max}`.
	    in_degrees: ``max_angle`` in degrees (else radians).
	    seed: ``numpy`` seed.

	Returns:
	    UFL unit vector.
	"""
	f0 = from_vector(mean_direction)
	theta_max = _to_expr(max_angle)

	if in_degrees:
		factor = dolfin.Constant(math.pi / 180.0)
		theta_max = theta_max * factor

	# Generate fundamental uniform noise fields for mapping
	# Note: We offset the seed to ensure u and v are uncorrelated
	u_rand = _scalar_random_field(mesh, 0.0, 1.0, seed)
	v_rand = _scalar_random_field(mesh, 0.0, 1.0, seed + 1 if seed is not None else None)

	# Establish an arbitrary orthogonal basis (t1, t2) around f0
	# We conditionally select a reference vector to avoid cross-product zero-vectors
	e_x = dolfin.as_vector((1.0, 0.0, 0.0))
	e_y = dolfin.as_vector((0.0, 1.0, 0.0))
	f0_x = dolfin.inner(f0, e_x)

	# If f0 is nearly parallel to e_x, use e_y instead
	ref_vec = dolfin.conditional(f0_x**2 > 0.95**2, e_y, e_x)

	t1 = dolfin.cross(ref_vec, f0)
	t1 = t1 / dolfin.sqrt(dolfin.inner(t1, t1))  # Normalize t1
	t2 = dolfin.cross(f0, t1)  # t2 is already normalized by construction

	# Compute local dispersion angles based on spherical cap mapping
	cos_theta_max = dolfin.cos(theta_max)
	cos_theta = 1.0 - u_rand * (1.0 - cos_theta_max)

	# Protect sqrt against machine precision negatives
	sin_theta = dolfin.sqrt(macaulay(1.0 - cos_theta**2))
	phi = 2.0 * dolfin.pi * v_rand

	# Assemble the dispersed vector in the local frame
	disp_x = sin_theta * dolfin.cos(phi) * t1
	disp_y = sin_theta * dolfin.sin(phi) * t2
	disp_z = cos_theta * f0

	f_disp = disp_x + disp_y + disp_z

	# Return with a final normalization pass to guarantee numerical stability
	return from_vector(f_disp)


def remodel_fibers_strain(
	f0_function: ExprType,
	kinematics: Any,
	dt: float,
	tau: float = 1.0,
	space_tensor: dolfin.TensorFunctionSpace = None,  # Passed to avoid memory leaks #type: ignore
	trigger_threshold: float = 1e-3,
	norm_eps: float = 1e-12,
) -> None:
	r"""Explicit Euler step of a DG0 ``f0`` (3D, in place) towards the largest principal stretch.

	.. math::
		\dot{\mathbf{f}}_0 = \frac{1}{\tau_{eff}} (\mathbf{v}_{target} - \mathbf{f}_0), \qquad
		\tau_{eff} = \frac{\tau}{\lambda}, \quad \lambda = \sqrt{\lambda_{max}(\mathbf{C})}

	:math:`\mathbf{C}` is projected to DG0; :math:`\mathbf{v}_{target}` is its eigenvector of largest eigenvalue,
	flipped to :math:`\mathbf{v}_{target} \cdot \mathbf{f}_0 \ge 0` (no :math:`180^\circ` jumps). Update (module
	docstring) only where :math:`\lambda_{max} - \lambda_{min} \ge` ``trigger_threshold`` and the updated norm exceeds
	``norm_eps``. :math:`\lambda_{max}` is floored at :math:`10^{-8}` under the square root.

	Args:
	    f0_function: DG0 vector ``Function`` of the fibers, updated in place.
	    kinematics: Kinematics providing ``C``.
	    dt: Time step.
	    tau: Remodeling time :math:`\tau`.
	    space_tensor: Pre-allocated DG0 tensor space (avoids re-creating one, i.e. memory growth, at each call).
	    trigger_threshold: Minimum eigenvalue spread (undeformed or isotropic cells are skipped).
	    norm_eps: Minimum norm of the updated vector; smaller ones are skipped, not normalized (noise blow-up).

	Raises:
	    TypeError: If ``f0_function`` is not a ``dolfin.Function``.
	"""
	if not isinstance(f0_function, dolfin.Function):
		raise TypeError("f0_function must be a dolfin.Function to allow state updates.")

	mesh = f0_function.function_space().mesh()
	cauchy_green = kinematics.C

	# Prevent memory leaks by reusing the tensor space if provided
	if space_tensor is None:
		space_tensor = dolfin.TensorFunctionSpace(mesh, "DG", 0)

	# Project C to DG0
	cauchy_green_proj = dolfin.project(cauchy_green, space_tensor, solver_type="cg", preconditioner_type="jacobi")

	# Extract underlying numerical arrays
	cauchy_green_array = cauchy_green_proj.vector().get_local().reshape(-1, 3, 3)
	f0_array = f0_function.vector().get_local().reshape(-1, 3)

	# Vectorized Eigenvalue Decomposition
	# np.linalg.eigh handles (N, 3, 3) arrays natively
	eigenvalues, eigenvectors = np.linalg.eigh(cauchy_green_array)

	max_eigenvalues = eigenvalues[:, -1]
	min_eigenvalues = eigenvalues[:, 0]
	v_targets = eigenvectors[:, :, -1]

	# Stability Fix: Boolean mask for elements that are sufficiently deformed
	active_mask = (max_eigenvalues - min_eigenvalues) >= trigger_threshold

	# Vectorized Math Updates
	stretch_lambda = np.sqrt(np.maximum(max_eigenvalues, 1e-8))
	tau_eff = tau / stretch_lambda

	# Prevent 180-degree flipping artifacts (Vectorized dot product)
	# np.sum along axis 1 gives the element-wise dot product of shape (N,)
	dots = np.sum(v_targets * f0_array, axis=1)

	# Flip targets where the dot product is negative using boolean indexing
	v_targets[dots < 0] *= -1

	# Explicit Euler update with safety clamp
	# Add np.newaxis to broadcast the (N,) alpha array against the (N, 3) vector arrays
	alpha = np.minimum(dt / tau_eff, 1.0)[:, np.newaxis]
	f_new = f0_array + alpha * (v_targets - f0_array)

	# STABILITY FIX: Exclude degenerate (near-zero norm) updates from the active
	# mask instead of dividing by a clamped epsilon, which could otherwise blow
	# up the resulting vector by a factor up to `1 / norm_eps`.
	norms = np.linalg.norm(f_new, axis=1, keepdims=True)
	well_posed_mask = active_mask & (norms[:, 0] > norm_eps)
	f_new_normalized = np.divide(f_new, norms, out=np.zeros_like(f_new), where=norms > norm_eps)

	# Apply updates ONLY to the active, well-posed elements
	new_f0_array = np.copy(f0_array)
	new_f0_array[well_posed_mask] = f_new_normalized[well_posed_mask]

	# Push data back to FEniCS
	f0_function.vector().set_local(new_f0_array.flatten())
	f0_function.vector().apply("insert")


def _check_activation_source(active_material: Any) -> None:
	r"""Check that ``active_material`` exposes a dimensionless activation ``current_activation``.

	Args:
	    active_material: Active law driving the remodeling.

	Raises:
	    TypeError: If ``current_activation`` is missing (e.g. the isotropic active law, which only exposes the
	        dimensional power ``current_power`` in Pa: :math:`p\,\Delta t` would not be a time).
	"""
	if not hasattr(active_material, "current_activation"):
		raise TypeError(
			f"{type(active_material).__name__} has no 'current_activation': the remodeling triggers need a "
			"dimensionless activation alpha in [0, 1] (e.g. the Hill active law)."
		)


def _dg0_tensor_space(f0_target: Any, space_tensor: dolfin.FunctionSpace | None) -> dolfin.FunctionSpace | None:
	r"""Return ``space_tensor``, or a new DG0 ``TensorFunctionSpace`` on the mesh of ``f0_target`` if it is ``None``.

	Args:
	    f0_target: Fiber ``Function``.
	    space_tensor: Cached space, or ``None``.

	Returns:
	    The DG0 tensor space; ``None`` if ``f0_target`` is not a ``dolfin.Function`` (the remodeling function then
	    raises its ``TypeError``).
	"""
	if space_tensor is None and isinstance(f0_target, dolfin.Function):
		space_tensor = dolfin.TensorFunctionSpace(f0_target.function_space().mesh(), "DG", 0)
	return space_tensor


class RemodelTriggerStrain:
	r"""Callback running :func:`remodel_fibers_strain` while the cells are active.

	When :math:`p_{act} >` ``remodel_threshold``, remodels with :math:`\Delta t_{eff} = p_{act}\, \Delta t`.
	``active_material`` must expose a dimensionless activation ``current_activation`` :math:`\in [0, 1]` (e.g. the
	Hill active law; the isotropic active law, with its power ``current_power`` in Pa, is rejected). :math:`\Delta t` is
	its ``current_dt`` if set, else ``initial_dt``. The DG0 tensor space is built once (first remodeling) and reused.

	Attributes:
	    f0_target: Fiber ``Function`` updated in place.
	    kinematics: Kinematics providing ``C``.
	    tau: Remodeling time :math:`\tau`.
	    active_mat: Active material giving :math:`p_{act}`.
	    remodel_threshold: Activation above which the cells remodel.
	    initial_dt: Fallback time step.
	    space_tensor: Cached DG0 tensor space passed to :func:`remodel_fibers_strain`.
	"""

	def __init__(
		self,
		f0_target: ExprType,
		kinematics: Any,
		tau: float,
		active_material: Any,
		remodel_threshold: float,
		initial_dt: float,
		space_tensor: dolfin.FunctionSpace | None = None,
	) -> None:
		r"""Store the remodeling inputs.

		Args:
		    f0_target: DG0 vector ``Function`` of the fibers.
		    kinematics: Kinematics providing ``C``.
		    tau: Remodeling time :math:`\tau`.
		    active_material: Active material giving ``current_activation``.
		    remodel_threshold: Activation above which the cells remodel.
		    initial_dt: Time step used when the material has no ``current_dt``.
		    space_tensor: Pre-allocated DG0 tensor space (built at the first remodeling if ``None``).

		Raises:
		    TypeError: If ``active_material`` has no ``current_activation``.
		"""
		_check_activation_source(active_material)
		self.f0_target = f0_target
		self.kinematics = kinematics
		self.tau = tau
		self.active_mat = active_material
		self.remodel_threshold = remodel_threshold
		self.initial_dt = initial_dt
		self.space_tensor = space_tensor

	def __call__(self, _: float) -> float:
		r"""Remodel with :math:`\Delta t_{eff} = p_{act} \Delta t` if :math:`p_{act} >` ``remodel_threshold``.

		Args:
		    _: Time argument of the callback (unused).

		Returns:
		    Nominal time step :math:`\Delta t`.
		"""
		p_act = self.active_mat.current_activation
		nominal_dt = getattr(self.active_mat, "current_dt", self.initial_dt)

		if p_act > self.remodel_threshold:
			effective_dt = nominal_dt * p_act
			self.space_tensor = _dg0_tensor_space(self.f0_target, self.space_tensor)
			remodel_fibers_strain(
				f0_function=self.f0_target,
				kinematics=self.kinematics,
				dt=effective_dt,
				tau=self.tau,
				space_tensor=self.space_tensor,
			)

		return float(nominal_dt)


def remodel_fibers_stress(
	f0_function: ExprType,
	driving_tensor: UflExpr,
	dt: float,
	tau: float = 1.0,
	space_tensor: dolfin.TensorFunctionSpace = None,  # type: ignore
	trigger_threshold: float = 1e-3,
	norm_eps: float = 1e-12,
) -> None:
	r"""Explicit Euler step of a DG0 ``f0`` (3D, in place) towards a tensor principal direction.

	.. math::
		\dot{\mathbf{f}}_0 = \frac{1}{\tau} (\mathbf{v}_{target} - \mathbf{f}_0)

	Same algorithm as :func:`remodel_fibers_strain` with the DG0 projection of ``driving_tensor`` instead of
	:math:`\mathbf{C}` and no stretch scaling of :math:`\tau`.

	Args:
	    f0_function: DG0 vector ``Function`` of the fibers, updated in place.
	    driving_tensor: UFL tensor driving the alignment (e.g. Cauchy stress).
	    dt: Time step.
	    tau: Remodeling time :math:`\tau`.
	    space_tensor: Pre-allocated DG0 tensor space (avoids memory growth).
	    trigger_threshold: Minimum eigenvalue spread (no distinct principal direction: skipped).
	    norm_eps: Minimum norm of the updated vector; smaller ones are skipped, not normalized.

	Raises:
	    TypeError: If ``f0_function`` is not a ``dolfin.Function``.
	"""
	if not isinstance(f0_function, dolfin.Function):
		raise TypeError("f0_function must be a dolfin.Function to allow state updates.")

	mesh = f0_function.function_space().mesh()

	# Prevent memory leaks by reusing the tensor space if provided
	if space_tensor is None:
		space_tensor = dolfin.TensorFunctionSpace(mesh, "DG", 0)

	# Project the driving tensor to DG0
	tensor_proj = dolfin.project(driving_tensor, space_tensor, solver_type="cg", preconditioner_type="jacobi")

	# Extract underlying numerical arrays
	tensor_array = tensor_proj.vector().get_local().reshape(-1, 3, 3)
	f0_array = f0_function.vector().get_local().reshape(-1, 3)

	# Vectorized Eigenvalue Decomposition
	eigenvalues, eigenvectors = np.linalg.eigh(tensor_array)

	max_eigenvalues = eigenvalues[:, -1]
	min_eigenvalues = eigenvalues[:, 0]
	v_targets = eigenvectors[:, :, -1]

	# Stability Fix: Boolean mask for elements that have a distinct principal direction
	active_mask = (max_eigenvalues - min_eigenvalues) >= trigger_threshold

	# Vectorized Math Updates
	# Prevent 180-degree flipping artifacts (Vectorized dot product)
	dots = np.sum(v_targets * f0_array, axis=1)
	v_targets[dots < 0] *= -1

	# Explicit Euler update (alpha is a scalar here, not an array like in strain!)
	alpha = min(dt / tau, 1.0)
	f_new = f0_array + alpha * (v_targets - f0_array)

	# STABILITY FIX: Exclude degenerate (near-zero norm) updates from the active
	# mask instead of dividing by a clamped epsilon, which could otherwise blow
	# up the resulting vector by a factor up to `1 / norm_eps`.
	norms = np.linalg.norm(f_new, axis=1, keepdims=True)
	well_posed_mask = active_mask & (norms[:, 0] > norm_eps)
	f_new_normalized = np.divide(f_new, norms, out=np.zeros_like(f_new), where=norms > norm_eps)

	# Apply updates ONLY to the active, well-posed elements
	new_f0_array = np.copy(f0_array)
	new_f0_array[well_posed_mask] = f_new_normalized[well_posed_mask]

	# Push data back to FEniCS
	f0_function.vector().set_local(new_f0_array.flatten())
	f0_function.vector().apply("insert")


class RemodelTriggerStress:
	r"""Callback running :func:`remodel_fibers_stress` while the cells are active.

	Anchored active cells align with the direction of highest resistance (stress) rather than of largest
	deformation. Same activation rule, requirements and space caching as :class:`RemodelTriggerStrain`.

	Attributes:
	    f0_target: Fiber ``Function`` updated in place.
	    driving_tensor: UFL tensor driving the alignment (usually stress).
	    tau: Remodeling time :math:`\tau`.
	    active_mat: Active material giving :math:`p_{act}`.
	    remodel_threshold: Activation above which the cells remodel.
	    initial_dt: Fallback time step.
	    space_tensor: Cached DG0 tensor space passed to :func:`remodel_fibers_stress`.
	"""

	def __init__(
		self,
		f0_target: ExprType,
		driving_tensor: UflExpr,
		tau: float,
		active_material: Any,
		remodel_threshold: float,
		initial_dt: float,
		space_tensor: dolfin.FunctionSpace | None = None,
	) -> None:
		r"""Store the remodeling inputs.

		Args:
		    f0_target: DG0 vector ``Function`` of the fibers.
		    driving_tensor: UFL tensor driving the alignment.
		    tau: Remodeling time :math:`\tau`.
		    active_material: Active material giving ``current_activation``.
		    remodel_threshold: Activation above which the cells remodel.
		    initial_dt: Time step used when the material has no ``current_dt``.
		    space_tensor: Pre-allocated DG0 tensor space (built at the first remodeling if ``None``).

		Raises:
		    TypeError: If ``active_material`` has no ``current_activation``.
		"""
		_check_activation_source(active_material)
		self.f0_target = f0_target
		self.driving_tensor = driving_tensor
		self.tau = tau
		self.active_mat = active_material
		self.remodel_threshold = remodel_threshold
		self.initial_dt = initial_dt
		self.space_tensor = space_tensor

	def __call__(self, _: float) -> float:
		r"""Remodel with :math:`\Delta t_{eff} = p_{act} \Delta t` if :math:`p_{act} >` ``remodel_threshold``.

		Args:
		    _: Time argument of the callback (unused).

		Returns:
		    Nominal time step :math:`\Delta t`.
		"""
		p_act = self.active_mat.current_activation
		nominal_dt = getattr(self.active_mat, "current_dt", self.initial_dt)

		if p_act > self.remodel_threshold:
			effective_dt = nominal_dt * p_act
			self.space_tensor = _dg0_tensor_space(self.f0_target, self.space_tensor)
			remodel_fibers_stress(
				f0_function=self.f0_target,
				driving_tensor=self.driving_tensor,
				dt=effective_dt,
				tau=self.tau,
				space_tensor=self.space_tensor,
			)

		return float(nominal_dt)


def project_and_normalize(
	expr: UflExpr,
	target_space: dolfin.FunctionSpace,
	norm_eps: float = 1e-12,
	**project_kwargs: Any,
) -> dolfin.Function:
	r"""Project a fiber expression on a Lagrange vector space, then normalize each nodal vector.

	``dolfin.project`` loses the unit norm where the direction varies within a cell. Each DOF block of a Lagrange
	``VectorFunctionSpace`` is a nodal value, so dividing it by its norm is exact at the nodes (a second L2 projection
	would over/undershoot). Unit norm holds at the nodes only: between CG nodes the interpolant is not unit; DG0 is
	unit everywhere.

	Args:
	    expr: Fiber UFL expression.
	    target_space: Lagrange ``VectorFunctionSpace`` (CG or DG, any degree).
	    norm_eps: Blocks with a norm :math:`\le` ``norm_eps`` are left unnormalized.
	    **project_kwargs: Forwarded to ``dolfin.project`` (e.g. ``solver_type``).

	Returns:
	    ``dolfin.Function`` on ``target_space`` with unit nodal vectors.
	"""
	raw: dolfin.Function = dolfin.project(expr, target_space, **project_kwargs)  # type: ignore

	value_dim = target_space.num_sub_spaces()
	local_array = raw.vector().get_local().reshape(-1, value_dim)

	norms = np.linalg.norm(local_array, axis=1, keepdims=True)
	normalized = np.divide(local_array, norms, out=np.copy(local_array), where=norms > norm_eps)

	raw.vector().set_local(normalized.flatten())
	raw.vector().apply("insert")

	return raw


def fiber_reorientation_angle(
	f_current: VectorInputType,
	f_reference: VectorInputType,
	signed: bool = False,
	in_plane_normal: VectorInputType = (1.0, 0.0, 0.0),
	in_degrees: bool = False,
) -> UflExpr:
	r"""Angle between a current and a reference fiber direction (scalar UFL, to project for a map).

	Fibers have no polarity, so the unsigned angle is acute; the signed one uses the rotation sense about
	:math:`\hat{\mathbf{n}}` (e.g. opposite senses on the traction and compression sides in bending):

	.. math::
		\theta = \operatorname{atan2}(\lVert \hat{\mathbf{f}}_{cur} - c\, \hat{\mathbf{f}}_{ref} \rVert,\ |c|)
		\in [0, \pi/2], \quad c = \hat{\mathbf{f}}_{cur} \cdot \hat{\mathbf{f}}_{ref},
		\qquad \theta_{signed} = \operatorname{sign}\left(c\,(\hat{\mathbf{f}}_{ref} \times \hat{\mathbf{f}}_{cur})
		\cdot \hat{\mathbf{n}}\right) \theta

	The factor :math:`c` gives the sense of the acute rotation from the reference fiber *line* to the current one:
	when :math:`c < 0` the current vector is anti-aligned, and the acute rotation is opposite to the one from
	:math:`\hat{\mathbf{f}}_{ref}` to :math:`\hat{\mathbf{f}}_{cur}` (e.g. :math:`\hat{\mathbf{f}}_{cur}` at
	170 deg from :math:`\mathbf{e}_x` about :math:`\mathbf{e}_z` gives :math:`-10` deg).

	``atan2`` of (sine, cosine) needs no clamp and stays accurate at 0 and :math:`\pi/2`, where ``acos`` loses digits;
	any dimension (no cross product in the unsigned angle). The signed angle assumes a nearly planar
	reorientation (both fibers close to the plane normal to :math:`\hat{\mathbf{n}}`); sign is +1 when
	:math:`c\,(\hat{\mathbf{f}}_{ref} \times \hat{\mathbf{f}}_{cur}) \cdot \hat{\mathbf{n}} = 0`.

	Args:
	    f_current: Current fiber direction (tuple or UFL vector).
	    f_reference: Reference direction (e.g. initial fibers, beam axis).
	    signed: Return :math:`\theta_{signed}`.
	    in_plane_normal: :math:`\hat{\mathbf{n}}`, used only if ``signed``.
	    in_degrees: Return degrees (else radians).

	Returns:
	    Scalar UFL expression of the angle.
	"""
	f_curr = from_vector(f_current)
	f_ref = from_vector(f_reference)

	cos_theta = dolfin.inner(f_curr, f_ref)
	orthogonal_part = f_curr - cos_theta * f_ref  # norm = sin(theta)
	# Fibers carry no polarity: |cos| folds to the acute angle in [0, pi/2].
	theta = ufl_legacy.atan_2(dolfin.sqrt(dolfin.inner(orthogonal_part, orthogonal_part)), abs(cos_theta))  # type: ignore

	if signed:
		normal = from_vector(in_plane_normal)
		# The triple product gives the sense of the rotation f_ref -> f_curr; multiplying by
		# cos_theta flips it when f_curr is anti-aligned (c < 0), since theta is the acute
		# angle between the fiber lines, i.e. the rotation f_ref -> -f_curr.
		# +1.0 is returned when the product vanishes: either the fibers are (anti)parallel
		# (theta = 0) or orthogonal (theta = pi/2, where +/- pi/2 describe the same line),
		# so the arbitrary choice does not change the fiber line.
		triple_product = dolfin.inner(dolfin.cross(f_ref, f_curr), normal)
		rotation_sense = dolfin.conditional(triple_product * cos_theta < 0.0, -1.0, 1.0)
		theta = rotation_sense * theta

	if in_degrees:
		theta = theta * dolfin.Constant(180.0 / math.pi)

	return theta  # type: ignore[return-value]
