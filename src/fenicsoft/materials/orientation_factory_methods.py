"""Fiber orientation factory methods for anisotropic active stress models.

This module provides functional methods to compute and normalize a 3D unit
vector representing the fiber direction (f0). These functions generate UFL
(Unified Form Language) expressions from physical angles, standard spherical
coordinates, random noise, or an existing spatially varying FEniCS field.
All resulting vectors are rigorously normalized to guarantee a unit magnitude
during finite element assembly.
"""

import math
from typing import Any, Union

import dolfin
import numpy as np
from ufl_legacy.core.expr import Expr as UflExpr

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
	"""Convert raw numerical values into FEniCS Constants safely.

	This internal helper ensures that standard Python floats and integers
	are seamlessly converted to `dolfin.Constant` objects, while passing
	existing FEniCS functions or UFL expressions through untouched.

	Args:
	    val: The input value, which can be a number or an existing UFL expression.

	Returns:
	    UflExpr: A UFL-compatible expression or FEniCS Constant.
	"""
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
	"""Generate a uniform scalar random field for UFL coordinate mapping.

	Args:
	    mesh: The dolfin mesh.
	    min_val: Minimum value of the uniform distribution.
	    max_val: Maximum value of the uniform distribution.
	    seed: Optional numpy random seed.
	    family: The finite element family for the underlying random DOFs.
	        Defaults to "DG" (one independent random value per element, no
	        spatial correlation), matching every pre-existing caller of this
	        helper. Passing a continuous family (e.g. "CG") instead assigns
	        one independent random value per *node*; since a continuous space
	        interpolates linearly between its nodal values within each
	        element, this yields a genuinely spatially-correlated field
	        (correlation length on the order of the local element size)
	        rather than an uncorrelated per-element "salt and pepper" pattern
	        -- see :func:`from_random_planar_field`, which relies on this.
	    degree: The finite element degree paired with ``family``. Defaults to
	        0 (matching "DG" above).

	Returns:
	    dolfin.Function: A function on the requested space, populated with
	    random scalar values at each of its (local) degrees of freedom.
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
	"""Create and normalize a fiber orientation expression from a raw 3D vector.

	If a pre-interpolated FEniCS Function or UFL Expression is provided,
	it is wrapped in a UFL normalization routine to guarantee a strict
	unit magnitude during the finite element assembly.

	Examples:
	    .. code-block:: python

	        import dolfin
	        from fenicsoft.materials import fiber_orientation

	        mesh = dolfin.UnitCubeMesh(10, 10, 10)
	        V = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	        # Use an existing interpolated field
	        f0_interp = dolfin.Function(V)
	        f0_expr = fiber_orientation.from_vector(f0_interp)

	Args:
	    vector: The spatial components (x, y, z) as a tuple of expressions,
	        or an existing UFL vector expression.

	Returns:
	    UflExpr: The normalized 3D unit vector expression for UFL forms.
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
	r"""Compute a normalized fiber orientation from physical direction angles.

	Constructs a directional vector relative to the Cartesian axes. The
	resulting vector is automatically normalized using UFL tensor algebra.

	Maths:
	    For direction angles (:math:`\alpha,\, \beta,\, \gamma`) relative
	    to the X, Y, and Z axes respectively:

	    .. math::
	       f_{0_x} = \cos(\alpha)

	       f_{0_y} = \cos(\beta)

	       f_{0_z} = \cos(\gamma)

	Examples:
	    .. code-block:: python

	        from fenicsoft.materials import fiber_orientation

	        # Global constant orientation (angles in degrees)
	        f0_expr = fiber_orientation.from_direction_angles(45.0, 45.0, 90.0)

	Args:
	    alpha: Angle relative to the X-axis.
	    beta: Angle relative to the Y-axis.
	    gamma: Angle relative to the Z-axis.
	    in_degrees: Whether the input angles are in degrees. Defaults to True.

	Returns:
	    UflExpr: The normalized 3D unit vector expression for UFL forms.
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
	r"""Compute a normalized fiber orientation from standard spherical coordinates.

	Constructs a directional vector using polar and azimuthal angles. The
	resulting vector is automatically normalized using UFL tensor algebra.

	Maths:
	    For standard spherical coordinates (polar :math:`\theta`,
	    azimuthal :math:`\phi`):

	    .. math::
	       f_{0_x} = \sin(\theta) \cdot \cos(\phi)

	       f_{0_y} = \sin(\theta) \cdot \sin(\phi)

	       f_{0_z} = \cos(\theta)

	Examples:
	    .. code-block:: python

	        import dolfin
	        from fenicsoft.materials import fiber_orientation

	        mesh = dolfin.UnitCubeMesh(10, 10, 10)
	        X = dolfin.SpatialCoordinate(mesh)

	        # Spatially varying UFL coordinate expression
	        f0_spatial = fiber_orientation.from_spherical_angles(polar_angle=X[0] * 90.0, azimuth_angle=0.0)

	Args:
	    polar_angle: Angle relative to the Z-axis (theta, :math:`\theta`).
	    azimuth_angle: Angle in the X-Y plane from the X-axis (phi, :math:`\phi`).
	    in_degrees: Whether the input angles are in degrees. Defaults to True.

	Returns:
	    UflExpr: The normalized 3D unit vector expression for UFL forms.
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
	"""Generate a spatially varying random fiber orientation field.

	Creates a FEniCS VectorFunctionSpace on the provided mesh, populates its
	degrees of freedom with uniform random noise using numpy, and returns the
	UFL-normalized expression. The manipulation is MPI-safe as it targets
	the local size of the underlying vector.

	Examples:
	    .. code-block:: python

	        import dolfin
	        from fenicsoft.materials import fiber_orientation

	        mesh = dolfin.UnitCubeMesh(10, 10, 10)

	        # Create a per-element random fiber field with a fixed seed
	        f0_random = fiber_orientation.from_random_field(mesh, seed=42)

	Args:
	    mesh: The dolfin mesh to project the function space onto.
	    family: The finite element family. Defaults to "DG" (Discontinuous Galerkin).
	    degree: The finite element degree. Defaults to 0 (constant per element).
	    seed: Optional numpy random seed for reproducibility. Defaults to None.

	Returns:
	    UflExpr: The normalized random 3D unit vector expression for UFL forms.
	"""
	if seed is not None:
		np.random.seed(seed)

	# Initialize the space and function
	space = dolfin.VectorFunctionSpace(mesh, family, degree)
	f_rand = dolfin.Function(space)

	# MPI-safe generation of random values for local degrees of freedom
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
	r"""Generate a spatially varying, in-plane-isotropic random fiber orientation field.

	Unlike :func:`from_random_field` (which samples each of the 3 Cartesian
	components independently, giving a fully 3D-isotropic distribution over
	the unit sphere), this function draws a single random *in-plane* angle
	and confines the resulting fiber strictly to the plane orthogonal to
	``normal_axis`` -- appropriate for a thin monolayer-like tissue slab
	(thickness along ``normal_axis`` much smaller than its in-plane extent),
	where cells physically spread and orient within the plane rather than
	through the thickness.

	Maths:
		Let :math:`(\mathbf{e}_1, \mathbf{e}_2)` be the two Cartesian axes
		orthogonal to ``normal_axis``. A random angle is drawn per degree of
		freedom of the underlying scalar space,

		.. math::
		   \theta \sim \mathcal{U}(0,\, 2\pi),

		and the fiber orientation is

		.. math::
		   \mathbf{f}_0 = \cos(\theta)\,\mathbf{e}_1 + \sin(\theta)\,\mathbf{e}_2.

		By construction :math:`\mathbf{f}_0 \cdot \mathbf{e}_{\text{normal}} = 0`
		and :math:`\lVert \mathbf{f}_0 \rVert = 1` everywhere, with
		:math:`\theta` uniformly distributed -- i.e. genuinely isotropic
		*within the plane*, with no preferred in-plane direction, rather than
		isotropic over the full sphere.

	Physical/literature motivation:
		Modeled after the biaxially-constrained ("BMT") reference state of
		Mostert et al. (2026), *Restoration of structural organization in
		engineered cardiac microtissues is promoted by cardiomyocyte
		beating*, Commun Biol, https://doi.org/10.1038/s42003-026-10121-2,
		whose own abstract frames biaxial constraint as producing a
		disorganized/**isotropic** tissue and uniaxial release (plus
		cardiomyocyte-contraction-driven collagen prestretch) as what
		subsequently establishes **anisotropy** -- i.e. the *un-released*
		starting state this function targets is explicitly isotropic, not
		aligned along any particular axis, which rules out
		:func:`from_dispersed_direction` (which requires a preferred mean
		direction to disperse around -- the wrong shape of randomness for a
		reference state that has none). The in-plane restriction reflects the
		geometry of the microtissue itself (a gel slab whose thickness,
		:attr:`UserInputs.gel_thickness_z` in
		``demos/smooth_muscle_cells/monophasic_environment/microtissue_pillars``,
		is an order of magnitude smaller than its in-plane footprint), not a
		claim made explicitly in the paper's (paywalled) methods section --
		this function's full text could not be retrieved to confirm the
		exact distribution used there; treat this as a physically motivated,
		literature-consistent modeling choice rather than a direct
		reproduction of the paper's own fiber-seeding procedure.

	Args:
	    mesh: The dolfin mesh to project the underlying random angle field onto.
	    normal_axis: Index (0, 1, or 2) of the Cartesian axis orthogonal to the
	        plane fibers are confined to (the tissue's thickness direction).
	        Defaults to 2 (z), matching this project's convention of
	        extruding gel/pillar geometries along z with the tissue's
	        in-plane footprint in x-y.
	    family: Finite element family for the underlying random angle field
	        :math:`\theta`. Defaults to "CG" (continuous): unlike a
	        discontinuous ("DG") space, a continuous space's degrees of
	        freedom are shared at nodes, so linear interpolation *within*
	        each element blends between independently-drawn neighboring
	        nodal values -- giving :math:`\theta` (and hence :math:`\mathbf{f}_0`)
	        a genuine spatial correlation length (on the order of the local
	        element size) instead of the uncorrelated, element-by-element
	        "salt and pepper" pattern that sampling directly on a DG0 space
	        would produce. Whatever space the *consuming* material actually
	        needs (e.g. DG0, see
	        ``demos/.../microtissue_pillars/playground_biaxial.build_fiber_field``)
	        is applied afterward via a separate ``dolfin.project`` call by the
	        caller -- this parameter only controls the smoothness of the
	        randomness itself, before that final projection.
	    degree: Finite element degree paired with ``family``. Defaults to 1
	        (matching "CG").
	    seed: Optional numpy random seed for reproducibility. Defaults to None.

	Returns:
	    UflExpr: The normalized, in-plane random 3D unit vector expression
	    for UFL forms.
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
	r"""Compute a randomly dispersed fiber orientation around a mean direction.

	Uniformly samples a new fiber direction within a conical bounding region
	(defined by a maximum half-angle) surrounding the provided base vector.
	By doing the geometric rotations entirely within UFL, the mean direction
	can be any valid spatially varying UFL expression.

	Maths:
	    To uniformly sample a direction within a cone of half-angle :math:`\theta_{max}`
	    around a central unit vector :math:`\mathbf{f}_0`:

	    1. Construct an orthogonal basis :math:`(\mathbf{t}_1, \mathbf{t}_2, \mathbf{f}_0)`.
	    2. Generate random scalar fields :math:`u, v \sim \mathcal{U}(0, 1)`.
	    3. Compute the dispersion angles via spherical cap uniform mapping:

	    .. math::
	       \cos(\theta) = 1 - u \cdot (1 - \cos(\theta_{max}))

	       \phi = 2\pi v

	    4. Construct the dispersed vector:

	    .. math::
	       \begin{aligned}
	       \mathbf{f}_{disp} &= \sin(\theta)\cos(\phi)\mathbf{t}_1 \\
	       &\quad + \sin(\theta)\sin(\phi)\mathbf{t}_2 \\
	       &\quad + \cos(\theta)\mathbf{f}_0
	       \end{aligned}

	Examples:
	    .. code-block:: python

	        from fenicsoft.materials import fiber_orientation

	        # Base direction from spherical angles
	        f0_base = fiber_orientation.from_spherical_angles(45.0, 0.0)

	        # Add 15 degrees of random spatial dispersion around f0_base
	        f0_disp = fiber_orientation.from_dispersed_direction(
	            mean_direction=f0_base, mesh=mesh, max_angle=15.0, seed=42
	        )

	Args:
	    mean_direction: The central axis vector, as a tuple or UFL expression.
	    mesh: The dolfin mesh, required to project the underlying random noise.
	    max_angle: The maximum dispersion half-angle (bounding cone size).
	    in_degrees: Whether max_angle is in degrees. Defaults to True.
	    seed: Optional numpy random seed for reproducibility. Defaults to None.

	Returns:
	    UflExpr: The normalized 3D unit vector expression with applied dispersion.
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
	sin_theta = dolfin.sqrt(dolfin.conditional(1.0 - cos_theta**2 > 0, 1.0 - cos_theta**2, 0.0))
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
	r"""Updates the fiber orientation field toward the principal stretch direction.

	This function applies a first-order relaxation ODE to align the local
	fiber orientation field with the direction of maximum principal stretch
	(the dominant eigenvector of the right Cauchy-Green tensor, :math:`\mathbf{C}`).

	**Evolution Law:**

	.. math::
		\dot{\mathbf{f}}_0 = \frac{1}{\tau_{eff}} (\mathbf{v}_{target} - \mathbf{f}_0)

	Where $\mathbf{v}_{target}$ is the eigenvector associated with the largest
	eigenvalue of $\mathbf{C} = \mathbf{F}^T \mathbf{F}$, and the effective time
	constant $\tau_{eff}$ is scaled by the principal stretch $\lambda$:

	.. math::
		\tau_{eff} = \frac{\tau}{\lambda}

	Args:
	    f0_function (dolfin.Function): The DG0 VectorFunctionSpace representing the
	        current fibers.
	    kinematics (Any): The kinematics object containing the deformation gradient :math:`\mathbf{F}`
	        and the right Cauchy-Green tensor :math:`\mathbf{C}`.
	    dt (float): The time step size for explicit Euler integration.
	    tau (float, optional): The characteristic remodeling time constant. Defaults to 1.0.
	    space_tensor (dolfin.TensorFunctionSpace, optional): Pre-allocated DG0 TensorSpace.
	        Highly recommended to avoid memory leaks during time-stepping.
	    trigger_threshold (float, optional): STABILITY FIX: If the element is undeformed or isotropic, skip remodeling.
	    norm_eps (float, optional): STABILITY FIX: Minimum admissible norm of the unnormalized
	        update vector. Elements whose update collapses below this norm (degenerate
	        direction) are excluded from the update instead of being normalized, which
	        would otherwise amplify numerical noise by a factor up to ``1 / norm_eps``.
	        Defaults to 1e-12.

	Raises:
	    TypeError: If `f0_function` is not a `dolfin.Function`.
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


class RemodelTriggerStrain:
	r"""A callable trigger class to handle strain-based fiber remodeling over time.

	This class evaluates the current cellular activation (:math:`p_{act}`). If the cells
	are actively contracting beyond a threshold (inelastic effect), it triggers the
	`remodel_fibers_strain` routine, scaling the effective time step by the
	activation level:

	.. math::
		dt_{eff} = dt_{nominal} \cdot p_{act}

	Attributes:
	    f0_target (dolfin.Function): The target fiber orientation function to be updated.
	    kinematics (Any): The object storing current kinematic tensors.
	    tau (float): The remodeling time constant.
	    active_mat (Any): Reference to the active material state tracking activation.
	"""

	def __init__(
		self,
		f0_target: ExprType,
		kinematics: Any,
		tau: float,
		active_material: Any,
		remodel_threshold: float,
		initial_dt: float,
	) -> None:
		"""Initializes the strain remodeling trigger.

		Args:
		    f0_target (dolfin.Function): Target vector function space for the fibers.
		    kinematics (Any): Kinematics object tracking deformation.
		    tau (float): Remodeling time constant.
		    active_material (Any): The active material tracking cellular contraction.
		    remodel_threshold (float): Activation level above which the cell is able to remodel.
		    initial_dt (float): first_time_step.
		"""
		self.f0_target = f0_target
		self.kinematics = kinematics
		self.tau = tau
		self.active_mat = active_material
		self.remodel_threshold = remodel_threshold
		self.initial_dt = initial_dt

	def __call__(self, _: float) -> float:
		r"""Executes the remodeling logic if cellular activation exceeds the threshold.

		Currently, scaled with the current activation level:

		.. math::
			dt_{effective} = \alpha * dt

		Args:
		    _ (float): Current time or time step variable (unused parameter in standard dolfin callback).

		Returns:
		    float: The nominal time step evaluated during this trigger call.
		"""
		p_act = self.active_mat.current_activation
		nominal_dt = getattr(self.active_mat, "current_dt", self.initial_dt)

		if p_act > self.remodel_threshold:
			effective_dt = nominal_dt * p_act
			remodel_fibers_strain(
				f0_function=self.f0_target,
				kinematics=self.kinematics,
				dt=effective_dt,
				tau=self.tau,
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
	r"""Updates the fiber orientation field toward the principal direction of a driving tensor.

	Unlike strain-based remodeling, this function aligns the fibers with the maximum
	principal direction of a specific UFL tensor (such as stress) without scaling
	the characteristic time by stretch.

	**Evolution Law:**

	.. math::
		\dot{\mathbf{f}}_0 = \frac{1}{\tau} (\mathbf{v}_{target} - \mathbf{f}_0)

	Where :math:`\mathbf{v}_{target}` is the principal eigenvector of the `driving_tensor`.

	Args:
	    f0_function (dolfin.Function): The DG0 VectorFunctionSpace representing the
	        current fibers.
	    driving_tensor (UflExpr): The UFL expression (e.g., Cauchy stress) driving
	        the alignment.
	    dt (float): The time step size for explicit Euler integration.
	    tau (float, optional): The characteristic remodeling time constant. Defaults to 1.0.
	    space_tensor (dolfin.TensorFunctionSpace, optional): Pre-allocated DG0 TensorSpace.
	        Recommended to avoid memory leaks during time-stepping.
	    trigger_threshold (float, optional): STABILITY FIX: If the element is undeformed or isotropic, skip remodeling.
	    norm_eps (float, optional): STABILITY FIX: Minimum admissible norm of the unnormalized
	        update vector. Elements whose update collapses below this norm (degenerate
	        direction) are excluded from the update instead of being normalized, which
	        would otherwise amplify numerical noise by a factor up to ``1 / norm_eps``.
	        Defaults to 1e-12.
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
	"""A callable trigger class to handle stress-based fiber remodeling over time.

	In active tissues anchored to boundaries, cells do not align with maximum
	deformation, but rather with maximum mechanical resistance (the direction where
	they experience the highest resistance to pulling).

	Attributes:
	    f0_target (dolfin.Function): The target fiber orientation function to be updated.
	    driving_tensor (UflExpr): The UFL tensor dictating alignment (usually stress).
	    tau (float): The remodeling time constant.
	    active_mat (Any): Reference to the active material state tracking activation.
	"""

	def __init__(
		self,
		f0_target: ExprType,
		driving_tensor: UflExpr,
		tau: float,
		active_material: Any,
		remodel_threshold: float,
		initial_dt: float,
	) -> None:
		"""Initializes the stress remodeling trigger.

		Args:
		    f0_target (dolfin.Function): Target vector function space for the fibers.
		    driving_tensor (UflExpr): The stress or resistance tensor driving the alignment.
		    tau (float): Remodeling time constant.
		    active_material (Any): The active material tracking cellular contraction.
		    remodel_threshold (float): Activation level above which the cell is able to remodel.
		    initial_dt (float): first time step.
		"""
		self.f0_target = f0_target
		self.driving_tensor = driving_tensor
		self.tau = tau
		self.active_mat = active_material
		self.remodel_threshold = remodel_threshold
		self.initial_dt = initial_dt

	def __call__(self, _: float) -> float:
		r"""Executes the remodeling logic if cellular activation exceeds the threshold.

		Currently, scaled with the current activation level:

		.. math::
			dt_{effective} = \alpha * dt

		Args:
		    _ (float): Current time or time step variable.

		Returns:
		    float: The nominal time step evaluated during this trigger call.
		"""
		p_act = self.active_mat.current_activation
		nominal_dt = getattr(self.active_mat, "current_dt", self.initial_dt)

		if p_act > self.remodel_threshold:
			effective_dt = nominal_dt * p_act
			remodel_fibers_stress(
				f0_function=self.f0_target,
				driving_tensor=self.driving_tensor,
				dt=effective_dt,
				tau=self.tau,
			)

		return float(nominal_dt)


def project_and_normalize(
	expr: UflExpr,
	target_space: dolfin.FunctionSpace,
	norm_eps: float = 1e-12,
	**project_kwargs: Any,
) -> dolfin.Function:
	r"""Project a fiber-orientation UFL expression onto a discrete space, then renormalize it exactly, per DOF.

	A plain ``dolfin.project`` does not preserve pointwise unit norm when
	``expr``'s direction varies non-linearly within an element (e.g. any
	direction-varying expression projected onto DG0, or a CG space whose
	nodal values differ). Rather than renormalizing via a second L2
	projection (exact only for DG0, and prone to overshoot/undershoot on
	other spaces -- an L2 mass-matrix fit is not a convex combination), this
	renormalizes the *discrete DOF vector itself*: for any Lagrange-family
	``VectorFunctionSpace`` (CG or DG, any degree), dolfin blocks each node's
	``dim`` components consecutively, so each DOF-block IS the function's
	exact nodal value -- dividing it by its own norm is a pointwise, exact
	operation, not an approximation, matching the technique
	:func:`remodel_fibers_strain`/:func:`remodel_fibers_stress` already use
	for their own in-place updates.

	.. note::
	    **Exact at every node, not at every point of the domain.** For a
	    continuous (CG, degree >= 1) target space, the interpolation
	    *between* nodes of several exactly-unit but differently-oriented
	    nodal vectors is not itself unit-norm in general (the same
	    unavoidable "average of unit vectors is not a unit vector" effect,
	    just deferred from projection-time to interpolation-time). For DG0,
	    where each nodal value already equals the entire cell's value, this
	    distinction vanishes: the field is exactly unit norm everywhere.

	Args:
	    expr (UflExpr): The (typically direction-varying) fiber orientation
	        UFL expression to discretize.
	    target_space (dolfin.FunctionSpace): The discrete Lagrange-family
	        VectorFunctionSpace to project onto (CG or DG, any degree).
	    norm_eps (float, optional): Minimum admissible DOF-block norm;
	        blocks at or below this are left unnormalized rather than
	        dividing by ~0. Defaults to 1e-12.
	    **project_kwargs (Any): Extra keyword arguments forwarded to
	        ``dolfin.project`` (e.g. ``solver_type``, ``preconditioner_type``).

	Returns:
	    dolfin.Function: The discretized field on ``target_space``, with
	    every DOF-block (nodal vector) exactly unit norm.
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
	r"""Computes the reorientation angle between a current and a reference fiber direction.

	This provides a single scalar field that can be projected to a DG0/CG1
	:class:`dolfin.FunctionSpace` (exactly like ``cell_fraction`` in the Hill-type
	demos) and exported as a spatial map of fiber reorientation, instead of only
	visualizing raw fiber vectors.

	Since a fiber direction and its opposite (:math:`\mathbf{f}` and
	:math:`-\mathbf{f}`) represent the same physical orientation, the *unsigned*
	angle is computed from the absolute value of the dot product so that it is
	always the acute angle between the two directions:

	.. math::

		\theta = \arccos\left( \left| \hat{\mathbf{f}}_{current} \cdot \hat{\mathbf{f}}_{reference} \right| \right)
		\in \left[0, \frac{\pi}{2}\right]

	When ``signed`` is ``True``, the rotation sense within the plane normal to
	``in_plane_normal`` is additionally resolved, which is required to tell
	apart, e.g., the opposite reorientation senses expected on the traction and
	compression sides of a bent specimen:

	.. math::

		\theta_{signed} = \operatorname{sign}\!\left(
			\left(\hat{\mathbf{f}}_{reference} \times \hat{\mathbf{f}}_{current}\right)
			\cdot \hat{\mathbf{n}}
		\right) \cdot \theta

	Note:
		The signed convention assumes the reorientation is (at least
		approximately) planar, i.e. that both fiber directions stay close to a
		single plane normal to ``in_plane_normal``. This holds for the planar
		four-point bending demo (``in_plane_normal`` set to the beam's
		out-of-plane axis) but is not a general 3D signed angle.

	Args:
		f_current: The current (e.g. pushed-forward) fiber direction, as a
			tuple or UFL expression.
		f_reference: The reference fiber direction to compare against (e.g.
			the initial fiber field, or the cylinder/beam axis), as a tuple
			or UFL expression.
		signed (bool, optional): If ``True``, resolve the rotation sense
			within the plane normal to ``in_plane_normal``. Defaults to ``False``.
		in_plane_normal (VectorInputType, optional): The axis normal to the
			plane in which the signed rotation sense is resolved. Only used
			if ``signed`` is ``True``. Defaults to ``(1.0, 0.0, 0.0)``.
		in_degrees (bool, optional): If ``True``, convert the result to degrees.
			Defaults to ``False`` (radians).

	Returns:
		UflExpr: The (unsigned or signed) reorientation angle, as a scalar
		UFL expression ready to be projected onto a
		:class:`dolfin.FunctionSpace` via ``dolfin.project``.
	"""
	f_curr = from_vector(f_current)
	f_ref = from_vector(f_reference)

	cos_theta = dolfin.inner(f_curr, f_ref)
	# Fibers carry no polarity: fold to the acute angle in [0, pi/2].
	cos_theta_abs = dolfin.conditional(cos_theta < 0.0, -cos_theta, cos_theta)
	# Protect acos against machine-precision overshoot past +/-1 from projection error.
	cos_theta_clamped = dolfin.conditional(cos_theta_abs > 1.0, 1.0, cos_theta_abs)

	theta = dolfin.acos(cos_theta_clamped)

	if signed:
		normal = from_vector(in_plane_normal)
		# This dolfin build has no top-level `sign` (unlike `inner`/`cross`/`acos`/
		# `conditional`, which are all used elsewhere in this function): reimplemented
		# via `conditional`, matching the clamping pattern above. Returns +1.0 rather
		# than the mathematically exact 0.0 at a perfectly in-plane-normal cross
		# product (f_current exactly anti/parallel to f_reference within the plane);
		# theta itself is 0 or pi there, so the arbitrary sign choice does not affect
		# the resulting product.
		triple_product = dolfin.inner(dolfin.cross(f_ref, f_curr), normal)
		rotation_sense = dolfin.conditional(triple_product < 0.0, -1.0, 1.0)
		theta = rotation_sense * theta

	if in_degrees:
		theta = theta * dolfin.Constant(180.0 / math.pi)

	return theta  # type: ignore[return-value]
