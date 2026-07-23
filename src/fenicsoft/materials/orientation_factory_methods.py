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
) -> dolfin.Function:
	"""Generate a uniform scalar random field for UFL coordinate mapping.

	Args:
	    mesh: The dolfin mesh.
	    min_val: Minimum value of the uniform distribution.
	    max_val: Maximum value of the uniform distribution.
	    seed: Optional numpy random seed.

	Returns:
	    dolfin.Function: A DG0 function populated with random scalar values.
	"""
	if seed is not None:
		np.random.seed(seed)

	space = dolfin.FunctionSpace(mesh, "DG", 0)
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


def remodel_fibers_strain_loop(
	f0_function: ExprType,
	kinematics: Any,
	dt: float,
	tau: float = 1.0,
	trigger_threshold: float = 1e-3,
	norm_eps: float = 1e-12,
) -> None:
	r"""Updates the fiber orientation field toward the principal stretch direction.

	This function applies a first-order relaxation ODE to align the local
	fiber orientation field with the direction of maximum principal stretch
	(the dominant eigenvector of the right Cauchy-Green tensor, :math:`\mathbf{C}`). The
	update is computed element-wise by projecting :math:`\mathbf{C}` to a DG0 space and
	using numpy for the eigenvalue problem.

	**Evolution Law:**

	.. math::
		\dot{\mathbf{f}}_0 = \frac{1}{\tau_{eff}} (\mathbf{v}_{target} - \mathbf{f}_0)

	Where :math:`\mathbf{v}_{target}` is the eigenvector associated with the largest
	eigenvalue of :math:`\mathbf{C} = \mathbf{F}^T \mathbf{F}`, and the effective time
	constant :math:`\tau_{eff}` is scaled by the principal stretch :math:`\lambda`:

	.. math::
		\tau_{eff} = \frac{\tau}{\lambda}

	Args:
	    f0_function (dolfin.Function): The DG0 VectorFunctionSpace representing the
	        current fibers. This MUST be a `dolfin.Function`, not a raw UFL expression.
	    kinematics (Any): The kinematics object containing the deformation gradient :math:`\mathbf{F}`
	        and the right Cauchy-Green tensor :math:`\mathbf{C}`.
	    dt (float): The time step size for explicit Euler integration.
	    tau (float, optional): The characteristic remodeling time constant. Defaults to 1.0.
	    trigger_threshold (float, optional): STABILITY FIX: If the element is undeformed or
	        isotropic, skip remodeling. Defaults to 1e-3.
	    norm_eps (float, optional): STABILITY FIX: Minimum admissible norm of the unnormalized
	        update vector. If the update collapses below this norm (degenerate direction),
	        the element is left untouched rather than normalized, which would otherwise
	        amplify numerical noise by a factor up to ``1 / norm_eps``. Defaults to 1e-12.

	Raises:
	    TypeError: If `f0_function` is not a `dolfin.Function`.
	"""
	if not isinstance(f0_function, dolfin.Function):
		raise TypeError("f0_function must be a dolfin.Function to allow state updates.")

	mesh = f0_function.function_space().mesh()
	cauchy_green = kinematics.C

	# Project C to a DG0 Tensor space to evaluate it per-element
	space_tensor = dolfin.TensorFunctionSpace(mesh, "DG", 0)
	cauchy_green_proj = dolfin.project(cauchy_green, space_tensor, solver_type="cg", preconditioner_type="jacobi")

	# Extract underlying numerical arrays
	cauchy_green_array = cauchy_green_proj.vector().get_local().reshape(-1, 3, 3)
	f0_array = f0_function.vector().get_local().reshape(-1, 3)
	new_f0_array = np.copy(f0_array)

	# Element-wise eigenvalue problem and ODE update
	for i in range(len(cauchy_green_array)):
		cauchy_green_tensor = cauchy_green_array[i]
		f0_vec = f0_array[i]

		eigenvalues, eigenvectors = np.linalg.eigh(cauchy_green_tensor)

		max_eigenvalue = eigenvalues[-1]
		min_eigenvalue = eigenvalues[0]

		# STABILITY FIX: If the element is undeformed or isotropic, skip remodeling.
		if (max_eigenvalue - min_eigenvalue) < trigger_threshold:
			continue

		stretch_lambda = np.sqrt(max(max_eigenvalue, 1e-8))

		# Application of the scaling
		tau_eff = tau / stretch_lambda
		v_target = eigenvectors[:, -1]

		# Prevent 180-degree flipping artifacts
		if np.dot(v_target, f0_vec) < 0:
			v_target = -v_target

		# Explicit Euler update with safety clamp
		alpha = min(dt / tau_eff, 1.0)
		f_new = f0_vec + alpha * (v_target - f0_vec)

		# STABILITY FIX: Skip normalization (and the update) if the direction has
		# collapsed to near-zero, instead of dividing by a clamped epsilon that
		# could blow up the resulting vector.
		norm = np.linalg.norm(f_new)
		if norm <= norm_eps:
			continue

		new_f0_array[i] = f_new / norm

	f0_function.vector().set_local(new_f0_array.flatten())
	f0_function.vector().apply("insert")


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


def remodel_fibers_stress_loop(
	f0_function: dolfin.Function,
	driving_tensor: UflExpr,
	dt: float,
	tau: float = 1.0,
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
	    trigger_threshold (float, optional): STABILITY FIX: If the element is undeformed or isotropic, skip remodeling.
	    norm_eps (float, optional): STABILITY FIX: Minimum admissible norm of the unnormalized
	        update vector. If the update collapses below this norm (degenerate direction),
	        the element is left untouched rather than normalized, which would otherwise
	        amplify numerical noise by a factor up to ``1 / norm_eps``. Defaults to 1e-12.
	"""
	mesh = f0_function.function_space().mesh()

	# Projection of the driving tensor to DG0
	space_tensor = dolfin.TensorFunctionSpace(mesh, "DG", 0)
	tensor_proj = dolfin.project(driving_tensor, space_tensor, solver_type="cg", preconditioner_type="jacobi")

	tensor_array = tensor_proj.vector().get_local().reshape(-1, 3, 3)
	f0_array = f0_function.vector().get_local().reshape(-1, 3)
	new_f0_array = np.copy(f0_array)

	# Eigenvalue resolution and ODE update, loop
	for i in range(len(tensor_array)):
		tensor = tensor_array[i]
		f0_vec = f0_array[i]

		eigenvalues, eigenvectors = np.linalg.eigh(tensor)

		max_eigenvalue = eigenvalues[-1]
		min_eigenvalue = eigenvalues[0]

		# STABILITY FIX: Prevent updates on purely isotropic/undeformed elements
		if (max_eigenvalue - min_eigenvalue) < trigger_threshold:
			continue

		v_target = eigenvectors[:, -1]

		# Prevent 180-degree flipping artifacts
		if np.dot(v_target, f0_vec) < 0:
			v_target = -v_target

		# Explicit Euler update
		alpha = min(dt / tau, 1.0)
		f_new = f0_vec + alpha * (v_target - f0_vec)

		# STABILITY FIX: Skip normalization (and the update) if the direction has
		# collapsed to near-zero, instead of dividing by a clamped epsilon that
		# could blow up the resulting vector.
		norm = np.linalg.norm(f_new)
		if norm <= norm_eps:
			continue

		new_f0_array[i] = f_new / norm

	f0_function.vector().set_local(new_f0_array.flatten())
	f0_function.vector().apply("insert")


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
