"""Fiber orientation factory methods for anisotropic active stress models.

This module provides functional methods to compute and normalize a 3D unit
vector representing the fiber direction (f0). These functions generate UFL
(Unified Form Language) expressions from physical angles, standard spherical
coordinates, random noise, or an existing spatially varying FEniCS field.
All resulting vectors are rigorously normalized to guarantee a unit magnitude
during finite element assembly.
"""

import math
from typing import Union

import dolfin
import numpy as np
from ufl_legacy.core.expr import Expr as UflExpr

# Type alias for acceptable input expression types
ExprType = Union[
	float,
	dolfin.Constant,
	dolfin.Expression,
	dolfin.Function,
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
	        from rosaly_hydrogels.materials import fiber_orientation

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

	        from rosaly_hydrogels.materials import fiber_orientation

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
	        from rosaly_hydrogels.materials import fiber_orientation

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
	        from rosaly_hydrogels.materials import fiber_orientation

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

	        from rosaly_hydrogels.materials import fiber_orientation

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
