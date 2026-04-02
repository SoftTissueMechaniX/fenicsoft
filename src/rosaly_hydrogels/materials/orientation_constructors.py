"""Fiber orientation helper for anisotropic active stress models."""

import math
from typing import Union

import dolfin
from ufl_legacy.core.expr import Expr as UflExpr

ExprType = Union[
	float,
	dolfin.Constant,
	dolfin.Expression,
	dolfin.Function,
	UflExpr,
]


def _to_expr(val: ExprType) -> UflExpr:
	"""Helper to ensure raw numbers are converted to FEniCS Constants."""
	if isinstance(val, (int, float)):
		return dolfin.Constant(val)
	return val


class FiberOrientationVector:
	r"""Helper class to compute and normalize a fiber orientation vector.

	This class calculates a 3D unit vector representing the fiber direction
	(f0) from physical angles relative to the x, y, and z axes (direction
	angles), from standard spherical coordinates, or directly from an existing
	spatially varying FEniCS field. It uses UFL (Unified Form Language) to
	ensure the resulting vector is always properly normalized during assembly.

	Maths (Direction Angles):
		For direction angles (:math:`\alpha,\, \beta,\, \gamma`) relative to X, Y, and Z axes:

		.. math::
		   f_{0_x} = \cos(\alpha)\\
		   f_{0_y} = \cos(\beta)\\
		   f_{0_z} = \cos(\gamma)

	Maths (Spherical Coordinates):
		For standard spherical coordinates (polar :math:`\theta`, azimuthal :math:`\phi`):

		.. math::
		   f_{0_x} = \sin(\theta) * \cos(\phi)\\
		   f_{0_y} = \sin(\theta) * \sin(\phi)
		   f_{0_z} = \cos(\theta)

	Examples:
	    .. code-block:: python

	        import dolfin
	        from rosaly_hydrogels.materials import FiberOrientationVector
			from rosaly_hydrogels.materials.cell.active.aniso import Parameters

	        mesh = dolfin.UnitCubeMesh(10, 10, 10)

	        # Case 1: Global constant orientation (angles in degrees)
	        f0_const = FiberOrientationVector.from_spherical_angles(45.0, 0.0)

	        # Case 2: Spatially varying UFL coordinate expression
	        X = dolfin.SpatialCoordinate(mesh)
	        f0_spatial = FiberOrientationVector.from_spherical_angles(polar_angle=X[0] * 90.0, azimuth_angle=0.0)

	        # Case 3: Pre-computed or interpolated FEniCS Function
	        V = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	        f0_interp = dolfin.Function(V)
	        # ... (load or compute f0_interp values here) ...
	        f0_field = FiberOrientationVector(f0_interp)

	        # Usage: Pass the .expr property directly to the material parameters
	        params = Parameters(
	            f0=f0_field.expr,
	            power_configs=[...],
	        )

	Attributes:
	    expr (UflExpr): The UFL expression of the normalized 3D unit vector.
	"""

	__slots__ = ("_vector_expr",)

	def __init__(self, vector: tuple[ExprType, ExprType, ExprType] | UflExpr) -> None:
		"""Initialize with a raw 3D vector (tuple or UFL vector) and normalize it.

		If a pre-interpolated FEniCS Function or UFL Expression is provided,
		it will be wrapped in a UFL normalization routine to guarantee a
		strict unit magnitude during the finite element assembly.

		Args:
		    vector: The spatial components (x, y, z) as a tuple or a UFL vector.
		"""
		if isinstance(vector, (tuple, list)):
			v = dolfin.as_vector([_to_expr(comp) for comp in vector])
		else:
			v = vector

		# Normalize using UFL tensor algebra to enforce mathematically valid fibers
		norm = dolfin.sqrt(dolfin.inner(v, v))
		self._vector_expr = v / norm

	@property
	def expr(self) -> UflExpr:
		"""UflExpr: The normalized 3D unit vector expression for UFL forms."""
		return self._vector_expr

	@classmethod
	def from_direction_angles(
		cls,
		alpha: ExprType,
		beta: ExprType,
		gamma: ExprType,
		in_degrees: bool = True,
	) -> "FiberOrientationVector":
		"""Create a fiber orientation from physical direction angles to axes.

		Args:
		    alpha: Angle relative to the X-axis.
		    beta: Angle relative to the Y-axis.
		    gamma: Angle relative to the Z-axis.
		    in_degrees: Whether inputs are in degrees. Defaults to True.

		Returns:
		    FiberOrientationVector: An instance containing the normalized vector expression.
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

		return cls(dolfin.as_vector((vx, vy, vz)))

	@classmethod
	def from_spherical_angles(
		cls,
		polar_angle: ExprType,
		azimuth_angle: ExprType,
		in_degrees: bool = True,
	) -> "FiberOrientationVector":
		"""Create a fiber orientation from spherical angles.

		Args:
		    polar_angle: Angle relative to the Z-axis (theta).
		    azimuth_angle: Angle in the X-Y plane from the X-axis (phi).
		    in_degrees: Whether inputs are in degrees. Defaults to True.

		Returns:
		    FiberOrientationVector: An instance containing the normalized vector expression.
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

		return cls(dolfin.as_vector((vx, vy, vz)))
