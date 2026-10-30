r"""Fiber direction :math:`\mathbf{f}_0` of the active stress, :math:`\propto \mathbf{f}_0 \otimes \mathbf{f}_0`.

* :mod:`generic`: vector :math:`\mathbf{f}_0` (fixed, random, dispersed) and explicit remodeling callbacks.
* :mod:`planar`: :math:`\mathbf{f}_0(\theta)`, in-plane angle.
* :mod:`spherical`: :math:`\mathbf{f}_0(\theta, \phi)`, 3D angles.
* :mod:`display`: diagnostics of the current fiber :math:`\mathbf{f}` (tilt out of a plane, order parameter).

The angles are solved by :class:`~fenicsoft.operators.cell.rotation.orientation_change.OrientationChange`.

Angle conventions differ: in :func:`generic.from_spherical_angles` :math:`\theta` is the polar angle (ISO
80000-2), in :mod:`spherical` :math:`\theta` is the azimuth (extension of the :mod:`planar` angle).

Author:
    Thomas Lavigne (LMS, Polytechnique)
Fund:
    ANR ROSALY
Date:
    18-12-2025
"""

from . import display, generic, planar, spherical

__all__ = [
	"display",
	"generic",
	"planar",
	"spherical",
]
