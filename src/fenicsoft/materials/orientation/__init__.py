r"""Fiber-orientation factory methods for anisotropic active stress models.

This subpackage provides the functional building blocks used to construct,
seed, and evolve the fiber orientation direction :math:`\mathbf{f}_0`
consumed by :mod:`fenicsoft.materials.cell.active.aniso.law`, split into
three modules by parametrization:

* :mod:`generic` -- direct vector-valued :math:`\mathbf{f}_0` factory
  methods (from raw vectors, direction/spherical angles, random or
  dispersed fields) plus the explicit-Euler, post-hoc fiber-remodeling
  routines (:func:`generic.remodel_fibers_strain`,
  :func:`generic.remodel_fibers_stress`) run as ``dolfin_mech`` QOI
  callbacks.
* :mod:`planar` -- the scalar in-plane angle :math:`\theta` reparametrization
  of :math:`\mathbf{f}_0`, making the fiber orientation a genuine solved
  subsol via
  :class:`fenicsoft.operators.cell.rotation.orientation_change.OrientationChange`.
* :mod:`spherical` -- the 3D generalization of :mod:`planar`, parametrizing
  :math:`\mathbf{f}_0` by two coupled angles :math:`(\theta, \phi)`. See
  :class:`fenicsoft.operators.cell.rotation.orientation_change.OrientationChange`'s
  own module docstring for how the 3D case is now handled (two
  ``OrientationChange`` instances rather than a dedicated 3D operator).

Author:
    Thomas Lavigne (LMS, Polytechnique)
Fund:
    ANR ROSALY
Date:
    18-12-2025
"""

from . import generic, planar, spherical

__all__ = [
	"generic",
	"planar",
	"spherical",
]
