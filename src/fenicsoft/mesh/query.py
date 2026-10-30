r"""Geometric queries on ``dolfin`` meshes (MPI-aware, no file I/O).

:func:`closest_vertex` snaps a target point onto the mesh, before ``dolfin_mech.core.PinpointSubDomain`` (which
only matches a point within a tolerance): a ``method="pointwise"`` ``DirichletBC`` only acts on DOFs located at the
sub-domain, so a point that is not a mesh vertex (e.g. the centre of a Gmsh disc) gives an empty BC and a singular
system, silently.

Note:
    Developed by Thomas Lavigne (LMS, Polytechnique) for the ANR ROSALY project.
"""

from typing import Sequence

import dolfin
import numpy
import numpy.typing


def closest_vertex(mesh: dolfin.Mesh, point: Sequence[float]) -> numpy.typing.NDArray[numpy.float64]:
	r"""Coordinates of the mesh vertex closest to ``point``, over all MPI ranks.

	.. math::
		\mathbf x^\star = \operatorname*{arg\,min}_{\mathbf x_i \in \text{vertices}} \|\mathbf x_i - \mathbf p\|

	Collective MPI operation: call it on every rank. Ties are broken by the lowest rank.

	Args:
	    mesh: Mesh (possibly distributed).
	    point: Target point :math:`\mathbf p`, of the mesh geometric dimension.

	Returns:
	    :math:`\mathbf x^\star`, identical on every rank (shape ``(gdim,)``); NaN if the mesh has no vertex on any
	    rank.

	Raises:
	    ValueError: If ``point`` does not have the mesh geometric dimension.
	"""
	target = numpy.asarray(point, dtype=float)
	gdim = mesh.geometry().dim()
	if target.shape != (gdim,):
		raise ValueError(f"point must have shape ({gdim},), got {target.shape}.")

	coords = mesh.coordinates()
	if coords.shape[0] > 0:
		distances = numpy.linalg.norm(coords - target, axis=1)
		i_min = int(numpy.argmin(distances))
		local = (float(distances[i_min]), coords[i_min].copy())
	else:  # empty partition
		local = (numpy.inf, numpy.full(gdim, numpy.nan))

	candidates = mesh.mpi_comm().allgather(local)
	_, best = min(candidates, key=lambda c: c[0])
	return numpy.asarray(best, dtype=float)
