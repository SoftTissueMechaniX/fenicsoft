r"""Indicator fields of a set of tagged subdomains (cell tags of the mesh).

With :math:`\Omega_T` the union of the cells whose tag is in :math:`T`:

.. math::
	\chi_T(\mathbf x) = \mathbb 1_{\Omega_T}(\mathbf x) \quad (\mathrm{DG}_0), \qquad
	\chi_T^{int}(\mathbf x_v) = \begin{cases} 1 & \text{every cell around vertex } v \text{ is in } \Omega_T \\
	0 & \text{otherwise} \end{cases} \quad (\mathrm{CG}_1)

:math:`\chi_T^{int} = 0` on the interface between :math:`\Omega_T` and the other cells.
Piecewise data: :math:`a = a_{out} + (a_{in} - a_{out})\,\chi_T`.
"""

from typing import Sequence

import dolfin
import numpy as np


def cell_indicator(
	mesh: dolfin.Mesh, domains_mf: dolfin.MeshFunction, tags: Sequence[int], name: str = "cell_indicator"
) -> dolfin.Function:
	r""":math:`\chi_T`: 1 on the cells tagged in ``tags``, 0 elsewhere (DG0).

	Cell-wise ratio, with :math:`\varphi_K` the DG0 basis function of cell :math:`K`:

	.. math::
		\chi_T|_K = \frac{\int_{\Omega_T} \varphi_K\,\mathrm dV}{\int_\Omega \varphi_K\,\mathrm dV} \in \{0, 1\}

	The assembly only visits the regular (non-ghost) cells, whose tags are always set, and sends each
	contribution to the rank owning the dof. The result is thus exact for any MPI partition and any
	``ghost_mode``: a DG0 dof may be owned by the rank that only ghosts its cell, where the tag may be unset
	(``SubDomain.mark`` and ``dolfin.cells`` skip ghost cells).

	Args:
	    mesh: Mesh.
	    domains_mf: Cell tags.
	    tags: Tags of :math:`\Omega_T`.
	    name: Name of the function.

	Returns:
	    DG0 function (identically 0 if ``tags`` is empty).
	"""
	space = dolfin.FunctionSpace(mesh, "DG", 0)
	indicator = dolfin.Function(space, name=name)
	tag_ids = tuple(sorted({int(tag) for tag in tags}))
	if not tag_ids:
		return indicator
	v = dolfin.TestFunction(space)
	dx = dolfin.Measure("dx", domain=mesh, subdomain_data=domains_mf)
	inside = dolfin.assemble(v * dx(tag_ids)).get_local()
	volume = dolfin.assemble(v * dx).get_local()
	indicator.vector().set_local(np.rint(inside / volume))  # rint: exact 0/1 despite round-off
	indicator.vector().apply("insert")
	return indicator


def interior_vertex_indicator(
	mesh: dolfin.Mesh, domains_mf: dolfin.MeshFunction, tags: Sequence[int], name: str = "interior_indicator"
) -> dolfin.Function:
	r""":math:`\chi_T^{int}`: 1 at the vertices whose cells are all in :math:`\Omega_T`, 0 elsewhere (CG1).

	A vertex touches a cell outside :math:`\Omega_T` iff :math:`\int (1 - \chi_T)\,\varphi_v\,\mathrm dV > 0`
	(:math:`\varphi_v` its hat function): one assembly, exact across MPI partitions.

	Args:
	    mesh: Mesh.
	    domains_mf: Cell tags.
	    tags: Tags of :math:`\Omega_T`.
	    name: Name of the function.

	Returns:
	    CG1 function.
	"""
	space = dolfin.FunctionSpace(mesh, "CG", 1)
	outside = 1.0 - cell_indicator(mesh, domains_mf, tags)
	touch = dolfin.assemble(outside * dolfin.TestFunction(space) * dolfin.dx(domain=mesh))
	indicator = dolfin.Function(space, name=name)
	indicator.vector().set_local((touch.get_local() == 0.0).astype(np.float64))
	indicator.vector().apply("insert")
	return indicator
