r"""Exact field transfer from a parent mesh onto a submesh of some of its tagged cells (serial only).

The submesh is a subset of the parent cells (:func:`extract_submesh_by_tags`, e.g. the ``CORE`` part of
:mod:`fenicsoft.mesh_geometries.microtissue_pillars`), so DOFs can be gathered by index, with no per-vertex Python
evaluation loop (very slow on fine meshes). Domain tags follow the cells; :func:`project_facet_tags` carries
facet tags (e.g. a clamp marker for the Dirichlet BC).

* :func:`build_p1_gather_map` / :func:`transfer_p1_field`: exact :math:`O(N)` gather for :math:`P_1` fields
  (DOFs = vertices, through ``parent_vertex_indices``), e.g. :math:`p_l`, :math:`\phi_c`.
* :func:`build_dg0_gather_map` / :func:`transfer_dg0_field`: exact gather for :math:`P_0` fields (DOFs = cells,
  through ``parent_cell_indices``), e.g. the fiber field :math:`\mathbf{f}_0` remodeled by
  :func:`fenicsoft.materials.orientation.generic.remodel_fibers_strain` (history state, not recoverable from the
  displacement).
* :func:`transfer_field_by_interpolation`: ``dolfin.LagrangeInterpolator``, any Lagrange degree (e.g. :math:`P_2`
  displacement), one compiled call. Not for :math:`P_0` fields (point evaluation on cell boundaries is ill-defined).

.. warning::
    Serial only: under MPI, ``dolfin.SubMesh`` (dolfin 2019.2.0.dev0) parent and submesh partitions may not agree
    (``parent_*_indices`` may point to another rank). Run the cut in a serial script and hand the result to the
    parallel solves as XDMF (:mod:`fenicsoft.io.mesh_checkpoint`).
"""

from typing import Sequence, Tuple

import dolfin
import numpy
import numpy.typing

#: Integer DOF-gather index array returned by :func:`build_p1_gather_map` /
#: :func:`build_dg0_gather_map` and consumed by :func:`transfer_p1_field` /
#: :func:`transfer_dg0_field`.
GatherMap = numpy.typing.NDArray[numpy.int64]


def build_indicator_meshfunction(
	mesh: dolfin.Mesh, domains_mf: dolfin.MeshFunction, tags: Sequence[int]
) -> dolfin.MeshFunction:
	r"""Cell indicator: 1 on cells whose tag is in ``tags``, 0 elsewhere.

	Args:
	    mesh: Parent mesh.
	    domains_mf: Cell tags (e.g. :class:`~fenicsoft.mesh_geometries.microtissue_pillars.MicrotissuePillarsMarker`).
	    tags: Tags marked 1 (e.g. ``(GEL_CORE, PILLAR_CORE)``).

	Returns:
	    ``size_t`` cell MeshFunction.

	Note:
	    Only the regular cells are visited (``dolfin.cells``): ghost cells (``ghost_mode != "none"``) stay at 0.
	    Use :func:`fenicsoft.materials.domain_fields.cell_indicator` for a parallel-safe DG0 indicator.
	"""
	tag_set = frozenset(int(tag) for tag in tags)
	indicator = dolfin.MeshFunction("size_t", mesh, mesh.topology().dim())
	indicator.set_all(0)
	for cell in dolfin.cells(mesh):
		if int(domains_mf[cell]) in tag_set:  # type: ignore
			indicator[cell] = 1  # type: ignore
	return indicator


def extract_submesh_by_tags(
	mesh: dolfin.Mesh, domains_mf: dolfin.MeshFunction, tags: Sequence[int]
) -> Tuple[dolfin.SubMesh, dolfin.MeshFunction]:
	r"""Extract the submesh of the cells tagged in ``tags``, keeping their original tags.

	The original tags are copied through ``parent_cell_indices`` (e.g. gel and pillar cells stay distinct, to assign
	their materials).

	Args:
	    mesh: Parent mesh.
	    domains_mf: Parent cell tags.
	    tags: Tags to keep.

	Returns:
	    ``(submesh, sub_domains_mf)``.
	"""
	indicator = build_indicator_meshfunction(mesh, domains_mf, tags)
	submesh = dolfin.SubMesh(mesh, indicator, 1)

	parent_cell_indices = submesh.data().array("parent_cell_indices", submesh.topology().dim())
	sub_domains_mf = dolfin.MeshFunction("size_t", submesh, submesh.topology().dim())
	for sub_cell in dolfin.cells(submesh):
		parent_cell_index = int(parent_cell_indices[sub_cell.index()])
		sub_domains_mf[sub_cell] = int(domains_mf.array()[parent_cell_index])  # type: ignore

	return submesh, sub_domains_mf


def _facet_bucket_key(midpoint: dolfin.Point, tol: float) -> Tuple[int, int, int]:
	r"""Spatial hash key: midpoint coordinates rounded on a grid of spacing ``tol``.

	Args:
	    midpoint: Facet midpoint.
	    tol: Grid spacing (mesh length unit).

	Returns:
	    Integer triplet; identical midpoints (exact copies, as in ``SubMesh``) give the same key. Two distinct
	    points closer than ``tol`` may still fall on both sides of a rounding boundary and get different keys.
	"""
	return (
		int(round(midpoint.x() / tol)),
		int(round(midpoint.y() / tol)),
		int(round(midpoint.z() / tol)),
	)


def project_facet_tags(submesh: dolfin.SubMesh, parent_boundaries_mf: dolfin.MeshFunction) -> dolfin.MeshFunction:
	r"""Copy the parent facet tags onto the submesh facets, matched by geometric midpoint.

	``dolfin.SubMesh`` provides no ``"parent_facet_indices"``, and vertex-set matching through
	``"parent_vertex_indices"`` returned no match. ``SubMesh`` copies vertex coordinates, so midpoints coincide
	(up to round-off): they are hashed on a grid :math:`h_{max} \cdot 10^{-6}` (:func:`_facet_bucket_key`), one
	:math:`O(N)` pass per mesh.

	Args:
	    submesh: Submesh of the parent mesh.
	    parent_boundaries_mf: Parent facet tags; 0 means untagged and is skipped.

	Returns:
	    Facet MeshFunction on ``submesh`` (0 where no tagged parent facet matches, e.g. facets created by the cut).
	"""
	facet_dim = submesh.topology().dim() - 1
	parent_mesh = parent_boundaries_mf.mesh()

	# A geometric tolerance scaled to the parent mesh's own characteristic
	# length, so this works regardless of physical units (micrometers for
	# the microtissue demos, unit length for these tests).
	tol = float(max(parent_mesh.hmax() * 1e-6, numpy.finfo(float).eps))

	tag_by_bucket = {}
	parent_facet_values = parent_boundaries_mf.array()
	for parent_facet in dolfin.facets(parent_mesh):
		tag = int(parent_facet_values[parent_facet.index()])  # type: ignore
		if tag != 0:
			tag_by_bucket[_facet_bucket_key(parent_facet.midpoint(), tol)] = tag

	sub_boundaries_mf = dolfin.MeshFunction("size_t", submesh, facet_dim)
	sub_boundaries_mf.set_all(0)
	for sub_facet in dolfin.facets(submesh):
		tag = tag_by_bucket.get(_facet_bucket_key(sub_facet.midpoint(), tol))
		if tag is not None:
			sub_boundaries_mf[sub_facet] = tag  # type: ignore

	return sub_boundaries_mf


def build_p1_gather_map(
	submesh: dolfin.SubMesh,
	parent_space: dolfin.FunctionSpace,
	sub_space: dolfin.FunctionSpace,
) -> GatherMap:
	r"""Exact parent-DOF gather indices for a scalar :math:`P_1` space.

	.. math::
		\text{gather}[i] = \text{v2d}_{parent}\big(\text{parent\_vertex\_indices}[\text{d2v}_{sub}(i)]\big)

	Args:
	    submesh: Submesh of the parent mesh.
	    parent_space: Scalar degree-1 Lagrange space on the parent mesh.
	    sub_space: Same element on ``submesh``.

	Returns:
	    ``gather`` such that ``u_sub.vector()[:] = u_parent.vector()[gather]`` (serial only).

	Raises:
	    ValueError: If either space is not degree-1 scalar.
	"""
	for name, space in (("parent_space", parent_space), ("sub_space", sub_space)):
		element = space.ufl_element()
		if element.degree() != 1 or element.value_shape() != ():
			raise ValueError(
				f"'{name}' must be a scalar, degree-1 Lagrange space for an exact P1 gather "
				f"(got degree={element.degree()}, value_shape={element.value_shape()}). "
				"Use transfer_field_by_interpolation for higher-degree or vector fields."
			)

	parent_vertex_of_sub_vertex = numpy.asarray(submesh.data().array("parent_vertex_indices", 0))

	sub_dof_to_vertex = dolfin.dof_to_vertex_map(sub_space)
	parent_vertex_to_dof = dolfin.vertex_to_dof_map(parent_space)

	n_sub_dofs = sub_space.dim()
	gather = numpy.empty(n_sub_dofs, dtype=numpy.int64)
	for sub_dof in range(n_sub_dofs):
		sub_vertex = sub_dof_to_vertex[sub_dof]
		parent_vertex = parent_vertex_of_sub_vertex[sub_vertex]
		gather[sub_dof] = parent_vertex_to_dof[parent_vertex]

	return gather


def transfer_p1_field(
	parent_function: dolfin.Function,
	sub_function: dolfin.Function,
	gather_map: GatherMap,
) -> None:
	r"""Copy a :math:`P_1` field onto the submesh: ``sub[:] = parent[gather_map]``.

	Args:
	    parent_function: Field on the parent mesh.
	    sub_function: Field on the submesh, overwritten.
	    gather_map: From :func:`build_p1_gather_map`.
	"""
	sub_function.vector()[:] = parent_function.vector()[gather_map]


def build_dg0_gather_map(
	submesh: dolfin.SubMesh,
	parent_space: dolfin.FunctionSpace,
	sub_space: dolfin.FunctionSpace,
) -> GatherMap:
	r"""Exact parent-DOF gather indices for a :math:`P_0` (DG0) space, scalar or vector.

	Each DOF belongs to one cell: ``cell_dofs`` of the submesh cell map to ``cell_dofs`` of its parent cell
	(``parent_cell_indices``).

	Args:
	    submesh: Submesh of the parent mesh.
	    parent_space: Degree-0 space on the parent mesh.
	    sub_space: Same element and value shape on ``submesh``.

	Returns:
	    ``gather`` such that ``u_sub.vector()[:] = u_parent.vector()[gather]`` (serial only).

	Raises:
	    ValueError: If either space is not degree-0, or their value shapes differ.
	"""
	for name, space in (("parent_space", parent_space), ("sub_space", sub_space)):
		element = space.ufl_element()
		if element.degree() != 0:
			raise ValueError(
				f"'{name}' must be a degree-0 (DG0) space for an exact cell-wise gather "
				f"(got degree={element.degree()}). Use transfer_field_by_interpolation for "
				"higher-degree fields."
			)

	parent_shape = parent_space.ufl_element().value_shape()
	sub_shape = sub_space.ufl_element().value_shape()
	if parent_shape != sub_shape:
		raise ValueError(
			f"'parent_space' and 'sub_space' must share the same value shape (got {parent_shape} and {sub_shape})."
		)

	cell_dim = submesh.topology().dim()
	parent_cell_indices = numpy.asarray(submesh.data().array("parent_cell_indices", cell_dim))

	gather = numpy.empty(sub_space.dim(), dtype=numpy.int64)
	for sub_cell in dolfin.cells(submesh):
		parent_cell_index = int(parent_cell_indices[sub_cell.index()])
		sub_dofs = sub_space.dofmap().cell_dofs(sub_cell.index())
		parent_dofs = parent_space.dofmap().cell_dofs(parent_cell_index)
		gather[sub_dofs] = parent_dofs

	return gather


def transfer_dg0_field(
	parent_function: dolfin.Function,
	sub_function: dolfin.Function,
	gather_map: GatherMap,
) -> None:
	r"""Copy a :math:`P_0` field (e.g. ``f0``) onto the submesh: ``sub[:] = parent[gather_map]``.

	Args:
	    parent_function: Field on the parent mesh.
	    sub_function: Field on the submesh, overwritten.
	    gather_map: From :func:`build_dg0_gather_map`.
	"""
	sub_function.vector()[:] = parent_function.vector()[gather_map]


def transfer_field_by_interpolation(parent_function: dolfin.Function, sub_function: dolfin.Function) -> None:
	r"""Interpolate a Lagrange field of any degree onto the submesh (``dolfin.LagrangeInterpolator``).

	Default for the displacement (:math:`P_2`): one compiled call, with dolfin's parallel-aware point location.

	Args:
	    parent_function: Field on the parent mesh.
	    sub_function: Field on the submesh, overwritten.
	"""
	dolfin.LagrangeInterpolator.interpolate(sub_function, parent_function)
