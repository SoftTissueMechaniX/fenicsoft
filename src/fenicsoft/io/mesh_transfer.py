r"""Exact, non-point-wise solution transfer between a parent mesh and a tagged submesh.

This module implements the "Stage A to Stage B" solution-transfer step
sketched in ``ISSUE_64_description.md``: carrying a converged solution from
the full 3-patch microtissue mesh (:mod:`fenicsoft.mesh_geometries.
microtissue_pillars`, all pillars clamped) onto the reduced, ``CORE``-only
mesh used once the side patches are released — without a per-vertex Python
evaluation loop, which is the exact pattern that already caused a "multi-hour
ordeal" once tried for boundary-condition assembly at fine mesh resolution
elsewhere in this codebase (see ``MR_63_description.md``, section 3).

1. Two transfer strategies
---------------------------
Because the reduced mesh is built as a genuine geometric subset of the full
mesh (the ``CORE`` gel patch and its pillars are never remeshed
independently — they are the exact same tagged cells, extracted with
:func:`extract_submesh_by_tags`), two field-transfer strategies are
available, in increasing order of generality. Volume (domain) tags are
projected onto the submesh automatically by :func:`extract_submesh_by_tags`;
:func:`project_facet_tags` does the same for facet (boundary) tags, such as
the pillar-base clamp marker needed to re-apply the Dirichlet BC on the
reduced mesh.

* :func:`build_p1_gather_map` / :func:`transfer_p1_field` — an **exact**
  :math:`O(N)` index gather for :math:`P_1` (linear Lagrange) fields, valid
  because a :math:`P_1` field's degrees of freedom coincide with mesh
  vertices: the submesh's own
  ``dolfin.SubMesh.data().array("parent_vertex_indices", 0)`` already gives
  the vertex-to-vertex correspondence "for free", so composing it with each
  space's ``dof_to_vertex_map``/``vertex_to_dof_map`` yields a plain array of
  parent-DOF indices — no coordinate search of any kind. This is the relevant
  path for the future triphasic fields (:math:`p_l`, :math:`\phi_c`), which
  are :math:`P_{k-1}` (typically :math:`P_1`) in this codebase's convention
  (see e.g. ``demos/smooth_muscle_cells/porous_hydrogel``).
* :func:`build_dg0_gather_map` / :func:`transfer_dg0_field` — the exact
  cell-wise analogue of the :math:`P_1` gather above, for piecewise-constant
  (:math:`P_0`, "DG0") fields such as the fiber orientation field
  :math:`\mathbf{f}_0` used by
  :mod:`fenicsoft.materials.orientation_factory_methods`. A :math:`P_0`
  field's degrees of freedom coincide with *cells* rather than vertices, so
  the submesh's own ``parent_cell_indices`` map (the same map
  :func:`extract_submesh_by_tags` already uses to re-project domain tags) is
  composed with each space's ``dofmap().cell_dofs`` instead of a
  vertex-to-dof map. This path matters specifically for history-dependent
  fields: unlike stress (an algebraic function of the deformation gradient
  in a purely hyperelastic material), a remodeled fiber field is genuine
  persistent state updated by its own explicit ODE
  (:func:`fenicsoft.materials.orientation_factory_methods.remodel_fibers_strain`)
  and is *not* recoverable from the displacement field alone — it must be
  transferred explicitly, exactly like :math:`p_l`/:math:`\phi_c` will need
  to be once the triphasic upgrade lands.
* :func:`transfer_field_by_interpolation` — a thin wrapper around
  ``dolfin.LagrangeInterpolator``, valid for **any** Lagrange degree
  (including the :math:`P_2` displacement field these demos typically use).
  It is not a raw index gather (it locates, per target DOF, the source cell
  containing that DOF's coordinate via a compiled bounding-box-tree search),
  but it is a single compiled call over the whole field at once, not a
  per-vertex Python loop — the actual expensive pattern this module exists to
  avoid. It is **not** appropriate for :math:`P_0` fields (a coordinate-based
  interpolator has no well-defined meaning for a piecewise-constant field
  evaluated exactly at a cell boundary); use :func:`build_dg0_gather_map` /
  :func:`transfer_dg0_field` for those instead.

.. note::
    **Serial correctness confirmed in the devcontainer.** All of this
    module's unit tests (P1/DG0 gather exactness, indicator/submesh
    extraction, ``LagrangeInterpolator`` fallback) pass against the actual
    dolfin 2019.2.0.dev0 build. This surfaced one real bug (now fixed): this
    dolfin build does **not** populate a ``"parent_facet_indices"``
    mesh-data array on ``dolfin.SubMesh`` (only ``"parent_vertex_indices"``
    and ``"parent_cell_indices"`` exist), and deriving the facet
    correspondence from ``"parent_vertex_indices"`` instead (a first attempt
    at a fix) returned zero matches when actually run -- see
    :func:`project_facet_tags`'s docstring for the geometric-midpoint
    matching approach used instead, and why it sidesteps both problems.

.. warning::
    **This module's functions are only ever safe to call in serial.**
    ``dolfin.SubMesh`` (dolfin 2019.2.0.dev0, legacy) is known to have rough
    edges under MPI domain decomposition: the parent and submesh partitioning
    are not guaranteed to agree, so ``parent_vertex_indices`` may reference
    vertices owned by a different rank than the one currently holding the
    corresponding submesh vertex (and ``parent_cell_indices`` the analogous
    rank mismatch for cells). :func:`build_p1_gather_map`/
    :func:`transfer_p1_field`, :func:`build_dg0_gather_map`/
    :func:`transfer_dg0_field`, :func:`extract_submesh_by_tags` and
    :func:`project_facet_tags` are all only verified correct in **serial**,
    and this has not changed since the note above (only the *facet*-tag bug
    it describes was fixed; the underlying MPI limitation of
    ``dolfin.SubMesh`` itself is unrelated and unresolved).

    Rather than working around this (which would need either a hand-rolled
    ``MPI.allgather``/redistribution pass, or restricting every field to
    :func:`transfer_field_by_interpolation`'s parallel-aware but
    point-location-based approach, which is not valid for :math:`P_0` fields
    like :math:`\mathbf{f}_0` -- see above), the microtissue demos
    (``demos/smooth_muscle_cells/monophasic_environment/microtissue_pillars``)
    sidestep the question entirely: every function in this module is called
    from exactly one place, ``cut_to_core.py``, which is a **deliberately,
    enforced-at-runtime serial script** (never invoked under ``mpirun`` --
    see that script's module docstring for the full design and
    ``run_pipeline.sh`` for a runner that cannot get this wrong). The actual
    MPI-parallel stages (Stage A's and Stage B's own solves) never call
    anything in this module; they only read/write plain XDMF via
    :mod:`fenicsoft.io.mesh` / :mod:`fenicsoft.io.mesh_checkpoint`, which
    *are* ordinary, already-parallel-safe dolfin I/O.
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
	"""Build a 0/1 cell-valued indicator MeshFunction for a set of domain tags.

	Args:
	    mesh (dolfin.Mesh): The parent mesh ``domains_mf`` is defined on.
	    domains_mf (dolfin.MeshFunction): Cell-valued subdomain tags (e.g. the
	        markers from :class:`fenicsoft.mesh_geometries.MicrotissuePillarsMarker`).
	    tags (Sequence[int]): The set of tag values to mark as ``1`` (all
	        others are marked ``0``). For the Stage A -> Stage B transfer this
	        is typically ``(GEL_CORE, PILLAR_CORE)``.

	Returns:
	    dolfin.MeshFunction: A ``size_t`` cell MeshFunction, ``1`` on cells
	    whose ``domains_mf`` value is in ``tags``, ``0`` elsewhere.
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
	"""Extract the submesh spanned by a set of domain tags, keeping their fine tags.

	Builds an indicator MeshFunction (see :func:`build_indicator_meshfunction`),
	extracts a ``dolfin.SubMesh`` from it, then re-projects the original
	(fine-grained) ``domains_mf`` values onto the submesh's own cells via the
	submesh's ``parent_cell_indices`` map -- so, for example, a ``CORE``
	submesh built from ``(GEL_CORE, PILLAR_CORE)`` still distinguishes gel
	from pillar cells afterwards (needed to reassign the two different
	materials on the reduced mesh, exactly as on the full mesh).

	Args:
	    mesh (dolfin.Mesh): The parent (Stage A) mesh.
	    domains_mf (dolfin.MeshFunction): The parent mesh's cell-valued
	        subdomain tags.
	    tags (Sequence[int]): The domain tags to keep (e.g. ``(GEL_CORE,
	        PILLAR_CORE)`` for the Stage B ``CORE``-only mesh).

	Returns:
	    Tuple[dolfin.SubMesh, dolfin.MeshFunction]: The extracted submesh and
	    a new cell-valued MeshFunction, defined on that submesh, carrying the
	    original fine-grained tags.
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
	"""Quantize a facet midpoint onto an integer grid of spacing ``tol``.

	Args:
	    midpoint (dolfin.Point): The facet's midpoint (``dolfin.Facet.midpoint()``).
	    tol (float): The grid spacing, in the mesh's own length unit.

	Returns:
	    Tuple[int, int, int]: An integer bucket key such that two midpoints
	    within roughly ``tol`` of each other collide.
	"""
	return (
		int(round(midpoint.x() / tol)),
		int(round(midpoint.y() / tol)),
		int(round(midpoint.z() / tol)),
	)


def project_facet_tags(submesh: dolfin.SubMesh, parent_boundaries_mf: dolfin.MeshFunction) -> dolfin.MeshFunction:
	"""Project a parent mesh's facet tags (e.g. boundary markers) onto a submesh.

	Complements :func:`extract_submesh_by_tags` (which projects *cell* tags):
	this is needed to keep boundary markers -- such as a pillar-base clamp
	tag -- usable for Dirichlet BC application once a reduced mesh has been
	extracted.

	.. note::
	    **Why geometric midpoint matching, not a mesh-data index array.**
	    Two earlier versions of this function were tried and rejected against
	    the actual devcontainer (dolfin 2019.2.0.dev0):

	    1. ``submesh.data().array("parent_facet_indices", ...)`` -- this
	       array simply does not exist. ``dolfin.SubMesh`` only populates
	       ``"parent_vertex_indices"`` and ``"parent_cell_indices"`` by
	       default (confirmed by ``MeshData.cpp``'s "Unable to access mesh
	       data" error).
	    2. Deriving facet correspondence from ``"parent_vertex_indices"`` by
	       mapping each submesh facet's vertex-index set through it and
	       looking that set up against the parent's tagged facets -- this
	       *should* work in principle, but returned zero matches when
	       actually run, and there was no way to debug dolfin's internal
	       facet/vertex numbering interaction from outside the devcontainer.

	    This version instead matches facets by their **geometric midpoint**
	    (``dolfin.Facet.midpoint()``, the same API already used by this
	    module's own tests to locate boundary facets in the first place):
	    since ``dolfin.SubMesh`` copies the coordinates of retained vertices
	    verbatim (no interpolation, no transform), a submesh facet's midpoint
	    coincides with its parent facet's midpoint, up to floating-point
	    summation order. Matching is done via a spatial hash (an integer grid
	    quantized to a tolerance scaled by the parent mesh's own
	    ``hmax()``), not a per-facet search against the other mesh: still a
	    single :math:`O(N)` pass to build the lookup table plus a single
	    :math:`O(N)` pass with :math:`O(1)` amortized dict lookups, exactly
	    the complexity class the module's other transfer functions target
	    (see the module docstring) -- it is a different *key*, not a
	    reintroduction of the point-wise search this module exists to avoid.

	Args:
	    submesh (dolfin.SubMesh): A submesh extracted with
	        :func:`extract_submesh_by_tags` (or directly via ``dolfin.SubMesh``).
	    parent_boundaries_mf (dolfin.MeshFunction): The parent mesh's
	        facet-valued tags (topological dimension = ``mesh.topology().dim() - 1``).
	        Facets tagged ``0`` are treated as untagged (this codebase's
	        convention, see e.g. :func:`build_indicator_meshfunction`) and are
	        not entered into the lookup table.

	Returns:
	    dolfin.MeshFunction: A facet-valued MeshFunction on ``submesh``,
	    carrying the parent's tag for every facet that has a corresponding
	    tagged parent facet (all other facets -- including any newly created
	    by the cut -- are left at the MeshFunction's default value of 0).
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
	r"""Build the exact parent-DOF gather index array for a :math:`P_1` scalar space.

	For a linear (:math:`P_1`) Lagrange space, degrees of freedom coincide
	with mesh vertices, so the submesh's own vertex-to-vertex correspondence
	(``submesh.data().array("parent_vertex_indices", 0)``, computed once by
	``dolfin.SubMesh`` at extraction time) can be composed with each space's
	``dof_to_vertex_map``/``vertex_to_dof_map`` to give a plain array of
	parent-space DOF indices, with no coordinate search of any kind:

	.. math::

	    \text{gather}[i_{sub}] = \text{vertex\_to\_dof}_{parent}\big(
	        \text{parent\_vertex\_indices}\big[
	            \text{dof\_to\_vertex}_{sub}(i_{sub})
	        \big]
	    \big)

	Args:
	    submesh (dolfin.SubMesh): A submesh extracted with
	        :func:`extract_submesh_by_tags` (or directly via ``dolfin.SubMesh``).
	    parent_space (dolfin.FunctionSpace): A scalar, degree-1 Lagrange space
	        on the parent mesh.
	    sub_space (dolfin.FunctionSpace): A scalar, degree-1 Lagrange space on
	        ``submesh``, built with the same element family.

	Returns:
	    GatherMap: An integer array ``gather`` such that, for a Function
	    ``u_parent`` on ``parent_space`` and ``u_sub`` on ``sub_space``,
	    ``u_sub.vector()[:] = u_parent.vector()[gather]`` transfers the field
	    exactly (serial only -- see the module-level MPI warning).

	Raises:
	    ValueError: If either space is not degree-1 scalar Lagrange.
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
	"""Transfer a :math:`P_1` field from the parent mesh onto the submesh, exactly.

	Args:
	    parent_function (dolfin.Function): The converged Stage A field.
	    sub_function (dolfin.Function): The Stage B field to initialize
	        (modified in place).
	    gather_map (GatherMap): The index array from :func:`build_p1_gather_map`.
	"""
	sub_function.vector()[:] = parent_function.vector()[gather_map]


def build_dg0_gather_map(
	submesh: dolfin.SubMesh,
	parent_space: dolfin.FunctionSpace,
	sub_space: dolfin.FunctionSpace,
) -> GatherMap:
	r"""Build the exact parent-DOF gather index array for a degree-0 (DG0) space.

	For a piecewise-constant (:math:`P_0`, "DG0") space -- scalar or
	vector-valued, such as the fiber orientation field :math:`\mathbf{f}_0`
	updated in place by
	:func:`fenicsoft.materials.orientation_factory_methods.remodel_fibers_strain`
	-- every degree of freedom is owned by exactly one cell, so the submesh's
	own ``parent_cell_indices`` map (computed once by ``dolfin.SubMesh`` at
	extraction time, the same map :func:`extract_submesh_by_tags` uses to
	re-project domain tags) can be composed with each space's
	``dofmap().cell_dofs`` to give a plain array of parent-space DOF indices,
	with no coordinate search of any kind -- the direct cell-wise analogue of
	:func:`build_p1_gather_map`'s vertex-wise gather.

	Args:
	    submesh (dolfin.SubMesh): A submesh extracted with
	        :func:`extract_submesh_by_tags` (or directly via ``dolfin.SubMesh``).
	    parent_space (dolfin.FunctionSpace): A degree-0 Lagrange (DG0) space on
	        the parent mesh, scalar- or vector-valued.
	    sub_space (dolfin.FunctionSpace): A degree-0 Lagrange (DG0) space on
	        ``submesh``, built with the same element family and value shape.

	Returns:
	    GatherMap: An integer array ``gather`` such that, for a Function
	    ``u_parent`` on ``parent_space`` and ``u_sub`` on ``sub_space``,
	    ``u_sub.vector()[:] = u_parent.vector()[gather]`` transfers the field
	    exactly (serial only -- see the module-level MPI warning).

	Raises:
	    ValueError: If either space is not degree-0, or if the two spaces do
	        not share the same value shape (e.g. one scalar, one vector).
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
	"""Transfer a degree-0 (DG0) field from the parent mesh onto the submesh, exactly.

	Args:
	    parent_function (dolfin.Function): The converged (and possibly
	        remodeled) Stage A field, e.g. the fiber orientation ``f0``.
	    sub_function (dolfin.Function): The Stage B field to initialize
	        (modified in place).
	    gather_map (GatherMap): The index array from :func:`build_dg0_gather_map`.
	"""
	sub_function.vector()[:] = parent_function.vector()[gather_map]


def transfer_field_by_interpolation(parent_function: dolfin.Function, sub_function: dolfin.Function) -> None:
	"""Transfer a field of any Lagrange degree via ``dolfin.LagrangeInterpolator``.

	This is the recommended default for the displacement field (typically
	:math:`P_2` in this codebase's demos): it is not a raw index gather like
	:func:`transfer_p1_field`, but a single compiled call over the whole
	field, not a per-vertex Python loop, and it relies on dolfin's own
	(parallel-aware) point location rather than a rank-local index array
	whose MPI behavior has not been verified here (see the module-level
	warning).

	Args:
	    parent_function (dolfin.Function): The converged Stage A field, on
	        the parent (full) mesh.
	    sub_function (dolfin.Function): The Stage B field to initialize
	        (modified in place), on the extracted submesh.
	"""
	dolfin.LagrangeInterpolator.interpolate(sub_function, parent_function)
