# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            23-03-2026         #
# ----------------------------------- #

r"""Shared helper for building piecewise-constant, domain-split material/IC fields.

This one function is reused by :mod:`permeability` (hydraulic conductivity: full
gel value vs. ``1/100`` in the pillars) and :mod:`cell_fraction_porous` (initial
``phi_s0``/``phi_c`` split: ``phi_s0 = 1``/``phi_c = 0`` in the pillars, the
user's own gel values everywhere else). Vectorized with the same
``dofmap.entity_dofs`` idiom as
``playground_biaxial_spherical.mask_field_to_domains``, so it stays MPI-safe
(every process only ever touches its own local cells/dofs).
"""

from __future__ import annotations

from typing import Sequence

import dolfin
import numpy as np


def build_domain_split_dg0_field(
	mesh: dolfin.Mesh,
	domains_mf: dolfin.MeshFunction,
	pillar_markers: Sequence[int],
	pillar_value: float,
	gel_value: float,
	name: str,
	degree: int = 0,
) -> dolfin.Function | dolfin.MultiMeshFunction:
	r"""Build a DG0 scalar field equal to ``pillar_value`` in ``PILLAR_*`` cells, ``gel_value`` elsewhere.

	Args:
	    mesh (dolfin.Mesh): The computational domain (gel + pillars).
	    domains_mf (dolfin.MeshFunction): Cell-wise volume markers (``MicrotissuePillarsMarker``
	        values, as ``int``).
	    pillar_markers (Sequence[int]): The ``PILLAR_*`` marker values (as ``int``) whose cells
	        get ``pillar_value``. Every other cell (in particular every ``GEL_*`` cell) gets
	        ``gel_value``.
	    pillar_value (float): Field value assigned to every pillar cell.
	    gel_value (float): Field value assigned to every non-pillar cell.
	    name (str): Name given to the returned function (for FOI export/debugging).
	    degree (int): Polynomial degree of the DG space. Defaults to 0 (piecewise constant).

	Returns:
	    dolfin.Function: The domain-split DG0 field.
	"""
	space = dolfin.FunctionSpace(mesh, "DG", degree)
	field = dolfin.interpolate(dolfin.Constant(gel_value), space)

	dofmap = space.dofmap()
	tdim = mesh.topology().dim()
	tags = domains_mf.array()

	pillar_set = set(int(m) for m in pillar_markers)
	is_pillar = np.array([t in pillar_set for t in tags])
	pillar_cells = np.where(is_pillar)[0].astype(np.uintp)

	if pillar_cells.size > 0:
		dofs_to_set = dofmap.entity_dofs(mesh, tdim, pillar_cells)
		local_vec = field.vector().get_local()
		local_vec[dofs_to_set] = pillar_value
		field.vector().set_local(local_vec)

	field.vector().apply("insert")
	field.rename(name, name)
	return field
