# ----------------------------------- #
# Author:          Thomas Lavigne     #
# Affiliation:     LMS, Polytechnique #
# Fund:            ANR ROSALY         #
# Date:            23-03-2026         #
# ----------------------------------- #

r"""Spatially varying hydraulic conductivity for the porous microtissue-pillars demo.

**Why this exists (see also this package's own module docstring / the "how to
manage :math:`p_l` in the pillars" note in ``playground_biaxial_porous_spherical.py``):**
:math:`p_l` stays a single, continuous ``dolfin_mech`` subsol defined over the
*whole* mesh -- gel and pillars alike, exactly the way ``theta``/``phi`` are in
the monophasic demo. What actually encodes "the pillars are effectively solid
to the fluid" is **not** a restriction of the unknown set, but a spatially
varying material coefficient: the reference (Lagrangian) hydraulic conductivity
tensor :math:`\mathbf{K}_L` entering :class:`fenicsoft.operators.darcy_gradient.DarcyGradient`
is built here as a genuine ``dolfin.Function`` (not a single ``dolfin.Constant``),
equal to the gel's own value in every ``GEL_*`` cell and to
:attr:`UserInputs.pillar_permeability_ratio` (:math:`1/100` by default) times
that value in every ``PILLAR_*`` cell.
"""

from __future__ import annotations

from typing import Sequence

import dolfin
from domain_fields import build_domain_split_dg0_field


def build_hydraulic_conductivity_scalar_field(
	mesh: dolfin.Mesh,
	domains_mf: dolfin.MeshFunction,
	pillar_markers: Sequence[int],
	k_gel_scalar: float,
	pillar_permeability_ratio: float = 1.0 / 100.0,
	name: str = "hydraulic_conductivity_scalar",
) -> dolfin.Function | dolfin.MultiMeshFunction:
	r"""Build the scalar hydraulic conductivity field, domain-split gel/pillar.

	Args:
	    mesh (dolfin.Mesh): The computational domain (gel + pillars).
	    domains_mf (dolfin.MeshFunction): Cell-wise volume markers.
	    pillar_markers (Sequence[int]): The ``PILLAR_*`` marker values (as ``int``).
	    k_gel_scalar (float): The gel's own hydraulic conductivity,
	        :math:`(\text{permeability}/\text{viscosity}) \times \text{time unit factor}`
	        -- same construction as ``main_internal_variable.UserInputs.hydraulic_conductivity_scalar``.
	    pillar_permeability_ratio (float): Ratio of the pillar's conductivity to the gel's own
	        (:math:`1/100` per this demo's spec). Must be strictly between 0 (exclusive, or the
	        Darcy operator degenerates in the pillars -- a small positive floor keeps the
	        pressure field well-posed everywhere) and 1.
	    name (str): Name given to the returned scalar field.

	Returns:
	    dolfin.Function: DG0 scalar field, :math:`k_{gel}` in ``GEL_*`` cells,
	    :math:`k_{gel} \times` ``pillar_permeability_ratio`` in ``PILLAR_*`` cells.

	Raises:
	    ValueError: If ``pillar_permeability_ratio`` is not strictly between 0 and 1.
	"""
	if not (0.0 < pillar_permeability_ratio < 1.0):
		raise ValueError(
			f"pillar_permeability_ratio ({pillar_permeability_ratio}) must be strictly between 0 and 1: "
			"the pillars should be much less permeable than the gel, but a genuinely zero (or negative) "
			"conductivity makes the whole-mesh Darcy operator singular/ill-posed inside the pillars."
		)
	return build_domain_split_dg0_field(
		mesh=mesh,
		domains_mf=domains_mf,
		pillar_markers=pillar_markers,
		pillar_value=k_gel_scalar * pillar_permeability_ratio,
		gel_value=k_gel_scalar,
		name=name,
	)


def as_isotropic_conductivity_tensor(k_scalar_field: dolfin.Function | dolfin.MultiMeshFunction) -> dolfin.tensor:  # type: ignore
	r"""Wrap a scalar conductivity field into the isotropic tensor.

	:class:`~fenicsoft.operators.darcy_gradient.DarcyGradient` expects.

	Args:
	    k_scalar_field (dolfin.Function): The scalar field built by
	        :func:`build_hydraulic_conductivity_scalar_field`.

	Returns:
	    Any: The UFL tensor expression :math:`\mathbf{K}_L = k(\mathbf{x})\, \mathbb{1}_3`, directly
	    usable as ``DarcyGradient``'s own ``conductivity`` argument (a UFL expression is accepted
	    anywhere ``dolfin.as_tensor`` output is, since both are plain UFL).
	"""
	return k_scalar_field * dolfin.Identity(3)
