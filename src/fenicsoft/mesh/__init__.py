r"""Operations on ``dolfin`` meshes in memory (no file I/O).

:mod:`.transfer`: submesh extraction by cell tags, facet-tag projection, P1/DG0 field gather and interpolation onto
a submesh (serial only).

:mod:`.query`: geometric queries (:func:`closest_vertex`, MPI-aware).

Note:
    Developed by Thomas Lavigne (LMS, Polytechnique) for the ANR ROSALY project.
"""

from .query import closest_vertex
from .transfer import (
	GatherMap,
	build_dg0_gather_map,
	build_indicator_meshfunction,
	build_p1_gather_map,
	extract_submesh_by_tags,
	project_facet_tags,
	transfer_dg0_field,
	transfer_field_by_interpolation,
	transfer_p1_field,
)

__all__ = [
	"GatherMap",
	"build_dg0_gather_map",
	"build_indicator_meshfunction",
	"build_p1_gather_map",
	"closest_vertex",
	"extract_submesh_by_tags",
	"project_facet_tags",
	"transfer_dg0_field",
	"transfer_field_by_interpolation",
	"transfer_p1_field",
]
