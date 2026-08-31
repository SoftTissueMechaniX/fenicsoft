"""ROSALY: A utility package for mesh processing and CSV data handling.

This package provides a suite of tools developed for the ANR ROSALY project,
focusing on converting finite element meshes and managing data exports
for LaTeX-compatible reporting.

Main Features:
    - CSV utilities for transposing and exporting datasets.
    - Mesh utilities for converting MSH files to XDMF and loading mesh data.
    - Environment configuration for MPI-aware simulation workspaces.
    - Global logging management for parallel FEniCS simulations.

Note:
    Developed by Thomas Lavigne (LMS, Polytechnique) for the ANR ROSALY project.
    Created: 2025-12-18
"""

from .csv import (
	export_to_csv,
	transpose_csv,
)
from .environment import SimulationPaths, configure_environment
from .logging import configure_logging
from .mesh import (
	convert_msh_to_xdmf,
	load_mesh_data,
)
from .mesh_checkpoint import (
	read_function_checkpoint,
	write_function_checkpoint,
	write_submesh_to_xdmf,
)
from .mesh_transfer import (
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
from .periodic_time_integrator import PeriodicTimeIntegrator, TimeInterval, should_write_at_call
from .step import Step

__all__ = [
	"GatherMap",
	"PeriodicTimeIntegrator",
	"SimulationPaths",
	"build_dg0_gather_map",
	"build_indicator_meshfunction",
	"build_p1_gather_map",
	"configure_environment",
	"configure_logging",
	"convert_msh_to_xdmf",
	"export_to_csv",
	"extract_submesh_by_tags",
	"load_mesh_data",
	"project_facet_tags",
	"read_function_checkpoint",
	"should_write_at_call",
	"Step",
	"TimeInterval",
	"transfer_dg0_field",
	"transfer_field_by_interpolation",
	"transfer_p1_field",
	"transpose_csv",
	"write_function_checkpoint",
	"write_submesh_to_xdmf",
]
