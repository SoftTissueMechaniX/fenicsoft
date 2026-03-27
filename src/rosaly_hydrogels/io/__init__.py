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
from .step import Step

__all__ = [
	"SimulationPaths",
	"configure_environment",
	"configure_logging",
	"convert_msh_to_xdmf",
	"export_to_csv",
	"load_mesh_data",
	"Step",
	"transpose_csv",
]
