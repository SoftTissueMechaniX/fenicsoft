"""ROSALY: A utility package for mesh processing and CSV data handling.

This package provides a suite of tools developed for the ANR ROSALY project,
focusing on converting finite element meshes and managing data exports
for LaTeX-compatible reporting.

Main Features:
    * CSV utilities for transposing and exporting datasets.
    * Mesh utilities for converting MSH files to XDMF and loading mesh data.

Author:
    Thomas Lavigne (LMS, Polytechnique)
Fund:
    ANR ROSALY
Date:
    18-12-2025
"""

from .csv import (
	export_to_csv,
	transpose_csv,
)
from .mesh import (
	convert_msh_to_xdmf,
	load_mesh_data,
)

__all__ = [
	# csv
	"transpose_csv",
	"export_to_csv",
	# mesh
	"convert_msh_to_xdmf",
	"load_mesh_data",
]
