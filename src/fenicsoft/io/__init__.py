r"""Input/output utilities: CSV, mesh files, checkpoints, workspace and logging.

* :mod:`.csv`: CSV transpose and export.
* :mod:`.mesh`: GMSH ``.msh`` to XDMF conversion and mesh/tag loading.
* :mod:`.mesh_checkpoint`: submesh and field checkpoints (XDMF), see :mod:`fenicsoft.mesh.transfer` for the cut.
* :mod:`.environment`: MPI-aware workspace folders.
* :mod:`.logging`: logging for parallel runs.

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

__all__ = [
	"SimulationPaths",
	"configure_environment",
	"configure_logging",
	"convert_msh_to_xdmf",
	"export_to_csv",
	"load_mesh_data",
	"read_function_checkpoint",
	"transpose_csv",
	"write_function_checkpoint",
	"write_submesh_to_xdmf",
]
