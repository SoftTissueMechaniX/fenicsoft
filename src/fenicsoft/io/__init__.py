r"""Input/output utilities: CSV, mesh files, checkpoints, workspace, logging and SI results.

* :mod:`.csv`: CSV export, numeric columns by name (:func:`.read_csv_columns`), transpose.
* :mod:`.qois`: QOI ``.dat`` files of ``dolfin_mech`` (:func:`.read_qois`).
* :mod:`.mesh`: GMSH ``.msh`` to XDMF conversion and mesh/tag loading.
* :mod:`.mesh_checkpoint`: submesh and field checkpoints (XDMF), see :mod:`fenicsoft.mesh.transfer` for the cut.
* :mod:`.environment`: MPI-aware workspace folders.
* :mod:`.logging`: logging for parallel runs.
* :mod:`.process`: end of an MPI run without the interpreter teardown (:func:`.exit_now`).
* :mod:`.xdmf_reading`: time stamps :math:`t_k` of a results XDMF.
* :mod:`.xdmf_units`: results XDMF/HDF5 written on a scaled mesh brought back to SI,
  :math:`\mathbf X \leftarrow L_0 \hat{\mathbf X}`, :math:`t \leftarrow t_0 \hat t`.

Note:
    Developed by Thomas Lavigne (LMS, Polytechnique) for the ANR ROSALY project.
    Created: 2025-12-18
"""

from .csv import (
	export_to_csv,
	read_csv_columns,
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
from .process import exit_now
from .qois import read_qois
from .xdmf_reading import read_time_stamps
from .xdmf_units import is_redimensionalized, redimensionalize_results

__all__ = [
	"SimulationPaths",
	"configure_environment",
	"configure_logging",
	"convert_msh_to_xdmf",
	"exit_now",
	"export_to_csv",
	"is_redimensionalized",
	"load_mesh_data",
	"read_csv_columns",
	"read_function_checkpoint",
	"read_qois",
	"read_time_stamps",
	"redimensionalize_results",
	"transpose_csv",
	"write_function_checkpoint",
	"write_submesh_to_xdmf",
]
