r"""Logging configuration for parallel FEniCS runs."""

import logging
import sys

import dolfin


def configure_logging(rank: int) -> logging.Logger:
	r"""Configure the root logger (timestamped, stdout) and silence library verbosity.

	FFC, UFL, dolfin, meshio, pyvista, h5py and matplotlib loggers are set to ``WARNING``. Non-root ranks are set to
	``ERROR`` so that ``INFO`` messages are printed once (rank 0, which also prints the dolfin version).

	Args:
	    rank: MPI rank of the current process.

	Returns:
	    Logger of this module.
	"""
	logging.basicConfig(
		level=logging.INFO,
		format="%(asctime)s - %(levelname)s - %(message)s",
		handlers=[
			logging.StreamHandler(sys.stdout)  # This forces stdout
		],
	)
	logger = logging.getLogger(__name__)

	for component in ["ffc", "FFC", "ufl", "dolfin", "meshio", "pyvista", "h5py", "matplotlib"]:
		logging.getLogger(component).setLevel(logging.WARNING)

	if rank != 0:
		logging.getLogger().setLevel(logging.ERROR)
	else:
		logging.getLogger().setLevel(logging.INFO)
		print("dolfin version: ", dolfin.__version__)
	return logger
