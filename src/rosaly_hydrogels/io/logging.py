"""Logging configuration utilities for parallel FEM simulations."""

import logging
import sys

import dolfin


def configure_logging(rank: int) -> logging.Logger:
	"""Configure global logging behavior and suppress FEniCS-specific verbosity.

	This function streamlines console output for parallel execution. It sets a
	standard timestamped format, silences noisy underlying libraries (FFC, UFL),
	and ensures that only the root process provides high-level progress updates.

	.. note::
	    To prevent interleaved output in parallel environments, this function
	    demotes all non-root ranks to ``ERROR`` level logging, effectively
	    restricting ``INFO`` and ``WARNING`` messages to Rank 0.

	Args:
	    rank (int): The MPI rank of the current process (typically from
	        ``comm.Get_rank()``).

	Returns:
	    logging.Logger: A configured logger instance for the current module.

	Example:
	    >>> logger = configure_logging(comm.Get_rank())
	    >>> logger.info("Assembling stiffness matrix...")
	    # Only prints once, even if running on 64 cores.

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
