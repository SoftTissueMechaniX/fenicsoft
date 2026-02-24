"""Integration tests for the environment initialization.

Verifies the cleaning of existing artifacts and synchronization behavior
within the simulation workspace.
"""

from pathlib import Path

import dolfin

from rosaly_hydrogels.io.environment import configure_environment


def test_environment_cleanup_integration(tmp_path: Path) -> None:
	"""Test that existing log files and folders are purged upon reconfiguration.

	This ensures that new simulation runs do not mix with stale data.

	Args:
	    tmp_path: Pytest fixture for a temporary directory.
	"""
	project_root = tmp_path / "integration_test"
	project_root.mkdir()

	# 1. Create stale artifacts
	results_dir = project_root / "results"
	results_dir.mkdir()
	(results_dir / "old_data.xdmf").touch()

	images_dir = project_root / "images"
	images_dir.mkdir()
	(images_dir / "old_plot.png").touch()

	stale_log = project_root / "old_run.sta"
	stale_log.touch()

	# 2. Reconfigure environment
	# Note: In a parallel environment, rank 0 handles the deletion.
	configure_environment(project_root, "new_run")

	# 3. Verify cleanup
	assert not (results_dir / "old_data.xdmf").exists(), "Old results were not purged."
	assert not stale_log.exists(), "Stale .sta files were not removed."
	assert not (images_dir / "old_plot.png").exists(), "Stale images were not purged."
	assert (project_root / "results").exists(), "Results directory was not recreated."


def test_mpi_synchronization_safe() -> None:
	"""Verify that configure_environment completes without deadlock.

	Since configure_environment contains a comm.Barrier(), this test
	ensures the collective operation is properly implemented.
	"""
	# This is a minimal check to ensure the call returns across all ranks.
	try:
		# Using a dummy local path
		configure_environment(Path("./.tmp_mpi_test"), "mpi_sync")
	finally:
		# Cleanup if rank 0
		if dolfin.MPI.rank(dolfin.MPI.comm_world) == 0:
			import shutil

			shutil.rmtree("./.tmp_mpi_test", ignore_errors=True)
