"""Unit tests for the environment management module.

This module validates that simulation directory structures are correctly
initialized and that the path logic follows established conventions.
"""

from pathlib import Path
from unittest.mock import patch

import dolfin

from rosaly_hydrogels.io.environment import SimulationPaths, configure_environment


def test_simulation_paths_dataclass() -> None:
	"""Verify that the SimulationPaths dataclass stores paths correctly."""
	paths = SimulationPaths(
		mesh_folder=Path("m"),
		results_folder=Path("r"),
		images_folder=Path("i"),
		outputs_base_name=Path("o"),
		results_base_name=Path("rb"),
	)
	assert paths.mesh_folder == Path("m")
	assert paths.results_base_name == Path("rb")


def test_configure_environment_path_logic(tmp_path: Path) -> None:
	"""Verify the naming convention and folder hierarchy.

	Args:
	    tmp_path: Pytest fixture for a temporary directory.
	"""
	project_root = tmp_path / "sim_01"
	base_name = "case_alpha"

	paths = configure_environment(project_root, base_name)

	assert paths.mesh_folder == project_root / "mesh"
	assert paths.results_folder == project_root / "results"
	assert paths.images_folder == project_root / "images"

	assert paths.outputs_base_name == project_root / base_name
	assert paths.results_base_name == project_root / "results" / base_name


def test_configure_environment_creates_directories(tmp_path: Path) -> None:
	"""Ensure that the required physical directories are created.

	Args:
	    tmp_path: Pytest fixture for a temporary directory.
	"""
	project_root = tmp_path / "my_project"
	configure_environment(project_root, "test")

	assert (project_root / "mesh").is_dir()
	assert (project_root / "results").is_dir()
	assert (project_root / "images").is_dir()


def test_configure_environment_logging_branch(tmp_path: Path, caplog) -> None:  # type: ignore
	"""Trigger the logging info line when a project directory already exists."""
	project_root = tmp_path / "existing_project"
	project_root.mkdir()

	# Ensure the logger is at least at INFO level to capture the record
	import logging

	with caplog.at_level(logging.INFO):
		configure_environment(project_root, "test")

	assert "Cleaning project directory" in caplog.text


def test_configure_environment_unlink_safety(tmp_path: Path) -> None:
	"""Trigger the FileNotFoundError exception during log file cleanup."""
	project_root = tmp_path / "race_condition_test"
	project_root.mkdir()
	(project_root / "fake.sta").touch()

	with patch.object(Path, "unlink", side_effect=FileNotFoundError):
		configure_environment(project_root, "test")


def test_environment_cleanup_integration(tmp_path: Path) -> None:
	"""Test that existing log files and folders are purged upon reconfiguration.

	This ensures that new simulation runs do not mix with stale data.

	Args:
	    tmp_path: Pytest fixture for a temporary directory.
	"""
	project_root = tmp_path / "integration_test"
	project_root.mkdir()

	results_dir = project_root / "results"
	results_dir.mkdir()
	(results_dir / "old_data.xdmf").touch()

	images_dir = project_root / "images"
	images_dir.mkdir()
	(images_dir / "old_plot.png").touch()

	stale_log = project_root / "old_run.sta"
	stale_log.touch()

	configure_environment(project_root, "new_run")

	assert not (results_dir / "old_data.xdmf").exists(), "Old results were not purged."
	assert not stale_log.exists(), "Stale .sta files were not removed."
	assert not (images_dir / "old_plot.png").exists(), "Stale images were not purged."
	assert (project_root / "results").exists(), "Results directory was not recreated."


def test_mpi_synchronization_safe() -> None:
	"""Verify that configure_environment completes without deadlock.

	Since configure_environment contains a comm.Barrier(), this test
	ensures the collective operation is properly implemented.
	"""
	try:
		configure_environment(Path("./.tmp_mpi_test"), "mpi_sync")
	finally:
		if dolfin.MPI.rank(dolfin.MPI.comm_world) == 0:
			import shutil

			shutil.rmtree("./.tmp_mpi_test", ignore_errors=True)
