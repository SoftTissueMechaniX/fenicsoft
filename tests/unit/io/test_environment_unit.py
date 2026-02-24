"""Unit tests for the environment management module.

This module validates that simulation directory structures are correctly
initialized and that the path logic follows established conventions.
"""

from pathlib import Path
from unittest.mock import patch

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

	# Check folder structure
	assert paths.mesh_folder == project_root / "mesh"
	assert paths.results_folder == project_root / "results"
	assert paths.images_folder == project_root / "images"

	# Check base name concatenation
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
	"""Trigger the logging info line when a project directory already exists.

	This targets Line 77 of io/environment.py.
	"""
	project_root = tmp_path / "existing_project"
	project_root.mkdir()

	# Ensure the logger is at least at INFO level to capture the record
	import logging

	with caplog.at_level(logging.INFO):
		configure_environment(project_root, "test")

	assert "Cleaning project directory" in caplog.text


def test_configure_environment_unlink_safety(tmp_path: Path) -> None:
	"""Trigger the FileNotFoundError exception during log file cleanup.

	This targets Lines 86-87 of io/environment.py by mocking unlink
	to raise the specific error.
	"""
	project_root = tmp_path / "race_condition_test"
	project_root.mkdir()
	(project_root / "fake.sta").touch()

	# Mock Path.unlink to raise FileNotFoundError even if glob found the file
	with patch.object(Path, "unlink", side_effect=FileNotFoundError):
		# This should not raise an error because of the try/except pass
		configure_environment(project_root, "test")
