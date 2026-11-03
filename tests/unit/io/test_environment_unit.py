r"""Unit tests for :func:`~fenicsoft.io.environment.configure_environment` (folder layout, cleanup).

Requires ``dolfin``.
"""

from pathlib import Path
from unittest.mock import patch

from fenicsoft.io.environment import SimulationPaths, configure_environment


def test_simulation_paths_dataclass() -> None:
	r"""SimulationPaths stores the given paths unchanged."""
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
	r"""Paths follow ``root/{mesh,results,images}``, ``root/base`` and ``root/results/base``."""
	project_root = tmp_path / "sim_01"
	base_name = "case_alpha"

	paths = configure_environment(project_root, base_name)

	assert paths.mesh_folder == project_root / "mesh"
	assert paths.results_folder == project_root / "results"
	assert paths.images_folder == project_root / "images"

	assert paths.outputs_base_name == project_root / base_name
	assert paths.results_base_name == project_root / "results" / base_name


def test_configure_environment_creates_directories(tmp_path: Path) -> None:
	r"""The ``mesh``, ``results`` and ``images`` directories are created."""
	project_root = tmp_path / "my_project"
	configure_environment(project_root, "test")

	assert (project_root / "mesh").is_dir()
	assert (project_root / "results").is_dir()
	assert (project_root / "images").is_dir()


def test_configure_environment_logging_branch(tmp_path: Path, caplog) -> None:  # type: ignore
	r"""An existing project directory logs "Cleaning project directory"."""
	project_root = tmp_path / "existing_project"
	project_root.mkdir()

	# Ensure the logger is at least at INFO level to capture the record
	import logging

	with caplog.at_level(logging.INFO):
		configure_environment(project_root, "test")

	assert "Cleaning project directory" in caplog.text


def test_configure_environment_unlink_safety(tmp_path: Path) -> None:
	r"""A FileNotFoundError while removing a ``.sta`` file is ignored."""
	project_root = tmp_path / "race_condition_test"
	project_root.mkdir()
	(project_root / "fake.sta").touch()

	with patch.object(Path, "unlink", side_effect=FileNotFoundError):
		paths = configure_environment(project_root, "test")

	assert (project_root / "fake.sta").exists()  # unlink "lost the race": the file is left, no error
	assert paths.results_folder.is_dir()
	assert paths.mesh_folder.is_dir()
	assert paths.images_folder.is_dir()


def test_environment_cleanup_integration(tmp_path: Path) -> None:
	r"""Reconfiguring purges old results, images and ``.sta`` files and recreates ``results``."""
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


def test_configure_environment_waits_on_barrier(tmp_path: Path) -> None:
	r"""Ranks synchronise exactly once (``comm.Barrier()``) and the workspace is created."""
	with patch("fenicsoft.io.environment.comm") as mock_comm:
		paths = configure_environment(tmp_path / "mpi_sync", "mpi_sync")

	mock_comm.Barrier.assert_called_once_with()
	assert paths.results_folder.is_dir()
