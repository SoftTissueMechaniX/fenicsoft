"""Integration and regression tests for the 1D Consolidation simulation.

Tests cover solver convergence, physical validity, and MPI consistency.
"""

import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main_two_steps import UserInputs, main_two_steps


@pytest.fixture(scope="module")
def simulation_results(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Any]:
	"""Standard physics check fixture that runs the primary simulation once.

	Args:
	    tmp_path_factory: pytest fixture for creating session-scoped temporary directories.

	Returns:
	    A dictionary containing:
	        - "success" (bool): Whether the solver finished without error.
	        - "metrics" (dict): Numerical error norms from the solver.
	        - "dat_file" (Path or None): Path to the generated QOI file.
	        - "inputs" (UserInputs): The configuration used for the run.
	"""
	tmp_output = tmp_path_factory.mktemp("sim_data")
	inputs = UserInputs(project_prefix=tmp_output)
	success, metrics = main_two_steps(inputs)

	# Locate the file using a glob pattern to be agnostic of the 'results' subfolder name
	dat_file = next(tmp_output.glob("**/*-qois.dat"), None)

	return {"success": success, "metrics": metrics, "dat_file": dat_file, "inputs": inputs}


def test_solver_convergence(simulation_results: Dict[str, Any]) -> None:
	"""Verifies that the main solver flag returns True."""
	assert simulation_results["success"] is True


def test_pressure_error_norm(simulation_results: Dict[str, Any]) -> None:
	"""Checks if the L2 pressure error is within 1% of the load magnitude."""
	l2_errors = simulation_results["metrics"].get("l2_errors", [])
	assert len(l2_errors) > 0
	# assert np.mean(l2_errors) < (0.01 * simulation_results["inputs"].load_magnitude)
	assert np.mean(l2_errors) < (5e-4)


def test_physical_displacement_sign(simulation_results: Dict[str, Any]) -> None:
	"""Ensures that the soil settles (positive displacement) under load."""
	dat_file = simulation_results["dat_file"]
	assert dat_file is not None, "QOI .dat file was never created!"

	df = pd.read_csv(dat_file, sep=r"\s+", skiprows=1, names=["t", "p_right", "u_inlet", "k1", "k2"])
	# Terzaghi compression usually yields positive displacement if u_x is measured as 'settlement'
	assert df["u_inlet"].iloc[-1] > 0


def test_mpi_vs_serial_consistency(tmp_path: Path) -> None:
	"""Verify Serial and MPI results match numerically.

	This test executes the simulation as a separate subprocess to verify
	the CLI entry point and MPI rank partitioning.
	"""
	# Path to main.py relative to this test
	main_path = Path(__file__).parent / "main_two_steps.py"

	def run_cmd(mpiranks: Any):
		print(f"\n--- Launching simulation with {mpiranks} rank(s) ---")
		# 1. Create a clean, absolute path for output
		run_dir = tmp_path / f"mpirank_{mpiranks}"
		run_dir.mkdir(parents=True, exist_ok=True)

		# 2. Build the command exactly as you run it manually
		python_cmd = ["python3", "main_two_steps.py", "--output_dir", str(run_dir)]

		if mpiranks > 1:
			# Simple mpirun without implementation-specific flags
			cmd = ["mpirun", "-n", str(mpiranks)] + python_cmd
		else:
			cmd = python_cmd

		# 3. Execute
		result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(main_path.parent))

		if result.returncode != 0:
			print(f"STDOUT: {result.stdout}")
			print(f"STDERR: {result.stderr}")
			pytest.fail(f"MPI run with {mpiranks} ranks failed.")

		# 4. Find the file. We use a recursive glob because io.configure_environment
		# might nest it under 'consolidation_1D/results/'
		dat_files = list(run_dir.glob("**/*-qois.dat"))
		if not dat_files:
			pytest.fail(f"No QOI file found in {run_dir}. Check main.py output logic.")

		return dat_files[0]

	# --- Comparison ---
	# Read the data, ensuring we skip the header row correctly
	df_serial = pd.read_csv(run_cmd(1), sep=r"\s+", skiprows=1, header=None)
	df_mpi = pd.read_csv(run_cmd(2), sep=r"\s+", skiprows=1, header=None)

	# Use a tolerance (atol) because parallel assembly can lead to tiny
	# floating point differences (1e-12 range)
	pd.testing.assert_frame_equal(df_serial, df_mpi, atol=1e-8, rtol=1e-8)
