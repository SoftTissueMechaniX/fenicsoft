r"""Shared test helpers: unit-cube average, homogeneous dilatation, one-cell Hill chain, ``mpirun`` launcher.

``dolfin`` (and the modules built on it) is imported inside the helpers, so collecting the environment and
convention tests does not need it.
"""

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import pytest

K_E, K_P, F_MAX, PHI_C = 200e3, 5e3, 20e3, 0.05  # nominal Hill chain of make_setup: k_e, k_p, f_max (Pa), Phi_c


def cube_mean(expr: Any, mesh: Any = None) -> float:
	r"""Volume average over the unit cube, :math:`\int_\Omega e\,\mathrm dV` (:math:`|\Omega| = 1`).

	Args:
	    expr: UFL scalar.
	    mesh: Unit cube carrying the coefficients of ``expr``; ``None`` builds one (constants only).

	Returns:
	    The average.
	"""
	import dolfin

	if mesh is None:
		mesh = dolfin.UnitCubeMesh(1, 1, 1)
	return dolfin.assemble(expr * dolfin.dx(domain=mesh))


@pytest.fixture
def mean() -> Callable[..., float]:
	"""Volume average over the unit cube.

	Returns:
	    :func:`cube_mean`.
	"""
	return cube_mean


def dilated_kinematics(jac: float) -> tuple[Any, Any]:
	r"""Homogeneous dilatation :math:`\mathbf F = J^{1/3}\mathbf I` of the unit cube.

	Args:
	    jac: :math:`J`.

	Returns:
	    Kinematics and mesh.
	"""
	import dolfin
	from dolfin_mech.kinematics import Kinematics

	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	u = dolfin.Function(dolfin.VectorFunctionSpace(mesh, "CG", 1))
	stretch = jac ** (1.0 / 3.0) - 1.0
	u.interpolate(dolfin.Expression(("s*x[0]", "s*x[1]", "s*x[2]"), s=stretch, degree=1))
	return Kinematics(U=u), mesh


@pytest.fixture
def dilate() -> Callable[[float], tuple[Any, Any]]:
	"""Kinematics of a homogeneous dilatation.

	Returns:
	    :func:`dilated_kinematics`.
	"""
	return dilated_kinematics


@dataclass
class HillSetup:
	r"""One-cell Hill-chain problem: unit cube, :math:`\mathbf f_0 = \mathbf e_x`, :math:`\alpha = 1`.

	Attributes:
	    mesh: Unit cube (6 tetrahedra).
	    u: CG1 displacement.
	    dg0: DG0 space of :math:`\varepsilon_a`.
	    eps_a: Current :math:`\varepsilon_a`.
	    eps_a_old: Previous :math:`\varepsilon_a^n`.
	    law: Hill law (:class:`~fenicsoft.materials.cell.active.hill.law.Constitutive`), :math:`\alpha = 1`.
	"""

	mesh: Any
	u: Any
	dg0: Any
	eps_a: Any
	eps_a_old: Any
	law: Any

	def mean(self, expr: Any) -> float:
		"""Volume average of a UFL scalar (:func:`cube_mean` on :attr:`mesh`).

		Args:
		    expr: UFL scalar.

		Returns:
		    Its average over the cube.
		"""
		return cube_mean(expr, self.mesh)


def make_setup(**overrides: Any) -> HillSetup:
	r"""Build a :class:`HillSetup`; ``overrides`` replace ``Parameters`` fields.

	Args:
	    **overrides: Parameter overrides.

	Returns:
	    The setup, with ``update_time`` already called (:math:`\alpha = 1`).
	"""
	from unittest.mock import MagicMock

	import dolfin
	from dolfin_mech.kinematics import Kinematics

	from fenicsoft.materials.cell.active.activation import ActivePowerConfig
	from fenicsoft.materials.cell.active.hill import law as hill_law

	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	u = dolfin.Function(dolfin.VectorFunctionSpace(mesh, "CG", 1))
	dg0 = dolfin.FunctionSpace(mesh, "DG", 0)
	eps_a, eps_a_old = dolfin.Function(dg0), dolfin.Function(dg0)
	step = MagicMock(t_ini=0.0, t_fin=1.0)
	kwargs: dict[str, Any] = dict(
		phi_c=dolfin.Constant(PHI_C),
		f0=dolfin.Constant((1.0, 0.0, 0.0)),
		activation_configs=[ActivePowerConfig.constant(k_step=0, value=1.0)],
		f_max=F_MAX,
		simulation_steps=[step],
		eps_a=eps_a,
		eps_a_old=eps_a_old,
		k_e=K_E,
		k_p=K_P,
	)
	kwargs.update(overrides)
	law = hill_law.Constitutive(Kinematics(U=u), hill_law.Parameters(**kwargs))
	law.update_time(0.5)
	return HillSetup(mesh, u, dg0, eps_a, eps_a_old, law)


@pytest.fixture
def hill_setup() -> HillSetup:
	"""Default one-cell setup (nominal parameters, alpha = 1).

	Returns:
	    The setup.
	"""
	return make_setup()


@pytest.fixture
def make_hill_setup() -> Callable[..., HillSetup]:
	"""Factory of one-cell setups with parameter overrides.

	Returns:
	    :func:`make_setup`.
	"""
	return make_setup


def run_python_under_mpirun(
	script: Path, args: Sequence[str] = (), n_ranks: int = 2, timeout: float = 300.0
) -> subprocess.CompletedProcess:
	r"""Run ``python script args`` under ``mpirun -n n_ranks`` (current interpreter).

	Open MPI gets ``--oversubscribe`` (and ``--allow-run-as-root`` as root); MPICH's hydra rejects them. The MPI
	singleton variables of the parent (which already initialised MPI through ``dolfin``) are dropped from the
	child environment. ``timeout`` turns a collective-call hang into a ``subprocess.TimeoutExpired`` failure.

	Args:
	    script: Python script.
	    args: Its command-line arguments.
	    n_ranks: Number of MPI ranks.
	    timeout: Wall-clock limit (s).

	Returns:
	    The completed process (``stdout``/``stderr`` as text).
	"""
	version = subprocess.run(["mpirun", "--version"], capture_output=True, text=True, errors="replace", check=False)
	flags: list[str] = []
	if "Open MPI" in version.stdout:
		flags = ["--oversubscribe"] + (["--allow-run-as-root"] if os.geteuid() == 0 else [])
	cmd = ["mpirun", *flags, "-n", str(n_ranks), sys.executable, str(script), *args]
	env = {k: v for k, v in os.environ.items() if not k.startswith(("OMPI_", "PMIX_", "PMI_"))}
	return subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env, timeout=timeout, check=False)


@pytest.fixture
def run_mpi() -> Callable[..., subprocess.CompletedProcess]:
	"""``mpirun`` launcher; skips the test when ``mpirun`` is not available.

	Returns:
	    :func:`run_python_under_mpirun`.
	"""
	if shutil.which("mpirun") is None:
		pytest.skip("mpirun not available")
	return run_python_under_mpirun
