r"""Shared test helpers: unit-cube averages, homogeneous kinematics, mocks, one-cell Hill chain, ``mpirun`` launcher.

``dolfin`` (and the modules built on it) is imported inside the helpers, so collecting the environment and
convention tests does not need it.
"""

import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import pytest

from fenicsoft.optimisation.runner import clean_mpi_environment, mpirun_flags


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
	"""Mark ``mpi`` every test using the ``run_mpi`` fixture (deselected by ``-m "not mpi"``).

	Args:
	    items: Collected tests.
	"""
	for item in items:
		if "run_mpi" in getattr(item, "fixturenames", ()):
			item.add_marker(pytest.mark.mpi)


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


def homogeneous_kinematics(grad_def: Sequence[Sequence[float]]) -> tuple[Any, Any]:
	r"""Homogeneous deformation :math:`\mathbf x = \mathbf F \mathbf X` of the unit square (2x2) or unit cube (3x3).

	:math:`\mathbf u = (\mathbf F - \mathbf I)\mathbf X` is linear, hence exact in CG1: every kinematic quantity is
	uniform and :func:`cube_mean` returns its value.

	Args:
	    grad_def: Deformation gradient :math:`\mathbf F` (2x2 or 3x3).

	Returns:
	    Kinematics and mesh.
	"""
	import dolfin
	import numpy
	from dolfin_mech.kinematics import Kinematics

	disp_grad = numpy.asarray(grad_def, dtype=float) - numpy.eye(len(grad_def))
	dim = disp_grad.shape[0]
	mesh = dolfin.UnitSquareMesh(1, 1) if dim == 2 else dolfin.UnitCubeMesh(1, 1, 1)
	u = dolfin.Function(dolfin.VectorFunctionSpace(mesh, "CG", 1))
	coefficients = {f"h{i}{j}": float(disp_grad[i, j]) for i in range(dim) for j in range(dim)}
	components = tuple(" + ".join(f"h{i}{j}*x[{j}]" for j in range(dim)) for i in range(dim))
	u.interpolate(dolfin.Expression(components, degree=1, **coefficients))
	return Kinematics(U=u), mesh


@pytest.fixture
def deform() -> Callable[[Sequence[Sequence[float]]], tuple[Any, Any]]:
	"""Kinematics of a homogeneous deformation.

	Returns:
	    :func:`homogeneous_kinematics`.
	"""
	return homogeneous_kinematics


def reference_kinematics(grad_def: Sequence[Sequence[float]]) -> SimpleNamespace:
	r"""``numpy`` closed forms of the kinematics of :math:`\mathbf F` (reference values of the law tests).

	.. math::
		J = \det\mathbf F, \quad \mathbf C = \mathbf F^T\mathbf F, \quad I_C = \operatorname{tr}\mathbf C, \quad
		\bar I_C = J^{-2/d} I_C, \quad \mathbf E = \tfrac12(\mathbf C - \mathbf I)

	Args:
	    grad_def: Deformation gradient :math:`\mathbf F`.

	Returns:
	    Namespace with ``dim``, ``I``, ``F``, ``J``, ``C``, ``C_inv``, ``IC``, ``IC_bar``, ``E``.
	"""
	import numpy

	f = numpy.asarray(grad_def, dtype=float)
	dim = f.shape[0]
	identity = numpy.eye(dim)
	jac = float(numpy.linalg.det(f))
	c = f.T @ f
	ic = float(numpy.trace(c))
	return SimpleNamespace(
		dim=dim,
		I=identity,
		F=f,
		J=jac,
		C=c,
		C_inv=numpy.linalg.inv(c),
		IC=ic,
		IC_bar=jac ** (-2.0 / dim) * ic,
		E=0.5 * (c - identity),
	)


@pytest.fixture
def ref_kin() -> Callable[[Sequence[Sequence[float]]], SimpleNamespace]:
	"""``numpy`` reference kinematics.

	Returns:
	    :func:`reference_kinematics`.
	"""
	return reference_kinematics


def cube_tensor_mean(expr: Any, mesh: Any) -> Any:
	r"""Componentwise volume average of a UFL vector or tensor, in one assembly (one JIT form).

	Tested against the constant ("R", degree 0) space :math:`V_R` of the same shape: component :math:`k` of
	:math:`\int_\Omega \mathbf e : \delta\mathbf v\,\mathrm dV`, :math:`\delta\mathbf v \in V_R`, is
	:math:`\int_\Omega e_k\,\mathrm dV` (:math:`|\Omega| = 1`). One form per tensor instead of one per
	component, which keeps the FFC compilations (the cost of these tests) low.

	Args:
	    expr: UFL vector or rank-2 tensor.
	    mesh: Unit square or unit cube carrying its coefficients.

	Returns:
	    ``numpy`` array of shape ``expr.ufl_shape``.
	"""
	import dolfin
	import numpy

	shape = expr.ufl_shape
	if len(shape) == 1:
		space = dolfin.VectorFunctionSpace(mesh, "R", 0, dim=shape[0])
	else:
		space = dolfin.TensorFunctionSpace(mesh, "R", 0, shape=shape)
	integrals = dolfin.assemble(dolfin.inner(expr, dolfin.TestFunction(space)) * dolfin.dx(domain=mesh)).get_local()
	values = numpy.empty(shape)
	for k, index in enumerate(numpy.ndindex(*shape)):  # sub-spaces in row-major component order
		values[index] = integrals[space.sub(k).dofmap().dofs()[0]]
	return values


@pytest.fixture
def tensor_mean() -> Callable[[Any, Any], Any]:
	"""Componentwise volume average.

	Returns:
	    :func:`cube_tensor_mean`.
	"""
	return cube_tensor_mean


def virtual_work_pair(law: Any, mesh: Any) -> tuple[float, float]:
	r"""Energy derivative vs virtual work of ``law`` for a linear :math:`\delta\mathbf u = \mathbf G\mathbf X`.

	.. math::
		D\Psi[\mathbf u](\delta\mathbf u) = \int_\Omega \frac{\partial\Psi}{\partial\mathbf u}\cdot\delta\mathbf u
		\quad\text{vs.}\quad \int_\Omega \mathbf P : \nabla\delta\mathbf u \,\mathrm dV

	Equal when :attr:`pk1` derives from :attr:`ener` (:math:`\mathbf P = \partial\Psi/\partial\mathbf F`).

	Args:
	    law: Hyperelastic law built on a :func:`homogeneous_kinematics`.
	    mesh: Its mesh.

	Returns:
	    ``(energy_derivative, virtual_work)``.
	"""
	import dolfin

	u = law.kinematics.U
	dim = u.ufl_shape[0]
	test_field = {
		2: ("0.3*x[0] - 0.2*x[1]", "0.1*x[0] + 0.4*x[1]"),
		3: ("0.3*x[0] - 0.2*x[1]", "0.1*x[0] + 0.4*x[1]", "-0.5*x[0] + 0.2*x[1] + 0.6*x[2]"),
	}[dim]
	du = dolfin.interpolate(dolfin.Expression(test_field, degree=1), u.function_space())
	dx = dolfin.dx(domain=mesh)
	energy_derivative = dolfin.assemble(dolfin.derivative(law.ener * dx, u, du))
	virtual_work = dolfin.assemble(dolfin.inner(law.pk1, dolfin.grad(du)) * dx)
	return energy_derivative, virtual_work


@pytest.fixture
def virtual_work() -> Callable[[Any, Any], tuple[float, float]]:
	"""Energy derivative vs internal virtual work.

	Returns:
	    :func:`virtual_work_pair`.
	"""
	return virtual_work_pair


@pytest.fixture
def mock_kinematics() -> Any:
	"""``MagicMock`` 3D kinematics, for tests that never evaluate the law (storage, schedules).

	Returns:
	    The mock (``dim = 3``; any other attribute is created on access).
	"""
	from unittest.mock import MagicMock

	return MagicMock(dim=3)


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

	Flags of :func:`fenicsoft.optimisation.mpirun_flags` (Open MPI: ``--oversubscribe``, ``--allow-run-as-root`` as
	root); the MPI singleton variables of the parent (which already initialised MPI through ``dolfin``) are dropped
	from the child environment (:func:`fenicsoft.optimisation.clean_mpi_environment`). ``timeout`` turns a
	collective-call hang into a ``subprocess.TimeoutExpired`` failure.

	Args:
	    script: Python script.
	    args: Its command-line arguments.
	    n_ranks: Number of MPI ranks.
	    timeout: Wall-clock limit (s).

	Returns:
	    The completed process (``stdout``/``stderr`` as text).
	"""
	cmd = ["mpirun", *mpirun_flags("mpirun"), "-n", str(n_ranks), sys.executable, str(script), *args]
	return subprocess.run(
		cmd, capture_output=True, text=True, errors="replace", env=clean_mpi_environment(), timeout=timeout, check=False
	)


@pytest.fixture
def run_mpi() -> Callable[..., subprocess.CompletedProcess]:
	"""``mpirun`` launcher; skips the test when ``mpirun`` is not available.

	Returns:
	    :func:`run_python_under_mpirun`.
	"""
	if shutil.which("mpirun") is None:
		pytest.skip("mpirun not available")
	return run_python_under_mpirun
