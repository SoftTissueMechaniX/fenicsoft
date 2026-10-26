r"""``dolfin_mech.core.TimeIntegrator`` with throttled XDMF output and an optional plateau exit.

The base ``integrate`` writes one XDMF frame per converged substep (thousands on a long adaptive
hold). Here, the XDMF writer (``xdmf_file_sol``) is wrapped in :class:`_DecimatedXDMFFile`, which keeps only a
subset, according to a write period given per step of ``problem.steps`` (or one for all, kinds may be mixed):

* ``int`` :math:`p`: keep substep :math:`k` iff :math:`(k - 1) \bmod p = 0`. For a ~constant ``dt``.
* :class:`TimeInterval` :math:`\Delta`: keep :math:`t` iff :math:`t - t_{last} \ge \Delta`. For an adaptive ``dt``
  (a fixed substep count would give a varying simulated-time resolution).

The period state resets at each step. Always kept, whatever the period:

* the first converged substep of a step,
* the last substep of a step (:math:`t = t_{fin}`),
* the last substep of a plateau exit (below),
* the last converged substep before a solver failure (:math:`dt < dt_{min}`).

Early exit on a plateaued step:
    Opt-in per step: ``min_simu_seconds`` (:class:`~fenicsoft.integration.Step`) must be set by the main script on the
    ``dolfin_mech`` step (``problem.steps[k].min_simu_seconds = ...``; ``dolfin_mech`` has no such field).
    Once :math:`t - t_{ini} \ge` ``min_simu_seconds``, the step ends if every monitored subsol
    (``sol_tol is not None``) satisfies

    .. math::
        \frac{\lVert u - u_{old} \rVert}{\max(\lVert u \rVert, \lVert u_{old} \rVert)} < \varepsilon,

    with :math:`\varepsilon` = ``stagnation_plateau_relative_error``. Not divided by ``dt``: the
    verdict depends on the current ``dt``. ``min_simu_seconds=None`` (default) skips the check.

Note:
    Only the XDMF time series is throttled; logs, ``.sta``, QOIs and VTU/XML outputs are not.
"""

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Union

import dolfin
import dolfin_mech
from dolfin_mech.core import write_VTU_file
from mpi4py import MPI

_STEP_END_ABS_TOL = 1e-9

_RELATIVE_ERROR_ZERO_EPS = 1e-9


@dataclass(frozen=True)
class TimeInterval:
	r"""Write period in simulated time: keep :math:`t` iff :math:`t - t_{last} \ge` ``seconds``.

	Attributes:
	    seconds: Minimum simulated time between two kept frames (> 0).
	"""

	seconds: float

	def __post_init__(self) -> None:
		r"""Validate ``seconds`` is strictly positive.

		Raises:
		    ValueError: If ``seconds`` is not strictly positive.
		"""
		if self.seconds <= 0:
			raise ValueError(f"TimeInterval.seconds must be strictly positive, got {self.seconds}.")


_StepPeriod = Union[int, TimeInterval]


def should_write_at_call(call_index: int, period: int) -> bool:
	r"""Integer-period rule: write call :math:`k` iff :math:`k = 1` or :math:`(k - 1) \bmod p = 0`.

	Dolfin-free (unit-testable). Step ends are handled by :class:`_DecimatedXDMFFile`.

	Args:
	    call_index: 1-based call count :math:`k`, current call included.
	    period: Period :math:`p \ge 1`.

	Returns:
	    True if this call writes.

	Raises:
	    ValueError: If ``period < 1``.
	"""
	if period < 1:
		raise ValueError(f"period must be a positive integer, got {period}.")
	return call_index == 1 or (call_index - 1) % period == 0


def _relative_error(val: float, ref: float) -> float:
	r"""Relative error :math:`val/ref`, as ``dolfin_mech.core.compute_error``.

	Dolfin-free copy (keeps :func:`is_subsol_stagnant` unit-testable without FEniCS), same convention as
	``NonlinearSolver.exit_test``.

	Args:
	    val: Increment norm.
	    ref: Scale norm.

	Returns:
	    ``0.0`` if both are :math:`< 10^{-9}`, ``1.0`` if only ``ref`` is, else ``val/ref``.
	"""
	if abs(ref) < _RELATIVE_ERROR_ZERO_EPS:
		return 0.0 if abs(val) < _RELATIVE_ERROR_ZERO_EPS else 1.0
	return val / ref


def is_subsol_stagnant(
	delta_norm: float,
	scale_norm: float,
	min_relative_error: float = _RELATIVE_ERROR_ZERO_EPS,
) -> bool:
	r"""Stagnation test of one subsol over one substep: :math:`e < \varepsilon`.

	With :math:`e` = :func:`_relative_error` (``delta_norm``, ``scale_norm``). Dolfin-free; the norms come from
	:meth:`DecimatedTimeIntegrator._step_is_stagnant`.

	Args:
	    delta_norm: :math:`\lVert u - u_{old} \rVert_2`.
	    scale_norm: :math:`\max(\lVert u \rVert_2, \lVert u_{old} \rVert_2)`.
	    min_relative_error: Threshold :math:`\varepsilon > 0`. Defaults to ``1e-9`` (effectively no change).

	Returns:
	    True if the subsol is stagnant.

	Raises:
	    ValueError: If :math:`\varepsilon \le 0`.
	"""
	if min_relative_error <= 0:
		raise ValueError(f"min_relative_error must be strictly positive, got {min_relative_error}.")
	return _relative_error(delta_norm, scale_norm) < min_relative_error


class _DecimatedXDMFFile:
	r"""Proxy of an XDMF writer that drops frames according to a per-step write period.

	A call is forwarded iff ``force``, or :math:`t = t_{fin}` of the current step (within ``1e-9``), or the period
	allows it (module docstring). The state (call count, last written :math:`t`) resets when the active step
	changes, detected by identity in ``problem.steps``.
	"""

	def __init__(
		self, xdmf_file: Any, write_period: Union[_StepPeriod, Sequence[_StepPeriod]], time_integrator: Any
	) -> None:
		r"""Wrap an opened XDMF writer.

		Args:
		    xdmf_file: Wrapped writer (already holds :math:`t = 0`).
		    write_period: One period, or one per step of ``problem.steps``.
		    time_integrator: Owner, read for ``step`` and ``problem.steps``.
		"""
		self._xdmf_file = xdmf_file
		self._time_integrator = time_integrator
		n_steps = len(time_integrator.problem.steps)
		self._periods_by_step: List[_StepPeriod] = (
			[write_period] * n_steps if isinstance(write_period, (int, TimeInterval)) else list(write_period)
		)
		self._call_count = 0
		self._last_written_t: Optional[float] = None
		self._last_step_index: Optional[int] = None

	def _current_step_index(self) -> int:
		"""Position, by identity, of the currently active step within ``problem.steps``."""
		return self._time_integrator.problem.steps.index(self._time_integrator.step)

	def write(self, t: float, force: bool = False) -> None:
		r"""Write ``t`` if forced, at the step end, or allowed by the period.

		Args:
		    t: Simulated time.
		    force: Write regardless of the period. Defaults to False.

		Note:
		    No-op if ``t`` equals the last time written in this step (``force`` included): a defensive forced
		    write never duplicates a frame.
		"""
		step_index = self._current_step_index()
		if step_index != self._last_step_index:
			self._call_count = 0
			self._last_written_t = None
			self._last_step_index = step_index
		self._call_count += 1

		if self._last_written_t is not None and abs(t - self._last_written_t) <= _STEP_END_ABS_TOL:
			return

		current_step = self._time_integrator.step
		is_last_substep_of_step = abs(t - current_step.t_fin) <= _STEP_END_ABS_TOL
		period = self._periods_by_step[step_index]

		if isinstance(period, TimeInterval):
			should_write = self._last_written_t is None or (t - self._last_written_t) >= period.seconds
		else:
			should_write = should_write_at_call(self._call_count, period)

		if force or is_last_substep_of_step or should_write:
			self._xdmf_file.write(t)
			self._last_written_t = t

	def close(self) -> None:
		"""Close the wrapped file."""
		self._xdmf_file.close()


class DecimatedTimeIntegrator(dolfin_mech.core.TimeIntegrator):
	r"""``dolfin_mech.core.TimeIntegrator`` with throttled XDMF output and an optional plateau exit.

	See the module docstring. ``write_period=1`` writes every substep, as the base class (no proxy built).

	Args:
	    *args: Forwarded to ``dolfin_mech.core.TimeIntegrator.__init__``.
	    write_period: ``int`` (substeps) or :class:`TimeInterval` (simulated time); one value, or one per step
	        of ``problem.steps``. Defaults to 1.
	    stagnation_plateau_relative_error: Plateau threshold :math:`\varepsilon` (:func:`is_subsol_stagnant`);
	        one value, or one per subsol of ``problem.subsols``. Independent of ``sol_tol``. Defaults to ``1e-9``.
	    **kwargs: Forwarded to ``dolfin_mech.core.TimeIntegrator.__init__``.

	Raises:
	    TypeError: If a per-step / per-subsol entry has the wrong type.
	    ValueError: If a sequence has the wrong length, or a period / threshold is not positive.
	"""

	def __init__(
		self,
		*args: Any,
		write_period: Union[_StepPeriod, Sequence[_StepPeriod]] = 1,
		stagnation_plateau_relative_error: Union[float, Sequence[float]] = _RELATIVE_ERROR_ZERO_EPS,
		**kwargs: Any,
	) -> None:
		"""Build the base integrator, then wrap its XDMF file writer if throttling is requested."""
		super().__init__(*args, **kwargs)

		self.xdmf_file_sol: Any

		if isinstance(stagnation_plateau_relative_error, (int, float)):
			if stagnation_plateau_relative_error <= 0:
				raise ValueError(
					f"stagnation_plateau_relative_error must be strictly positive, got "
					f"{stagnation_plateau_relative_error}."
				)
		else:
			relative_errors: List[Any] = list(stagnation_plateau_relative_error)
			n_subsols = len(self.problem.subsols)
			if len(relative_errors) != n_subsols:
				raise ValueError(
					f"stagnation_plateau_relative_error, given as a per-subsol sequence, must have exactly "
					f"one entry per registered subsol (len(problem.subsols)={n_subsols}); got "
					f"{len(relative_errors)} entries."
				)
			if not all(isinstance(relative_error, (int, float)) for relative_error in relative_errors):
				raise TypeError(
					f"Every per-subsol stagnation_plateau_relative_error entry must be an int or float; "
					f"got {relative_errors}."
				)
			if any(relative_error <= 0 for relative_error in relative_errors):
				raise ValueError(
					f"Every per-subsol stagnation_plateau_relative_error entry must be strictly positive; "
					f"got {relative_errors}."
				)
			stagnation_plateau_relative_error = relative_errors
		self.stagnation_plateau_relative_error = stagnation_plateau_relative_error

		if not self.write_sol:
			return

		if isinstance(write_period, (int, TimeInterval)):
			if isinstance(write_period, int) and write_period <= 1:
				return
			self.xdmf_file_sol = _DecimatedXDMFFile(self.xdmf_file_sol, write_period, self)
			return

		periods: List[Any] = list(write_period)
		n_steps = len(self.problem.steps)
		if len(periods) != n_steps:
			raise ValueError(
				f"write_period, given as a per-step sequence, must have exactly one entry per "
				f"registered load step (len(problem.steps)={n_steps}); got {len(periods)} entries."
			)
		if not all(isinstance(period, (int, TimeInterval)) for period in periods):
			raise TypeError(f"Every per-step write_period entry must be an int or a TimeInterval; got {periods}.")
		if any(isinstance(period, int) and period < 1 for period in periods):
			raise ValueError(f"Every per-step integer write_period entry must be a positive integer; got {periods}.")
		if any(isinstance(period, TimeInterval) or period > 1 for period in periods):
			self.xdmf_file_sol = _DecimatedXDMFFile(self.xdmf_file_sol, periods, self)

	def _step_is_stagnant(self) -> bool:
		r"""True if every monitored subsol (``sol_tol is not None``) is stagnant (:func:`is_subsol_stagnant`).

		Compares ``subsol.func`` to ``subsol.func_old``; MPI-reduced (``MIN``) like the other substep decisions.

		Returns:
		    True if the step has plateaued.
		"""
		local_stagnant = 1
		for k_subsol, subsol in enumerate(self.problem.subsols):
			sol_tol = self.solver.sol_tol[k_subsol]
			if sol_tol is None:
				continue
			min_relative_error = (
				self.stagnation_plateau_relative_error
				if isinstance(self.stagnation_plateau_relative_error, (int, float))
				else self.stagnation_plateau_relative_error[k_subsol]
			)
			delta_norm = (subsol.func.vector() - subsol.func_old.vector()).norm("l2")
			scale_norm = max(subsol.func.vector().norm("l2"), subsol.func_old.vector().norm("l2"))
			if not is_subsol_stagnant(delta_norm, scale_norm, min_relative_error):
				local_stagnant = 0
				break
		global_stagnant = MPI.COMM_WORLD.allreduce(local_stagnant, op=MPI.MIN)
		return bool(global_stagnant)

	def integrate(self) -> bool:
		r"""Base time loop, plus the plateau exit and the forced writes of the module docstring.

		Full copy of ``dolfin_mech.core.timeintegrator.TimeIntegrator.integrate`` (no hook available); added lines are
		marked ``-- new --``. Keep in sync with ``dolfin_mech``.

		Returns:
		    True if every step completed (at :math:`t_{fin}` or by plateau exit); False if :math:`dt < dt_{min}`
		    (the last converged state is still written).
		"""
		k_t_tot = 0
		n_iter_tot = 0
		self.printer.inc()
		for k_step in range(1, len(self.problem.steps) + 1):
			self.printer.print_var("k_step", k_step, -1)

			self.step = self.problem.steps[k_step - 1]
			# -- new: this step's own optional plateau-exit floor; None means "feature off". --
			min_simu_seconds = getattr(self.step, "min_simu_seconds", None)

			t = self.step.t_ini
			dt = self.step.dt_ini

			self.problem.set_variational_formulation(k_step=k_step - 1)

			self.solver.constraints = []
			self.solver.constraints += self.problem.constraints
			self.solver.constraints += self.step.constraints

			k_t = 0
			self.printer.inc()
			while True:
				k_t += 1
				k_t_tot += 1
				self.printer.print_var("k_t", k_t, -1)

				if t + dt > self.step.t_fin:
					dt = self.step.t_fin - t
				self.printer.print_var("dt", dt)

				t += dt
				self.printer.print_var("t", t)

				t_step = (t - self.step.t_ini) / (self.step.t_fin - self.step.t_ini)
				self.printer.print_var("t_step", t_step)

				for operator in self.step.operators:
					operator.set_value_at_t_step(t_step)
					operator.set_dt(dt)

				for constraint in self.step.constraints:
					constraint.set_value_at_t_step(t_step)

				for inelastic_behavior in self.problem.inelastic_behaviors_internal:
					inelastic_behavior.update_internal_variables_at_t(t)

				self.problem.sol_old_func.vector()[:] = self.problem.sol_func.vector()[:]
				if len(self.problem.subsols) > 1:
					dolfin.assign(self.problem.get_subsols_func_old_lst(), self.problem.sol_old_func)
				solver_success, n_iter = self.solver.solve(k_step, k_t, dt, t)

				local_success = 1 if solver_success else 0
				global_success = MPI.COMM_WORLD.allreduce(local_success, op=MPI.MIN)
				solver_success = bool(global_success)

				# Synchronize n_iter to prevent dt divergence across ranks
				n_iter = MPI.COMM_WORLD.allreduce(n_iter, op=MPI.MAX)

				self.table_printer.write_line([k_step, k_t, dt, t, t_step, n_iter, solver_success])

				if solver_success:
					n_iter_tot += n_iter

					self.problem.update_fois()

					local_end = 1 if dolfin.near(t, self.step.t_fin, eps=_STEP_END_ABS_TOL) else 0
					global_end = MPI.COMM_WORLD.allreduce(local_end, op=MPI.MAX)

					# -- new: only even consider a plateau exit once min_simu_seconds have
					# actually elapsed for this step, and only if it did not already reach its
					# own natural end this same substep. --
					global_stagnant = False
					if not global_end and min_simu_seconds is not None:
						if (t - self.step.t_ini) >= min_simu_seconds:
							global_stagnant = self._step_is_stagnant()
					step_is_ending = bool(global_end or global_stagnant)  # -- new --

					if self.write_sol:
						# -- new: force through the write-throttling proxy (if any) whenever this
						# substep ends the step, for either reason. Natural completion already
						# matches _DecimatedXDMFFile's own t==t_fin check unassisted; force=True is
						# what saves a plateau exit's own final frame (t != t_fin) from being
						# silently decimated away. --
						if isinstance(self.xdmf_file_sol, _DecimatedXDMFFile):
							self.xdmf_file_sol.write(t, force=step_is_ending)
						else:
							self.xdmf_file_sol.write(t)

						# write_vtus/write_xmls not covered with test. Inherited but never used here.
						if self.write_vtus:  # pragma: no cover
							write_VTU_file(
								filebasename=self.write_sol_filebasename,
								function=self.problem.displacement_subsol.subfunc,
								time=k_t_tot,
								preserve_connectivity=self.write_vtus_with_preserved_connectivity,
							)

						if self.write_xmls:  # pragma: no cover
							_ = (
								dolfin.File(self.write_sol_filebasename + "_" + str(k_t_tot).zfill(3) + ".xml")
								<< self.problem.displacement_subsol.subfunc
							)

					if self.write_qois:
						self.problem.update_qois(dt, k_step)
						self.qoi_printer.write_line([t] + [qoi.value for qoi in self.problem.qois])

					if step_is_ending:
						if global_stagnant and not global_end:  # -- new --
							self.printer.print_str(
								f"Step plateaued after {t - self.step.t_ini:.6g}s of simulated time "
								f"(>= min_simu_seconds={min_simu_seconds:.6g}) -- exiting step early."
							)
						self.success = True
						break
					else:
						if n_iter <= self.n_iter_for_accel:
							dt *= self.accel_coeff
							if dt > self.step.dt_max:
								dt = self.step.dt_max
						elif n_iter >= self.n_iter_for_decel:
							dt /= self.decel_coeff
							if dt < self.step.dt_min:
								dt = self.step.dt_min
				else:
					self.problem.sol_func.vector()[:] = self.problem.sol_old_func.vector()[:]
					if len(self.problem.subsols) > 1:
						dolfin.assign(self.problem.get_subsols_func_lst(), self.problem.sol_func)

					for inelastic_behavior in self.problem.inelastic_behaviors_internal:
						inelastic_behavior.restore_old_value()

					for constraint in self.step.constraints:
						constraint.restore_old_value()

					k_t -= 1
					k_t_tot -= 1
					t -= dt
					dt /= self.decel_coeff

					local_fail = 1 if (dt < self.step.dt_min) else 0
					global_fail = MPI.COMM_WORLD.allreduce(local_fail, op=MPI.MAX)

					if global_fail:
						self.printer.print_str("Warning! Time integrator failed to move forward!")
						if self.write_sol and isinstance(self.xdmf_file_sol, _DecimatedXDMFFile):
							self.xdmf_file_sol.write(t, force=True)
						self.success = False
						break

			self.printer.dec()

			if not (self.success):
				break

		self.printer.dec()

		return self.success
