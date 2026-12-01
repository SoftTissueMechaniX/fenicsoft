r"""Bounded parameters of an identification and their map to the unit box.

Each parameter :math:`p_i \in [a_i, b_i]` is optimised through a scaled variable :math:`\hat p_i \in [0, 1]`:

.. math::
	\text{linear:}\quad \hat p_i = \frac{p_i - a_i}{b_i - a_i}, \qquad
	\text{log:}\quad \hat p_i = \frac{\ln p_i - \ln a_i}{\ln b_i - \ln a_i} \quad (0 < a_i),

so the optimiser sees variables of the same scale whatever their units and magnitudes (e.g. :math:`E \sim 10^4`
Pa next to :math:`\nu`, or a permeability :math:`k \sim 10^{-13}` m²/(Pa.s)). The user always gives and reads SI
(physical) values: the scaling is internal to the optimiser.

Use the log map when the bounds span decades (:math:`b/a \gtrsim 10`): a step of :math:`\hat p` is then a constant
**ratio** of :math:`p`, so :math:`[10^{-15}, 10^{-12}]` gives each decade a third of the box (linear map: the lowest
decade fits in 0.1 % of it, out of reach of an ``initial_step = 0.1``).
"""

import math
from dataclasses import dataclass
from typing import Dict, Mapping, Sequence, Union

import numpy
from numpy.typing import NDArray

#: Array of floats.
FloatArray = NDArray[numpy.float64]


@dataclass(frozen=True)
class BoundedParameter:
	r"""Parameter :math:`p \in [a, b]` with an initial guess :math:`p_0`, in physical (SI) units.

	Attributes:
	    name: Name (key of the parameter dictionaries and column of the evaluation log).
	    initial: Initial guess :math:`p_0 \in [a, b]`.
	    lower: Lower bound :math:`a` (:math:`> 0` if ``log_scale``).
	    upper: Upper bound :math:`b > a`.
	    log_scale: Optimise :math:`\ln p` (module docstring): for bounds spanning decades, e.g. a permeability.
	"""

	name: str
	initial: float
	lower: float
	upper: float
	log_scale: bool = False

	def __post_init__(self) -> None:
		r"""Check :math:`a < b`, :math:`a \le p_0 \le b` and, for ``log_scale``, :math:`a > 0`.

		Raises:
		    ValueError: Empty name, :math:`a \ge b`, :math:`p_0 \notin [a, b]`, or :math:`a \le 0` with ``log_scale``.
		"""
		if not self.name:
			raise ValueError("A parameter needs a name.")
		if not self.lower < self.upper:
			raise ValueError(f"{self.name}: lower bound {self.lower} must be < upper bound {self.upper}.")
		if not self.lower <= self.initial <= self.upper:
			raise ValueError(f"{self.name}: initial value {self.initial} outside [{self.lower}, {self.upper}].")
		if self.log_scale and self.lower <= 0.0:
			raise ValueError(f"{self.name}: log_scale needs a lower bound > 0, got {self.lower}.")

	def to_unit(self, value: float) -> float:
		r"""Scaled value :math:`\hat p = (p - a)/(b - a)`, or :math:`\ln(p/a)/\ln(b/a)` if ``log_scale``.

		Args:
		    value: :math:`p` (:math:`> 0` if ``log_scale``).

		Returns:
		    :math:`\hat p` (in :math:`[0, 1]` if :math:`p \in [a, b]`).
		"""
		if self.log_scale:
			return math.log(value / self.lower) / math.log(self.upper / self.lower)
		return (value - self.lower) / (self.upper - self.lower)

	def from_unit(self, unit_value: float) -> float:
		r"""Physical value, :math:`\hat p` clipped to :math:`[0, 1]`.

		.. math::
			\text{linear:}\ p = (1 - \hat p)\,a + \hat p\,b, \qquad \text{log:}\ p = a^{1 - \hat p}\, b^{\hat p}.

		Both forms return the bounds exactly at :math:`\hat p \in \{0, 1\}`.

		Args:
		    unit_value: :math:`\hat p`.

		Returns:
		    :math:`p \in [a, b]`.
		"""
		unit_value = min(max(unit_value, 0.0), 1.0)
		if self.log_scale:
			return self.lower ** (1.0 - unit_value) * self.upper**unit_value
		return (1.0 - unit_value) * self.lower + unit_value * self.upper


def check_unique_names(parameters: Sequence[BoundedParameter]) -> None:
	"""Check that the parameter names are unique and that there is at least one parameter.

	Args:
	    parameters: Parameters.

	Raises:
	    ValueError: No parameter, or a repeated name.
	"""
	names = [parameter.name for parameter in parameters]
	if not names:
		raise ValueError("At least one parameter is needed.")
	if len(set(names)) != len(names):
		raise ValueError(f"Parameter names must be unique, got {names}.")


def to_unit_vector(parameters: Sequence[BoundedParameter], values: Mapping[str, float]) -> FloatArray:
	r"""Scaled vector :math:`(\hat p_i)_i`, in the order of ``parameters``.

	Args:
	    parameters: Parameters.
	    values: Physical values by name.

	Returns:
	    :math:`(\hat p_i)_i`.
	"""
	return numpy.array([parameter.to_unit(values[parameter.name]) for parameter in parameters], dtype=numpy.float64)


def from_unit_vector(
	parameters: Sequence[BoundedParameter], unit_values: Union[Sequence[float], FloatArray]
) -> Dict[str, float]:
	r"""Physical values by name from the scaled vector :math:`(\hat p_i)_i`.

	Args:
	    parameters: Parameters.
	    unit_values: :math:`(\hat p_i)_i`, in the order of ``parameters``.

	Returns:
	    :math:`\{p_i\}` by name.

	Raises:
	    ValueError: ``unit_values`` and ``parameters`` sizes differ.
	"""
	if len(unit_values) != len(parameters):
		raise ValueError(f"Expected {len(parameters)} values, got {len(unit_values)}.")
	return {parameter.name: parameter.from_unit(float(u)) for parameter, u in zip(parameters, unit_values)}


def initial_values(parameters: Sequence[BoundedParameter]) -> Dict[str, float]:
	r"""Initial guesses :math:`\{p_{0,i}\}` by name.

	Args:
	    parameters: Parameters.

	Returns:
	    :math:`\{p_{0,i}\}`.
	"""
	return {parameter.name: parameter.initial for parameter in parameters}
