r"""Bounded parameters of an identification and their map to the unit box.

Each parameter :math:`p_i \in [a_i, b_i]` is optimised through the scaled variable

.. math::
	\hat p_i = \frac{p_i - a_i}{b_i - a_i} \in [0, 1],

so the optimiser sees variables of the same scale whatever their units (e.g. :math:`E` in Pa next to :math:`\nu`).
"""

from dataclasses import dataclass
from typing import Dict, Mapping, Sequence, Union

import numpy
from numpy.typing import NDArray

#: Array of floats.
FloatArray = NDArray[numpy.float64]


@dataclass(frozen=True)
class BoundedParameter:
	r"""Parameter :math:`p \in [a, b]` with an initial guess :math:`p_0`.

	Attributes:
	    name: Name (key of the parameter dictionaries and column of the evaluation log).
	    initial: Initial guess :math:`p_0 \in [a, b]`.
	    lower: Lower bound :math:`a`.
	    upper: Upper bound :math:`b > a`.
	"""

	name: str
	initial: float
	lower: float
	upper: float

	def __post_init__(self) -> None:
		r"""Check :math:`a < b` and :math:`a \le p_0 \le b`.

		Raises:
		    ValueError: Empty name, :math:`a \ge b`, or :math:`p_0 \notin [a, b]`.
		"""
		if not self.name:
			raise ValueError("A parameter needs a name.")
		if not self.lower < self.upper:
			raise ValueError(f"{self.name}: lower bound {self.lower} must be < upper bound {self.upper}.")
		if not self.lower <= self.initial <= self.upper:
			raise ValueError(f"{self.name}: initial value {self.initial} outside [{self.lower}, {self.upper}].")

	def to_unit(self, value: float) -> float:
		r"""Scaled value :math:`\hat p = (p - a)/(b - a)`.

		Args:
		    value: :math:`p`.

		Returns:
		    :math:`\hat p` (in :math:`[0, 1]` if :math:`p \in [a, b]`).
		"""
		return (value - self.lower) / (self.upper - self.lower)

	def from_unit(self, unit_value: float) -> float:
		r"""Physical value :math:`p = (1 - \hat p)\,a + \hat p\,b`, :math:`\hat p` clipped to :math:`[0, 1]`.

		This form returns the bounds exactly at :math:`\hat p \in \{0, 1\}`.

		Args:
		    unit_value: :math:`\hat p`.

		Returns:
		    :math:`p \in [a, b]`.
		"""
		unit_value = min(max(unit_value, 0.0), 1.0)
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
