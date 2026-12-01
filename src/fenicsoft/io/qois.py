r"""Reading of the QOI file (``.dat``) written by ``dolfin_mech.core.TimeIntegrator`` (``write_qois``).

Format: one header line ``# t name_1 name_2 ...``, then one whitespace-separated row per written time
:math:`(t_k, q_1(t_k), q_2(t_k), \dots)`:

.. code-block:: text

	#           t             tip_deflection     ->  {"t": [0.0, 0.1], "tip_deflection": [0.0, 8.9e-3]}
	           0.0                 0.0
	           0.1           0.008916273553320265
"""

from pathlib import Path
from typing import Dict, Union

import numpy
from numpy.typing import NDArray


def read_qois(dat_path: Union[str, Path]) -> Dict[str, NDArray[numpy.float64]]:
	r"""QOI columns of a ``dolfin_mech`` ``.dat`` file, by name.

	A run still in progress may have written its header only: the result is then empty. Names of the header beyond
	the written columns are dropped.

	Args:
	    dat_path: QOI file.

	Returns:
	    Column name (``t`` first) -> values; ``{}`` if no data row.

	Raises:
	    FileNotFoundError: No file.
	"""
	lines = Path(dat_path).read_text().splitlines()
	names = lines[0].lstrip("#").split() if lines else []
	rows = [line for line in lines[1:] if line.strip() and not line.lstrip().startswith("#")]
	if not rows:
		return {}
	data = numpy.loadtxt(rows, ndmin=2, dtype=numpy.float64)
	return {name: data[:, k] for k, name in enumerate(names[: data.shape[1]])}
