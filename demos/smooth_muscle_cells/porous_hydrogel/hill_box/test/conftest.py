"""Put the project root on ``sys.path``: the tests import the demo as a ``demos`` sub-package.

Not collected by ``make test`` (``testpaths = ["tests"]``); run
``pytest demos/smooth_muscle_cells/porous_hydrogel/hill_box/test``.
"""

import sys
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parents[5])
if PROJECT_ROOT not in sys.path:
	sys.path.insert(0, PROJECT_ROOT)
