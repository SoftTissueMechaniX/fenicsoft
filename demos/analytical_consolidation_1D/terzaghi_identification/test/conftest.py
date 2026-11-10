"""Put the demo folder on ``sys.path``: the tests import ``terzaghi_inputs``, ``reference``, ``main`` as the scripts do.

Not collected by ``make test`` (``testpaths = ["tests"]``); run
``pytest demos/analytical_consolidation_1D/terzaghi_identification/test``.
"""

import sys
from pathlib import Path

DEMO_DIR = str(Path(__file__).resolve().parents[1])
if DEMO_DIR not in sys.path:
	sys.path.insert(0, DEMO_DIR)
