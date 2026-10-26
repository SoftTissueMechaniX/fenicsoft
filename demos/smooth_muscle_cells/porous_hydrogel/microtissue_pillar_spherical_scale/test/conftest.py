"""Pytest configuration for this demo's provisional (``src``/``test``) scaling test suite.

Inserts the demo's own directory onto ``sys.path`` regardless of the working directory pytest
is invoked from, so ``src.characteristic_scales`` resolves the same way whether these tests are
run via ``pytest test/`` from inside this demo folder or via an absolute path from the repo
root (``pytest demos/.../microtissue_pillar_spherical_scale/test/``). Mirrors how the demo
scripts themselves rely on their own directory being on ``sys.path`` for their flat
``from domain_fields import ...``-style imports.
"""

import sys
from pathlib import Path

_DEMO_DIR = Path(__file__).resolve().parent.parent
if str(_DEMO_DIR) not in sys.path:
	sys.path.insert(0, str(_DEMO_DIR))
