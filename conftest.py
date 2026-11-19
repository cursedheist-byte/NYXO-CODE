"""Project-wide pytest configuration.

The test suite imports the project's own packages (``src.*``), so the
project root has to be importable no matter which directory pytest was
started from. Without this file the suite only passes when it is invoked
from the project root.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
