"""NYXO Repository Training Studio backend package.

Importing :mod:`app` loads the studio configuration first so the NYXO-CODE
project root is on ``sys.path`` before any ``src.*`` module is imported.
"""

from .config import get_settings

__all__ = ["get_settings"]