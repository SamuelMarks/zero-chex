"""AST-based static typing and anti-reflection linter for zero-chex."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.check_3rdparty_deps import main

__all__ = ["main"]


if __name__ == "__main__":
    main()
