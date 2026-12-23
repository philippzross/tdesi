"""Enable `python -m tdesi ...` execution."""

from __future__ import annotations

import sys

from tdesi.cli import main

if __name__ == "__main__":
    sys.exit(main())
