"""`python -m armorbreak` → 等价于 `armorbreak` CLI。"""
from __future__ import annotations

import sys

from armorbreak.cli import main

if __name__ == "__main__":
    sys.exit(main())
