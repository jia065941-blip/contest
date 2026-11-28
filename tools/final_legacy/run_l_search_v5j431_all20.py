#!/usr/bin/env python3
"""Run the J4.3.1 boundary lifecycle and debt-replacement all-20 protocol."""

from __future__ import annotations

import sys

from run_l_search_v5j3_all20 import main


if __name__ == "__main__":
    if "--variant" not in sys.argv:
        sys.argv.extend(["--variant", "j431"])
    raise SystemExit(main())
