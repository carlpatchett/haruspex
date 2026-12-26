#!/usr/bin/env python3
"""Backwards-compatible MotherDuck sync CLI entrypoint."""

import sys

from haruspex_hydrator.motherduck import main

if __name__ == "__main__":
    sys.exit(main())
