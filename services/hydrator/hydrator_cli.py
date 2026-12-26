#!/usr/bin/env python3
"""Backwards-compatible CLI entrypoint for Haruspex Hydrator."""

import sys

from haruspex_hydrator.cli import main

if __name__ == "__main__":
    sys.exit(main())
