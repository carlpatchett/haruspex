#!/usr/bin/env python3
"""Backwards-compatible CLI entrypoint for Haruspex Predictor."""

import sys

from haruspex_predictor.cli import main

if __name__ == "__main__":
    sys.exit(main())
