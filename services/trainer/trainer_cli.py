#!/usr/bin/env python3
"""Backwards-compatible CLI entrypoint for Haruspex Trainer."""

import sys

from haruspex_trainer.cli import main

if __name__ == "__main__":
    sys.exit(main())
