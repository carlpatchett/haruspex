#!/usr/bin/env python3
"""Backwards-compatible CLI entrypoint for Haruspex Walk-Forward Backtester."""

import sys

from haruspex_trainer.backtest_cli import main

if __name__ == "__main__":
    sys.exit(main())
