"""Cascade cost: python scripts/07_cascade_cost.py [--smoke] [--seed 0 1]."""

import sys

from fraudmon.experiments.baf_cascade import main

if __name__ == "__main__":
    sys.exit(main())
