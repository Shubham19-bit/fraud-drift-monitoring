"""Adaptive attacker experiment: python scripts/04_baf_adaptive.py [--smoke] [--seed 0 1]."""

import sys

from fraudmon.experiments.baf_adaptive import main

if __name__ == "__main__":
    sys.exit(main())
