"""Gaussian scaling experiment: python scripts/01_gaussian_scaling.py [--smoke] [--seed 0 1]."""

import sys

from fraudmon.experiments.gaussian_scaling import main

if __name__ == "__main__":
    sys.exit(main())
