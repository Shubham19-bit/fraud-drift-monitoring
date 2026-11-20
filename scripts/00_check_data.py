"""Describe BAF variants: python scripts/00_check_data.py [--smoke]."""

import sys

from fraudmon.experiments.check_data import main

if __name__ == "__main__":
    sys.exit(main())
