"""FWDT weight angle vs real shift: python scripts/12_baf_fwdt_angle.py [--smoke] [--seed 0 1]."""

import sys

from fraudmon.experiments.baf_fwdt_angle import main

if __name__ == "__main__":
    sys.exit(main())
