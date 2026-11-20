"""BAF baseline models: python scripts/02_baf_baseline.py [--smoke] [--seed 0 1]."""

import sys

from fraudmon.experiments.baf_baseline import main

if __name__ == "__main__":
    sys.exit(main())
