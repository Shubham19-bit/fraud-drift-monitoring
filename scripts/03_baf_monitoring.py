"""BAF monitoring experiment: python scripts/03_baf_monitoring.py [--smoke] [--seed 0 1]."""

import sys

from fraudmon.experiments.baf_monitoring import main

if __name__ == "__main__":
    sys.exit(main())
