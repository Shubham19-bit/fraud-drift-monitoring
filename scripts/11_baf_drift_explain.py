"""Which features drift: python scripts/11_baf_drift_explain.py [--smoke] [--seed 0 1]."""

import sys

from fraudmon.experiments.baf_drift_explain import main

if __name__ == "__main__":
    sys.exit(main())
