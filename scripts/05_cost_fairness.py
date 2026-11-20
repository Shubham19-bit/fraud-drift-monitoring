"""Cost and fairness policies: python scripts/05_cost_fairness.py [--smoke] [--seed 0 1]."""

import sys

from fraudmon.experiments.baf_cost_fairness import main

if __name__ == "__main__":
    sys.exit(main())
