"""SHAP stability: python scripts/06_shap_stability.py [--smoke] [--seed 0 1]."""

import sys

from fraudmon.experiments.baf_shap import main

if __name__ == "__main__":
    sys.exit(main())
