"""Second dataset (ULB fraud): python scripts/08_second_dataset.py [--smoke] [--seed 0 1].

Runs the BAF monitoring experiment on the ULB data with ``configs/ulb_monitoring.yaml``
(PLAN.md Phase 9). Needs ``data/raw/creditcard.csv`` (python scripts/download_ulb.py).
"""

import sys

from fraudmon.experiments.baf_monitoring import run
from fraudmon.runtime import cli

if __name__ == "__main__":
    sys.exit(
        cli(
            run,
            description="Monitoring experiment on the ULB credit-card data (PLAN.md Phase 9)",
            default_config="configs/ulb_monitoring.yaml",
        )
    )
