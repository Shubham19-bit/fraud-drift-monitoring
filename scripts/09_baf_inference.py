"""Seed-level inference on saved results (no experiment is re-run).

    python scripts/09_baf_inference.py [--seed 0] [--config configs/baf_inference.yaml]

Writes paired detector comparisons, Monte-Carlo error, n* intervals and cost / fairness
intervals to ``results/baf_inference/``. ``--seed`` only drives the seed-level bootstrap.
"""

import argparse
import sys

from fraudmon.experiments.baf_inference import run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baf_inference.yaml")
    parser.add_argument("--seed", type=int, default=None, help="bootstrap seed (default: config)")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)
    out = run(args.config, seed=args.seed, out_dir=args.out_dir)
    print(f"Results written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
