"""Describe the ULB data and write results/ulb_data_card.json: python scripts/check_ulb.py."""

import json
import sys

from fraudmon.data.ulb import describe_ulb, load_ulb
from fraudmon.runtime import results_root


def main() -> int:
    card = describe_ulb(load_ulb())
    path = results_root() / "ulb_data_card.json"
    path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    print(f"rows={card['rows']} frauds={card['frauds']} rate={card['fraud_rate_overall']:.5f}")
    for block, d in card["blocks"].items():
        print(f"block {block}: rows={d['rows']} frauds={d['frauds']}")
    print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
