"""Merge extra-seed checkpoints (e.g. from Colab) into the BAF monitoring results.

    python scripts/03b_merge_baf_monitoring.py --seed 0 1 2 3 4 \
        --source results/baf_monitoring_seeds1to4

Appends the finished cells of each ``--source`` folder to
``results/baf_monitoring/checkpoint.jsonl`` (keys already present are skipped, so it is safe to
re-run). It then checks that every (variant, seed, pi, n) cell and every harm row of the requested
seeds exists, and only then calls the monitoring run once to regenerate the tables and figures.
Nothing is recomputed. If cells are missing it stops and lists them.

With ``--from-file <path>`` it copies a checkpoint downloaded from Colab (see the last cells of
notebooks/colab_baf_monitoring_seeds1to4.ipynb) into the first ``--source`` folder instead.

With ``--download-url <Drive share link>`` it first fetches the Colab ``checkpoint.jsonl`` into the
first ``--source`` folder (needs ``pip install gdown``).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from fraudmon.experiments import baf_monitoring
from fraudmon.runtime import (
    CHECKPOINT_FILENAME,
    load_config,
    make_key,
    merge_checkpoints,
    repo_root,
)

DEFAULT_CONFIG = "configs/baf_monitoring.yaml"


def expected_keys(cfg: dict) -> list[str]:
    """Every checkpoint key a complete run of ``cfg`` must contain."""
    keys: list[str] = []
    for variant in cfg["variants"]:
        for seed in cfg["seeds"]:
            keys.append("harm|" + make_key(variant=variant, seed=seed))
            keys += [
                "cell|" + make_key(variant=variant, seed=seed, pi=pi, n=n)
                for pi in cfg["prevalence"]
                for n in cfg["window_sizes"]
            ]
    return keys


def recorded_keys(folder: Path) -> set[str]:
    """Keys in ``folder``'s checkpoint; truncated lines from an interrupted run are ignored."""
    path = folder / CHECKPOINT_FILENAME
    keys: set[str] = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                keys.add(json.loads(line)["key"])
            except (json.JSONDecodeError, KeyError):
                continue
    return keys


def fetch_from_drive(url: str, dest_dir: Path) -> Path:
    """Download a Drive file shared as "anyone with the link" to ``dest_dir/checkpoint.jsonl``."""
    try:
        import gdown
    except ImportError as exc:
        raise SystemExit("--download-url needs gdown: pip install gdown") from exc
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / CHECKPOINT_FILENAME
    if gdown.download(url, str(dest), quiet=False, fuzzy=True) is None:
        raise SystemExit(f"download failed; is the file shared as 'anyone with the link'? {url}")
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--target", default="results/baf_monitoring", help="merged output folder")
    parser.add_argument(
        "--source",
        nargs="+",
        default=["results/baf_monitoring_seeds1to4"],
        help="folders with checkpoint.jsonl (default: %(default)s)",
    )
    parser.add_argument(
        "--download-url",
        default=None,
        help="Drive share link of the Colab checkpoint.jsonl; saved into the first --source folder",
    )
    parser.add_argument(
        "--from-file",
        default=None,
        help="a downloaded checkpoint .jsonl; copied into the first --source folder",
    )
    parser.add_argument("--seed", type=int, nargs="+", default=None, help="default: config")
    args = parser.parse_args(argv)

    root = repo_root()
    config_path = root / args.config
    target = root / args.target
    sources = [root / s for s in args.source]
    cfg = load_config(config_path, seeds=args.seed)

    if args.from_file:
        src_file = Path(args.from_file).expanduser()
        if not src_file.is_file():
            print(f"error: {src_file} not found", file=sys.stderr)
            return 2
        sources[0].mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, sources[0] / CHECKPOINT_FILENAME)
        print("copied", src_file, "->", sources[0] / CHECKPOINT_FILENAME)

    if args.download_url:
        print("downloaded", fetch_from_drive(args.download_url, sources[0]))

    for src in sources:
        if not (src / CHECKPOINT_FILENAME).exists():
            print(f"error: no {CHECKPOINT_FILENAME} in {src}", file=sys.stderr)
            return 2

    added = merge_checkpoints(target, sources)
    print(f"merged {added} new records into {target / CHECKPOINT_FILENAME}")

    have = recorded_keys(target)
    missing = [k for k in expected_keys(cfg) if k not in have]
    total = len(expected_keys(cfg))
    print(f"{total - len(missing)}/{total} expected records present")
    if missing:
        print("missing records (rerun the seed that owns them, then merge again):", file=sys.stderr)
        for key in missing[:20]:
            print("  ", key, file=sys.stderr)
        if len(missing) > 20:
            print(f"  ... and {len(missing) - 20} more", file=sys.stderr)
        return 1

    out = baf_monitoring.run(config_path, seeds=cfg["seeds"], resume=True, out_dir=target)
    print("summary written to", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
