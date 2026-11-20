"""Shared run infrastructure: configs, result folders, checkpointing, progress and CLI.

Every experiment lives in ``fraudmon.experiments.<name>`` and exposes one public function::

    run(config_path, *, smoke=False, seeds=None, resume=True, out_dir=None) -> Path

Scripts in ``scripts/`` are thin wrappers that call :func:`cli`; notebooks import and call the
same function. Results always go under ``results/`` (``results/smoke/`` for smoke runs).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from tqdm.auto import tqdm

from fraudmon.seeding import DEFAULT_SEEDS

CONFIG_FILENAME = "config.resolved.yaml"
CHECKPOINT_FILENAME = "checkpoint.jsonl"
RUN_INFO_FILENAME = "run_info.json"


def repo_root() -> Path:
    """Directory containing ``pyproject.toml`` (falls back to the working directory)."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


def results_root(smoke: bool = False) -> Path:
    """``results/`` (or ``results/smoke/`` for smoke runs)."""
    root = repo_root() / "results"
    return root / "smoke" if smoke else root


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base`` (override wins; lists replace)."""
    merged = deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_config(
    path: str | Path,
    *,
    smoke: bool = False,
    seeds: Sequence[int] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load a YAML experiment config.

    A top-level ``smoke:`` block holds the small-run settings. It is deep-merged over the base
    settings when ``smoke=True`` and dropped otherwise. ``seeds`` and ``overrides`` (applied
    last) come from the caller. The result records ``smoke_mode`` and a ``seeds`` list.
    """
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config {path} must be a YAML mapping")
    smoke_block = raw.pop("smoke", None) or {}
    cfg = deep_merge(raw, smoke_block) if smoke else raw
    if overrides:
        cfg = deep_merge(cfg, overrides)
    if seeds is not None:
        cfg["seeds"] = [int(s) for s in seeds]
    cfg.setdefault("seeds", list(DEFAULT_SEEDS))
    cfg["smoke_mode"] = bool(smoke)
    return cfg


def make_key(**parts: Any) -> str:
    """Stable checkpoint key from named parts, e.g. ``make_key(seed=0, pi=0.01)``."""
    return "|".join(f"{k}={parts[k]}" for k in sorted(parts))


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Not JSON serializable: {type(obj).__name__}")


def _canonical(cfg: Mapping[str, Any], ignore: tuple[str, ...] = ()) -> str:
    kept = {k: v for k, v in cfg.items() if k not in ignore}
    return json.dumps(kept, sort_keys=True, default=_json_default)


class Run:
    """One experiment run: output folder, resolved config, resumable checkpoint, progress.

    Results of finished cells are appended to ``checkpoint.jsonl`` as they complete, so an
    interrupted run (closed notebook, crash) resumes without redoing finished cells. Resuming
    with a *different* config raises, so results from different settings are never mixed; only
    the ``seeds`` list may change (finished seeds are kept, new seeds are added).
    """

    def __init__(
        self,
        name: str,
        config: Mapping[str, Any],
        *,
        out_dir: str | Path | None = None,
        resume: bool = True,
    ) -> None:
        self.name = name
        self.config = dict(config)
        self.smoke = bool(self.config.get("smoke_mode", False))
        self.out_dir = Path(out_dir) if out_dir else results_root(self.smoke) / name
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._started = time.time()
        self._done: dict[str, Any] = {}

        cfg_path = self.out_dir / CONFIG_FILENAME
        ckpt_path = self.checkpoint_path
        if not resume and ckpt_path.exists():
            ckpt_path.unlink()
        if ckpt_path.exists() and cfg_path.exists():
            with cfg_path.open(encoding="utf-8") as fh:
                previous = yaml.safe_load(fh)
            # Cells are keyed by seed, so the seed list may grow or shrink between resumes.
            if _canonical(previous, ("seeds",)) != _canonical(self.config, ("seeds",)):
                raise ValueError(
                    f"Config differs from the one used for the checkpoint in {self.out_dir}. "
                    "Re-run with resume=False (--fresh) or use a different out_dir."
                )
        with cfg_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(json.loads(_canonical(self.config)), fh, sort_keys=True)
        self._load_checkpoint()

    @property
    def checkpoint_path(self) -> Path:
        return self.out_dir / CHECKPOINT_FILENAME

    def path(self, filename: str) -> Path:
        """Path of an output file inside this run's folder."""
        return self.out_dir / filename

    def _load_checkpoint(self) -> None:
        if not self.checkpoint_path.exists():
            return
        with self.checkpoint_path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # truncated last line from an interrupted write
                self._done[rec["key"]] = rec["value"]

    def is_done(self, key: str) -> bool:
        return key in self._done

    def get(self, key: str) -> Any:
        return self._done[key]

    def save(self, key: str, value: Any) -> None:
        """Record a finished cell (JSON-serializable ``value``) and flush to disk."""
        line = json.dumps({"key": key, "value": value}, default=_json_default)
        with self.checkpoint_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
        self._done[key] = json.loads(line)["value"]

    def items(self) -> list[tuple[str, Any]]:
        """All recorded ``(key, value)`` pairs (finished cells, in checkpoint order)."""
        return list(self._done.items())

    def values(self) -> list[Any]:
        """All recorded cell values (finished cells, in checkpoint order)."""
        return list(self._done.values())

    def cells(self, keys: Iterable[str], desc: str | None = None) -> Iterator[str]:
        """Yield the not-yet-finished keys with a progress bar that counts finished ones."""
        keys = list(keys)
        pending = [k for k in keys if k not in self._done]
        bar = tqdm(
            pending,
            total=len(keys),
            initial=len(keys) - len(pending),
            desc=desc or self.name,
            leave=True,
        )
        yield from bar

    def finish(self, status: str = "complete") -> Path:
        """Write ``run_info.json`` (status, duration, environment) and return its path."""
        info = {
            "name": self.name,
            "status": status,
            "smoke_mode": self.smoke,
            "seconds": round(time.time() - self._started, 3),
            "cells_recorded": len(self._done),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
        }
        path = self.path(RUN_INFO_FILENAME)
        path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        return path


RunFn = Callable[..., Path]


def _resolve_config(config_path: str | Path) -> Path:
    path = Path(config_path)
    return path if path.exists() else repo_root() / config_path


def merge_checkpoints(target_dir: str | Path, source_dirs: Iterable[str | Path]) -> int:
    """Append finished cells of ``source_dirs`` to ``target_dir``'s checkpoint; returns the count.

    Cells are keyed, so a key already present in the target is skipped (first writer wins).
    Truncated lines from an interrupted run are ignored.
    """
    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    ckpt = target / CHECKPOINT_FILENAME
    seen: set[str] = set()
    if ckpt.exists():
        for line in ckpt.read_text(encoding="utf-8").splitlines():
            try:
                seen.add(json.loads(line)["key"])
            except (json.JSONDecodeError, KeyError):
                continue
    added = 0
    with ckpt.open("a", encoding="utf-8") as out:
        for src in source_dirs:
            src_ckpt = Path(src) / CHECKPOINT_FILENAME
            if not src_ckpt.exists():
                continue
            for line in src_ckpt.read_text(encoding="utf-8").splitlines():
                try:
                    key = json.loads(line)["key"]
                except (json.JSONDecodeError, KeyError):
                    continue
                if key not in seen:
                    seen.add(key)
                    out.write(line + "\n")
                    added += 1
    return added


def _worker(run_fn: RunFn, config_path: str, smoke: bool, seed: int, out_dir: str) -> str:
    """Run one seed in its own folder (module-level so it can be pickled on Windows)."""
    return str(run_fn(config_path, smoke=smoke, seeds=[seed], resume=True, out_dir=out_dir))


def run_parallel(
    run_fn: RunFn,
    config_path: str | Path,
    *,
    seeds: Sequence[int] | None = None,
    workers: int = 4,
    smoke: bool = False,
    resume: bool = True,
    out_dir: str | Path | None = None,
    executor: str = "process",
) -> Path:
    """Run each seed in its own process, merge the checkpoints, and summarise once.

    Seeds are independent cells, so this gives the same results as a sequential run. Every worker
    writes to ``<out_dir>/_workers/seed_<s>/`` (resumable); afterwards the finished cells are
    merged into ``<out_dir>/checkpoint.jsonl`` and ``run_fn`` is called once on the merged folder,
    which recomputes nothing and writes the summary tables and figures. Do not point two parallel
    runs (or a parallel and a sequential run) at the same ``out_dir`` at the same time.

    Thread-count variables are pinned to 1 so BLAS/OpenMP libraries do not oversubscribe the CPU.
    Timing experiments must not be run in parallel.
    """
    if not resume:
        raise ValueError("parallel runs always resume; delete the output folder to start fresh")
    path = _resolve_config(config_path)
    cfg = load_config(path, smoke=smoke, seeds=seeds)
    main_dir = Path(out_dir) if out_dir else results_root(smoke) / cfg["name"]
    todo = list(cfg["seeds"])
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"

    pool: Executor = (
        ProcessPoolExecutor(max_workers=workers)
        if executor == "process"
        else ThreadPoolExecutor(max_workers=workers)
    )
    worker_dirs = [main_dir / "_workers" / f"seed_{s}" for s in todo]
    with pool:
        futures = [
            pool.submit(_worker, run_fn, str(path), smoke, s, str(d))
            for s, d in zip(todo, worker_dirs, strict=True)
        ]
        for fut in futures:
            fut.result()  # re-raises a worker's exception
    merge_checkpoints(main_dir, worker_dirs)
    return run_fn(str(path), smoke=smoke, seeds=todo, resume=True, out_dir=str(main_dir))


def build_parser(description: str, default_config: str) -> argparse.ArgumentParser:
    """Argument parser shared by every script in ``scripts/``."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=default_config, help="YAML config path")
    parser.add_argument(
        "--seed",
        type=int,
        nargs="+",
        default=None,
        help=f"seed list (default: config seeds, else {list(DEFAULT_SEEDS)})",
    )
    parser.add_argument("--smoke", action="store_true", help="use the config's small smoke block")
    parser.add_argument("--fresh", action="store_true", help="ignore any checkpoint and restart")
    parser.add_argument("--out-dir", default=None, help="override the output folder")
    parser.add_argument(
        "--workers", type=int, default=1,
        help="run seeds in parallel in this many processes (not for timing experiments)",
    )
    return parser


def cli(
    run_fn: RunFn,
    *,
    description: str,
    default_config: str,
    argv: Sequence[str] | None = None,
) -> int:
    """Command-line wrapper around an experiment's ``run`` function."""
    args = build_parser(description, default_config).parse_args(argv)
    if args.workers > 1:
        out = run_parallel(
            run_fn, args.config, seeds=args.seed, workers=args.workers, smoke=args.smoke,
            resume=not args.fresh, out_dir=args.out_dir,
        )
        print(f"Results written to {out}")
        return 0
    out = run_fn(
        args.config,
        smoke=args.smoke,
        seeds=args.seed,
        resume=not args.fresh,
        out_dir=args.out_dir,
    )
    print(f"Results written to {out}")
    return 0
