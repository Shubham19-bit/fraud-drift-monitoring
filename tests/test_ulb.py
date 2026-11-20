"""ULB loader tests on a tiny synthetic file shaped like creditcard.csv (never used for results)."""

import numpy as np
import pandas as pd
import pytest

from fraudmon.data import baf, ulb


def _fake_csv(tmp_path, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    cols = {f"V{i}": rng.normal(size=n) for i in range(1, 29)}
    df = pd.DataFrame(
        {
            "Time": np.sort(rng.uniform(0, 172_792, n)),
            **cols,
            "Amount": rng.exponential(60, n),
            "Class": (rng.random(n) < 0.02).astype(int),
        }
    )
    df.to_csv(tmp_path / ulb.ULB_FILENAME, index=False)
    return df


def test_load_ulb_renames_drops_time_and_makes_eight_blocks(tmp_path):
    raw = _fake_csv(tmp_path)
    df = ulb.load_ulb(raw_dir=tmp_path)
    assert baf.TARGET in df.columns and "Class" not in df.columns and "Time" not in df.columns
    assert sorted(df[baf.MONTH].unique()) == list(range(8))
    assert df[baf.TARGET].sum() == raw["Class"].sum()
    assert len(df) == len(raw)
    blocks = df[baf.MONTH].to_numpy()
    assert np.all(np.diff(blocks) >= 0)  # rows stay in time order, so blocks are contiguous
    assert np.bincount(blocks).max() - np.bincount(blocks).min() <= 1  # equal-count blocks


def test_ulb_frame_works_with_baf_splits_and_preprocessor(tmp_path):
    _fake_csv(tmp_path)
    df = ulb.load_ulb(raw_dir=tmp_path)
    train, val, test = baf.split_by_month(df)
    assert set(train[baf.MONTH]) == {0, 1, 2, 3, 4}
    assert set(val[baf.MONTH]) == {5} and set(test[baf.MONTH]) == {6, 7}
    pre = baf.BAFPreprocessor().fit(train)
    X, names = pre.monitoring_matrix(val)
    assert X.shape == (len(val), 29) and "Amount" in names and baf.TARGET not in names
    assert pre.transform_tree(val).shape[1] == 29 and pre.transform_linear(val).shape[1] == 29


def test_describe_ulb_counts_add_up(tmp_path):
    _fake_csv(tmp_path)
    card = ulb.describe_ulb(ulb.load_ulb(raw_dir=tmp_path))
    assert sum(b["rows"] for b in card["blocks"].values()) == card["rows"]
    assert sum(b["frauds"] for b in card["blocks"].values()) == card["frauds"]
    assert card["nan_cells"] == 0


def test_missing_file_message_names_the_download_script(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_ulb"):
        ulb.load_ulb(raw_dir=tmp_path)


def test_wrong_columns_rejected(tmp_path):
    pd.DataFrame({"Time": [0, 1], "Class": [0, 1]}).to_csv(tmp_path / ulb.ULB_FILENAME, index=False)
    with pytest.raises(ValueError, match="expected columns"):
        ulb.load_ulb(raw_dir=tmp_path)
