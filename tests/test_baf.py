import json

import numpy as np
import pandas as pd
import pytest

from fraudmon.data import baf
from fraudmon.data.fake_baf import make_fake_baf, write_fake_baf
from fraudmon.experiments import check_data


def test_variant_filenames():
    assert baf.variant_filename("Base") == "Base.csv"
    assert baf.variant_filename("III") == "Variant III.csv"
    with pytest.raises(ValueError):
        baf.variant_filename("VI")


def test_load_baf_caches_parquet_and_sets_categories(tmp_path):
    raw = write_fake_baf(tmp_path / "raw", n=3000)
    cache = tmp_path / "cache"
    df = baf.load_baf("Base", raw_dir=raw, cache_dir=cache)
    assert list(cache.glob("baf_Base_*.parquet"))
    assert isinstance(df["payment_type"].dtype, pd.CategoricalDtype)
    again = baf.load_baf("Base", raw_dir=raw, cache_dir=cache)
    pd.testing.assert_frame_equal(df, again)


def test_load_baf_missing_file_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_baf"):
        baf.load_baf("Base", raw_dir=tmp_path, cache_dir=tmp_path)


def test_split_by_month_is_disjoint_and_complete():
    df = make_fake_baf(5000)
    train, val, test = baf.split_by_month(df)
    assert set(train["month"]) == {0, 1, 2, 3, 4}
    assert set(val["month"]) == {5}
    assert set(test["month"]) == {6, 7}
    assert len(train) + len(val) + len(test) == len(df)


def test_preprocessor_sentinels_categories_and_shapes():
    df = make_fake_baf(8000)
    train, val, test = baf.split_by_month(df)
    pre = baf.BAFPreprocessor().fit(train)
    tree = pre.transform_tree(test)
    assert not (tree["bank_months_count"] == -1).any()
    assert tree["bank_months_count_missing"].sum() == (test["bank_months_count"] == -1).sum()
    assert baf.TARGET not in tree.columns and "month" not in tree.columns
    assert tree["device_os"].cat.categories.tolist() == pre.categories_["device_os"]

    lin = pre.transform_linear(test)
    assert list(lin.columns) == pre.linear_columns_
    assert not lin.isna().any().any()
    # standardized on train: train columns have mean ~0
    lin_train = pre.transform_linear(train)
    assert np.allclose(lin_train[["credit_risk_score"]].mean(), 0, atol=1e-6)

    mon, names = pre.monitoring_matrix(test)
    assert mon.shape == (len(test), len(names))
    assert (mon[:, names.index("bank_months_count")] == -1).any()  # sentinel kept for monitors


def test_unseen_category_becomes_nan_not_error():
    df = make_fake_baf(4000)
    train, _, test = baf.split_by_month(df)
    pre = baf.BAFPreprocessor().fit(train)
    test = test.copy()
    test["device_os"] = test["device_os"].astype(object)
    test.loc[test.index[0], "device_os"] = "never_seen"
    assert pre.transform_tree(test)["device_os"].isna().iloc[0]
    assert pre.transform_linear(test).iloc[0].filter(like="device_os_").sum() == 0.0


def test_age_group():
    df = pd.DataFrame({"customer_age": [20, 49, 50, 80]})
    assert baf.age_group(df).tolist() == [0, 0, 1, 1]


def test_check_data_writes_card(tmp_path):
    raw = write_fake_baf(tmp_path / "raw", variants=("Base", "I"), n=4000)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"name: check_data\nraw_dir: '{raw.as_posix()}'\nvariants: [Base, I]\n")
    # bypass the parquet cache location (data/processed) by monkeypatching via out_dir only
    out = check_data.run(cfg, out_dir=tmp_path / "out")
    card = json.loads((out / "data_card.json").read_text())
    base = card["variants"]["Base"]
    assert base["rows"] == 4000 and base["months"] == list(range(8))
    assert "bank_months_count" in base["share_equal_minus_one"]
    assert card["splits"]["test_months"] == [6, 7]
