import re

import pytest

from fraudmon.paper_tables import build_all, ms, num, tabular, thousands, write_macros
from fraudmon.runtime import repo_root


def test_num_uses_typeset_minus_and_rounds():
    assert num(-1.8434, 2) == "$-$1.84"
    assert num(0.0005, 3) == "0.001" or num(0.0005, 3) == "0.000"
    assert num(2.0, 0) == "2"


def test_ms_and_thousands():
    assert ms(0.583, 0.002, 3) == "0.583 (0.002)"
    assert thousands(13334.6) == "13,335"


def test_tabular_header_with_cmidrule_has_single_row_terminators():
    text = tabular(
        "lcc", ["& \\multicolumn{2}{c}{A}", "\\cmidrule(lr){2-3}", "X & a & b"], [["r", "1", "2"]]
    )
    lines = text.splitlines()
    assert lines[2].endswith("\\\\")  # multicolumn row ends its line
    assert lines[3] == "\\cmidrule(lr){2-3}"  # the rule is not followed by a stray row end
    assert lines[4].endswith("\\\\")


def test_write_macros_defines_each_name(tmp_path):
    path = tmp_path / "m.tex"
    write_macros({"Alpha": "1.0", "Beta": "$-$2"}, path)
    text = path.read_text(encoding="utf-8")
    assert "\\newcommand{\\Alpha}{1.0}" in text
    assert "\\newcommand{\\Beta}{$-$2}" in text


def test_build_all_on_repo_results(tmp_path):
    root = repo_root()
    if not (root / "results" / "baf_cascade" / "baf_cascade_summary.csv").exists():
        pytest.skip("Phase 7 results not present")
    written = build_all(root, out_dir=tmp_path)
    assert all(p.exists() and p.stat().st_size > 0 for p in written)
    assert (tmp_path / "macros.tex").read_text(encoding="utf-8").count("\\newcommand") > 40


def test_inference_macros_and_nstar_brackets_on_repo_results(tmp_path):
    root = repo_root()
    if not (root / "results" / "baf_inference" / "headline_paired_power.csv").exists():
        pytest.skip("results/baf_inference not present")
    build_all(root, out_dir=tmp_path)
    macros = (tmp_path / "macros.tex").read_text(encoding="utf-8")
    for name in ("PairDiffBase", "PairTpLo", "StaticDelPos", "McHalfFifty", "CostSeedExcl",
                 "FreshStaleSameMimicPct", "NatFwdtVHighTwentyK", "ValFraudLo",
                 "AngleMimicPredBase", "AngleNatCosLo", "AngleVCosHigh", "AngleTwoSidedLo"):
        assert f"\\newcommand{{\\{name}}}" in macros
    # LaTeX control-sequence names are letters only; a digit would silently break the paper.
    assert not re.findall(r"\\newcommand\{\\[A-Za-z]*\d", macros)
    table = (tmp_path / "tab_nstar_headline.tex").read_text(encoding="utf-8")
    assert "k-" in table and "$>$50,000" in table
