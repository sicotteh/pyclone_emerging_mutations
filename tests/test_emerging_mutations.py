#!/usr/bin/env python3
"""Integration and statistical branch tests for emerging_mutations.py."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import pandas as pd
from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPT = ROOT / "emerging_mutations.py"

spec = importlib.util.spec_from_file_location("emerging_mutations", SCRIPT)
mod = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(mod)

COLS = ["mutation_id", "ref_counts", "var_counts", "normal_cn", "minor_cn", "major_cn"]


def row(mid, ref, alt):
    return [mid, ref, alt, 2, 1, 1]


def write_count_file(path: Path, rows):
    pd.DataFrame(rows, columns=COLS).to_csv(path, sep="\t", index=False)


def write_prevalence(path: Path):
    rows = []
    # mutation, T1 CP, T2 CP, T3 CP; std=0.02 throughout unless stated.
    cp = {
        "chr1:100:A>G": (0.00, 0.55, 0.60),
        "chr1:200:C>T": (0.01, 0.50, 0.60),
        "chr1:300:G>A": (0.00, 0.45, 0.50),
        "chr1:400:T>C": (0.00, 0.03, 0.04),
        "chr1:500:A>C": (0.10, 0.12, 0.13),
        "chr1:600:G>T": (0.50, 0.25, 0.20),
        "chr1:1000:G>C": (0.10, 0.15, 0.16),  # deliberately not PyClone-supported
        "chr1:1100:C>G": (0.20, 0.20, 0.20),
    }
    for mid, values in cp.items():
        for sample, val in zip(["T1", "T2", "T3"], values):
            rows.append(
                {
                    "mutation_id": mid,
                    "sample_id": sample,
                    "cluster_id": 0,
                    "cellular_prevalence": val,
                    "cellular_prevalence_std": 0.02,
                    "variant_allele_frequency": val / 2.0,
                }
            )
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)


def make_data(d: Path):
    t1 = [
        row("chr1:100:A>G", 1000, 0),
        row("chr1:200:C>T", 995, 5),
        row("chr1:300:G>A", 50, 0),
        row("chr1:400:T>C", 100, 0),
        row("chr1:500:A>C", 990, 10),
        row("chr1:600:G>T", 900, 100),
        # chr1:700 deliberately missing at T1
        row("chr1:800:C>A", 500, 5),
        row("chr1:900:A>T", 0, 0),
        row("chr1:1000:G>C", 1000, 0),
        row("chr1:1100:C>G", 900, 100),
    ]
    t2 = [
        row("chr1:100:A>G", 920, 80),
        row("chr1:200:C>T", 900, 100),
        row("chr1:300:G>A", 400, 100),
        row("chr1:400:T>C", 97, 3),
        row("chr1:500:A>C", 985, 15),
        row("chr1:600:G>T", 950, 50),
        row("chr1:700:T>A", 480, 20),
        # chr1:800 deliberately missing at T2
        row("chr1:900:A>T", 100, 5),
        row("chr1:1000:G>C", 920, 80),
        row("chr1:1100:C>G", 900, 100),
    ]
    t3 = [
        row("chr1:100:A>G", 900, 100),
        row("chr1:200:C>T", 850, 150),
        row("chr1:300:G>A", 350, 150),
        row("chr1:400:T>C", 95, 5),
        row("chr1:500:A>C", 980, 20),
        row("chr1:600:G>T", 970, 30),
        row("chr1:700:T>A", 450, 50),
        row("chr1:800:C>A", 500, 5),
        row("chr1:900:A>T", 100, 5),
        row("chr1:1000:G>C", 900, 100),
        row("chr1:1100:C>G", 900, 100),
    ]
    write_count_file(d / "T1.tsv", t1)
    write_count_file(d / "T2.tsv", t2)
    write_count_file(d / "T3.tsv", t3)
    write_prevalence(d / "prevalence.tsv")


def run_case(d: Path, name: str, mode="baseline", require_pyclone=False):
    prefix = d / name
    cmd = [
        sys.executable,
        str(SCRIPT),
        "--order", "PTEST=T1,T2,T3",
        "--counts", f"PTEST:T1={d / 'T1.tsv'}",
        "--counts", f"PTEST:T2={d / 'T2.tsv'}",
        "--counts", f"PTEST:T3={d / 'T3.tsv'}",
        "--prevalence", f"PTEST={d / 'prevalence.tsv'}",
        "--comparison-mode", mode,
        "--out-prefix", str(prefix),
    ]
    if require_pyclone:
        cmd.append("--require-pyclone-support")
    subprocess.run(cmd, check=True, text=True, capture_output=True)
    return (
        pd.read_csv(str(prefix) + ".comparisons.tsv", sep="\t"),
        pd.read_csv(str(prefix) + ".summary.tsv", sep="\t"),
        pd.read_csv(str(prefix) + ".emergent.tsv", sep="\t"),
    )


def one_row(df, mutation, early="T1", late="T2"):
    x = df[(df.mutation_id == mutation) & (df.early_sample == early) & (df.late_sample == late)]
    assert len(x) == 1, (mutation, early, late, len(x))
    return x.iloc[0]


def test_hybrid_dispatch_and_table_cells():
    # Expected ALT count is exactly 5 in each row, so >=5 must choose chi-square.
    r = mod.hybrid_increase_test(8, 92, 2, 98, 5.0, 2000)
    assert r["test_method"] == "chi_square"
    # Verify the actual contingency cells are ALT and REF -- not ALT and total depth.
    assert r["table_late_alt"] == 8
    assert r["table_late_ref"] == 92
    assert r["table_early_alt"] == 2
    assert r["table_early_ref"] == 98
    assert r["total_contingency_count"] == 200
    assert math.isclose(r["expected_late_alt"], 5.0)
    assert math.isclose(r["expected_early_alt"], 5.0)

    # Regression guard: X^2 itself can exceed 5 while an expected cell is <5.
    # The decision MUST still be Fisher because the threshold applies to expected counts.
    r = mod.hybrid_increase_test(8, 992, 0, 1000, 5.0, 2000)
    assert r["test_method"] == "fisher_exact"
    assert math.isclose(r["min_expected_count"], 4.0)
    # If we computed Pearson X^2 here it would be >5; that must NOT trigger chi-square.
    chi2_if_computed = ((8.0 - 4.0) ** 2 / 4.0 +
                        (992.0 - 996.0) ** 2 / 996.0 +
                        (0.0 - 4.0) ** 2 / 4.0 +
                        (1000.0 - 996.0) ** 2 / 996.0)
    assert chi2_if_computed > 5.0

    # Sparse table at exactly 2000 total -> standard Fisher.
    r = mod.hybrid_increase_test(4, 996, 0, 1000, 5.0, 2000)
    assert r["test_method"] == "fisher_exact"
    assert r["total_contingency_count"] == 2000
    assert r["min_expected_count"] < 5

    # Sparse table above threshold -> direct hypergeometric Fisher tail.
    r = mod.hybrid_increase_test(4, 997, 0, 1000, 5.0, 2000)
    assert r["test_method"] == "fisher_hypergeom_large"
    assert r["total_contingency_count"] == 2001

    # The large-N hypergeometric branch must agree with Fisher exact.
    r = mod.hybrid_increase_test(6, 4994, 0, 5000, 5.0, 2000)
    p_fisher = fisher_exact([[6, 4994], [0, 5000]], alternative="greater").pvalue
    assert math.isclose(r["test_p"], p_fisher, rel_tol=1e-12, abs_tol=1e-15)

    # Very large counts: no overflow; log10 p remains finite even if p underflows.
    r = mod.hybrid_increase_test(1_100_000, 8_900_000, 900_000, 9_100_000, 5.0, 2000)
    assert r["test_method"] == "chi_square"
    assert math.isfinite(r["chi_square_statistic"])
    assert math.isfinite(r["test_log10_p"])
    assert r["test_log10_p"] < 0

    # Degenerate table with no ALT reads anywhere is handled cleanly.
    r = mod.hybrid_increase_test(0, 1000, 0, 1000, 5.0, 2000)
    assert r["test_method"] == "degenerate_no_allelic_variation"
    assert r["test_p"] == 1.0


def test_integration():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        make_data(d)
        df, summary, emergent = run_case(d, "baseline")

        # Baseline mode includes T1->T2 and T1->T3 only.
        assert set(zip(df.early_sample, df.late_sample)) == {("T1", "T2"), ("T1", "T3")}

        r = one_row(df, "chr1:100:A>G")
        assert r.direction == "higher"
        assert bool(r.newly_observed)
        assert bool(r.significant_increase)
        assert bool(r.emergent)
        assert bool(r.high_confidence_emergent)
        assert r.classification == "emergent_newly_observed"
        assert r.test_q < 0.05
        # Audit raw 2x2 cells in CLI output.
        assert r.table_late_alt == 80
        assert r.table_late_ref == 920
        assert r.table_early_alt == 0
        assert r.table_early_ref == 1000
        assert r.total_contingency_count == 2000

        r = one_row(df, "chr1:200:C>T")
        assert r.direction == "higher"
        assert bool(r.significant_increase)
        assert r.classification == "emergent_low_level_baseline"

        r = one_row(df, "chr1:300:G>A")
        assert r.direction == "higher"
        assert bool(r.significant_increase)
        assert not bool(r.emergent)
        assert r.early_vaf_upper_bound > 0.05
        assert r.classification == "significant_increase_not_confidently_rare_at_baseline"

        r = one_row(df, "chr1:400:T>C")
        assert r.direction == "higher"
        assert bool(r.newly_observed)
        assert not bool(r.significant_increase)
        assert r.classification == "newly_observed_not_significant"

        r = one_row(df, "chr1:500:A>C")
        assert r.direction == "higher"
        assert not bool(r.significant_increase)
        assert r.classification == "increased_not_significant"

        r = one_row(df, "chr1:600:G>T")
        assert r.direction == "lower"
        assert r.delta_vaf < 0
        assert not bool(r.significant_increase)
        assert r.classification == "lower"

        r = one_row(df, "chr1:1100:C>G")
        assert r.direction == "equal"
        assert r.classification == "equal"

        r = one_row(df, "chr1:700:T>A")
        assert r.direction == "not_testable"
        assert not bool(r.testable)
        assert r.not_testable_reason == "missing earlier count row"

        r = one_row(df, "chr1:800:C>A")
        assert r.direction == "not_testable"
        assert r.not_testable_reason == "missing later count row"

        r = one_row(df, "chr1:900:A>T")
        assert r.direction == "not_testable"
        assert r.not_testable_reason == "zero total depth in one or both samples"

        # PyClone gate behavior retained.
        r = one_row(df, "chr1:1000:G>C")
        assert bool(r.emergent)
        assert not bool(r.pyclone_supported)
        assert bool(r.high_confidence_emergent)

        df_req, _, emergent_req = run_case(d, "baseline_req", require_pyclone=True)
        r = one_row(df_req, "chr1:1000:G>C")
        assert bool(r.emergent)
        assert not bool(r.pyclone_supported)
        assert not bool(r.high_confidence_emergent)
        assert r.classification == "emergent_by_read_counts_not_pyclone_supported"
        assert "chr1:1000:G>C" not in set(emergent_req.mutation_id)

        # Summary exposes the new direction counts.
        s12 = summary[(summary.early_sample == "T1") & (summary.late_sample == "T2")].iloc[0]
        assert int(s12.n_lower) >= 1
        assert int(s12.n_higher) >= 1
        assert int(s12.n_equal) >= 1

        # Time-order modes still work.
        df_con, _, _ = run_case(d, "consecutive", mode="consecutive")
        assert set(zip(df_con.early_sample, df_con.late_sample)) == {("T1", "T2"), ("T2", "T3")}
        df_all, _, _ = run_case(d, "all", mode="all")
        assert set(zip(df_all.early_sample, df_all.late_sample)) == {
            ("T1", "T2"), ("T1", "T3"), ("T2", "T3")
        }


def main():
    test_hybrid_dispatch_and_table_cells()
    test_integration()
    print("PASS: all tests passed")
    print("Validated: ALT/REF 2x2 construction, higher/lower/equal direction flag,")
    print("hybrid chi-square/Fisher dispatch, large-count numerical behavior, FDR,")
    print("emergence labels, PyClone gating, missing/zero-depth handling, and time ordering.")


if __name__ == "__main__":
    main()
