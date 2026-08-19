#!/usr/bin/env python3
"""
Identify mutations that significantly increase in later tumor samples.

Primary statistical test
------------------------
For each mutation and ordered sample comparison, the script constructs a 2x2
contingency table using the *actual alternate and reference read counts*:

               ALT      REF
    later      k2       r2
    earlier    k1       r1

The table never uses ALT versus total depth. H1 is VAF_later > VAF_earlier.

A hybrid test is used: Pearson chi-square when every expected cell count is at
least --chi2-min-expected; otherwise Fisher exact for ordinary-size sparse
tables, or an equivalent direct hypergeometric Fisher tail for sparse tables
whose total count exceeds --large-count-threshold.

P-values are adjusted with Benjamini-Hochberg FDR.  The script also computes
a one-sided exact binomial upper confidence bound for the earlier VAF.  This
allows a useful distinction between "not observed" and "confidently rare".

PyClone cellular prevalence is used as an annotation/effect-size measure.
If cellular_prevalence_std is supplied, the script also reports an approximate
normal probability that the cellular prevalence increase exceeds a user-set
threshold.  This probability is not used as the primary mutation-level p-value.

IMPORTANT
---------
Every mutation being tested should have a row in every compared sample's count
file, including mutations with zero alternate reads.  In other words, force-
genotype / pile up the union of mutation loci in all samples.  A missing row is
marked NOT TESTABLE because missing is not equivalent to zero alternate reads.

Example
-------
python emerging_mutations.py \
  --order P001=SC-1,SC-1E \
  --counts P001:SC-1=P001_SC-1.tsv \
  --counts P001:SC-1E=P001_SC-1E.tsv \
  --prevalence P001=P001_pyclone_prevalence.tsv \
  --comparison-mode baseline \
  --out-prefix results/P001

For multiple patients, repeat --order, --counts, and --prevalence.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import beta, fisher_exact, hypergeom, norm


COUNT_COLUMNS = {
    "mutation_id",
    "ref_counts",
    "var_counts",
    "normal_cn",
    "minor_cn",
    "major_cn",
}

PREVALENCE_COLUMNS = {
    "mutation_id",
    "sample_id",
    "cluster_id",
    "cellular_prevalence",
    "cellular_prevalence_std",
    "variant_allele_frequency",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Find significantly emerging/increasing mutations in ordered tumor samples.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    p.add_argument(
        "--order",
        action="append",
        required=True,
        metavar="PATIENT=S1,S2,...",
        help="Ordered sample IDs for one patient. Repeat for multiple patients.",
    )
    p.add_argument(
        "--counts",
        action="append",
        required=True,
        metavar="PATIENT:SAMPLE=FILE",
        help="PyClone input/count file for one sample. Repeat once per sample.",
    )
    p.add_argument(
        "--prevalence",
        action="append",
        default=[],
        metavar="PATIENT=FILE",
        help="Per-patient PyClone cellular-prevalence file. Optional; repeat per patient.",
    )
    p.add_argument(
        "--comparison-mode",
        choices=["baseline", "consecutive", "all"],
        default="baseline",
        help=(
            "baseline: first sample vs every later sample; "
            "consecutive: adjacent time points; all: every earlier/later pair"
        ),
    )
    p.add_argument(
        "--fdr-scope",
        choices=["comparison", "patient", "global"],
        default="comparison",
        help="Hypothesis family used for Benjamini-Hochberg correction.",
    )
    p.add_argument("--alpha", type=float, default=0.05, help="FDR threshold.")
    p.add_argument(
        "--early-vaf-confidence",
        type=float,
        default=0.95,
        help="Confidence level for the one-sided upper bound on earlier-sample VAF.",
    )
    p.add_argument(
        "--max-early-vaf",
        type=float,
        default=0.02,
        help=(
            "For the 'emergent' label, require the upper confidence bound on earlier "
            "VAF to be <= this value. Set to 1 to disable this filter."
        ),
    )
    p.add_argument(
        "--min-delta-vaf",
        type=float,
        default=0.0,
        help="Minimum absolute VAF increase required for significant_increase.",
    )
    p.add_argument(
        "--min-late-alt-reads",
        type=int,
        default=3,
        help="Minimum alternate reads in the later sample for an emergence call.",
    )
    p.add_argument(
        "--min-cp-delta",
        type=float,
        default=0.10,
        help="Cellular-prevalence increase used for PyClone support annotation.",
    )
    p.add_argument(
        "--min-cp-prob",
        type=float,
        default=0.95,
        help=(
            "Approximate P(delta cellular prevalence > min-cp-delta) required for "
            "pyclone_supported."
        ),
    )
    p.add_argument(
        "--require-pyclone-support",
        action="store_true",
        help=(
            "If set, final high_confidence_emergent requires PyClone support. "
            "Without this flag, emergent calls are based on read counts plus the "
            "earlier-VAF bound, and PyClone support is reported separately."
        ),
    )
    p.add_argument(
        "--chi2-min-expected",
        type=float,
        default=5.0,
        help="Use Pearson chi-square when every expected 2x2 cell count is at least this value.",
    )
    p.add_argument(
        "--large-count-threshold",
        type=int,
        default=2000,
        help=(
            "For sparse tables (an expected cell below chi2-min-expected), use a direct "
            "hypergeometric Fisher tail when the total 2x2 count is greater than this value."
        ),
    )
    p.add_argument(
        "--sep",
        default="\t",
        help="Input delimiter. Use 'auto' to let pandas infer it.",
    )
    p.add_argument(
        "--out-prefix",
        required=True,
        help="Output prefix. Writes .comparisons.tsv, .emergent.tsv, and .summary.tsv.",
    )
    return p.parse_args()


def die(msg: str) -> None:
    raise SystemExit(f"ERROR: {msg}")


def parse_mapping(items: Sequence[str], what: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items:
        if "=" not in item:
            die(f"Invalid {what} specification '{item}'. Expected KEY=VALUE.")
        key, value = item.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key or not value:
            die(f"Invalid {what} specification '{item}'.")
        if key in out:
            die(f"Duplicate {what} key '{key}'.")
        out[key] = value
    return out


def parse_orders(items: Sequence[str]) -> Dict[str, List[str]]:
    raw = parse_mapping(items, "--order")
    orders: Dict[str, List[str]] = {}
    for patient, value in raw.items():
        samples = [x.strip() for x in value.split(",") if x.strip()]
        if len(samples) < 2:
            die(f"Patient {patient} needs at least two ordered samples.")
        if len(samples) != len(set(samples)):
            die(f"Patient {patient} has duplicate sample IDs in --order.")
        orders[patient] = samples
    return orders


def parse_count_specs(items: Sequence[str]) -> Dict[Tuple[str, str], str]:
    out: Dict[Tuple[str, str], str] = {}
    for item in items:
        if "=" not in item or ":" not in item.split("=", 1)[0]:
            die(
                f"Invalid --counts specification '{item}'. "
                "Expected PATIENT:SAMPLE=FILE."
            )
        lhs, path = item.split("=", 1)
        patient, sample = lhs.split(":", 1)
        patient, sample, path = patient.strip(), sample.strip(), path.strip()
        key = (patient, sample)
        if not patient or not sample or not path:
            die(f"Invalid --counts specification '{item}'.")
        if key in out:
            die(f"Duplicate count file for {patient}:{sample}.")
        out[key] = path
    return out


def read_table(path: str, sep: str) -> pd.DataFrame:
    actual_sep = None if sep == "auto" else sep
    engine = "python" if actual_sep is None else "c"
    try:
        return pd.read_csv(path, sep=actual_sep, engine=engine)
    except Exception as e:
        die(f"Could not read '{path}': {e}")


def load_counts(path: str, sep: str, patient: str, sample: str) -> pd.DataFrame:
    df = read_table(path, sep)
    missing = COUNT_COLUMNS - set(df.columns)
    if missing:
        die(f"{path} is missing required columns: {sorted(missing)}")

    df = df.copy()
    if df["mutation_id"].duplicated().any():
        dup = df.loc[df["mutation_id"].duplicated(), "mutation_id"].iloc[0]
        die(f"Duplicate mutation_id '{dup}' in {path}.")

    for col in ["ref_counts", "var_counts", "normal_cn", "minor_cn", "major_cn"]:
        df[col] = pd.to_numeric(df[col], errors="raise")

    if (df[["ref_counts", "var_counts"]] < 0).any().any():
        die(f"Negative read count found in {path}.")

    # Ref/var counts should be integer-valued even if pandas parsed them as floats.
    for col in ["ref_counts", "var_counts"]:
        if not np.allclose(df[col], np.round(df[col])):
            die(f"Column {col} in {path} contains non-integer read counts.")
        df[col] = np.round(df[col]).astype(int)

    df["patient_id"] = patient
    df["sample_id"] = sample
    return df.set_index("mutation_id", drop=False)


def load_prevalence(path: str, sep: str, patient: str) -> pd.DataFrame:
    df = read_table(path, sep)
    missing = PREVALENCE_COLUMNS - set(df.columns)
    if missing:
        die(f"{path} is missing required columns: {sorted(missing)}")

    df = df.copy()
    if df.duplicated(["mutation_id", "sample_id"]).any():
        row = df.loc[df.duplicated(["mutation_id", "sample_id"])].iloc[0]
        die(
            f"Duplicate mutation/sample pair in {path}: "
            f"{row['mutation_id']} / {row['sample_id']}"
        )

    for col in [
        "cellular_prevalence",
        "cellular_prevalence_std",
        "variant_allele_frequency",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["patient_id"] = patient
    return df.set_index(["mutation_id", "sample_id"], drop=False)


def comparisons_for_order(samples: Sequence[str], mode: str) -> List[Tuple[str, str]]:
    if mode == "baseline":
        return [(samples[0], s) for s in samples[1:]]
    if mode == "consecutive":
        return list(zip(samples[:-1], samples[1:]))
    if mode == "all":
        return [(samples[i], samples[j]) for i in range(len(samples)) for j in range(i + 1, len(samples))]
    raise ValueError(mode)


def upper_binomial_bound(k: int, n: int, confidence: float) -> float:
    """One-sided exact Clopper-Pearson upper confidence bound."""
    if n <= 0:
        return np.nan
    if k < 0 or k > n:
        return np.nan
    alpha = 1.0 - confidence
    if k == n:
        return 1.0
    # Beta(k+1, n-k) quantile. For k=0 this is 1-alpha**(1/n).
    return float(beta.ppf(1.0 - alpha, k + 1, n - k))


def bh_adjust(pvalues: Iterable[float]) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values; NaNs are preserved."""
    p = np.asarray(list(pvalues), dtype=float)
    q = np.full(len(p), np.nan, dtype=float)
    valid_idx = np.where(np.isfinite(p))[0]
    if len(valid_idx) == 0:
        return q

    pv = p[valid_idx]
    order = np.argsort(pv)
    ranked = pv[order]
    m = len(ranked)

    adjusted = ranked * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)

    back = np.empty(m, dtype=float)
    back[order] = adjusted
    q[valid_idx] = back
    return q


def hybrid_increase_test(
    late_alt: int,
    late_ref: int,
    early_alt: int,
    early_ref: int,
    chi2_min_expected: float = 5.0,
    large_count_threshold: int = 2000,
) -> dict:
    """One-sided test of whether the later ALT fraction exceeds the earlier ALT fraction.

    The observed 2x2 table is ALWAYS::

                     ALT         REF
        later     late_alt    late_ref
        earlier   early_alt   early_ref

    In particular, total depth is not used as a contingency-table cell.
    """
    counts = [late_alt, late_ref, early_alt, early_ref]
    if any(int(x) != x or x < 0 for x in counts):
        raise ValueError("2x2 read counts must be non-negative integers")

    late_alt, late_ref, early_alt, early_ref = map(int, counts)
    late_depth = late_alt + late_ref
    early_depth = early_alt + early_ref
    total = late_depth + early_depth
    if late_depth == 0 or early_depth == 0:
        raise ValueError("both rows must have positive total depth")

    alt_total = late_alt + early_alt
    ref_total = late_ref + early_ref
    expected = np.array(
        [
            [late_depth * alt_total / total, late_depth * ref_total / total],
            [early_depth * alt_total / total, early_depth * ref_total / total],
        ],
        dtype=float,
    )

    # Odds ratio for ALT enrichment in later versus earlier.
    numerator = late_alt * early_ref
    denominator = late_ref * early_alt
    if denominator == 0:
        odds_ratio = np.inf if numerator > 0 else np.nan
    else:
        odds_ratio = numerator / denominator

    out = {
        "table_late_alt": late_alt,
        "table_late_ref": late_ref,
        "table_early_alt": early_alt,
        "table_early_ref": early_ref,
        "expected_late_alt": float(expected[0, 0]),
        "expected_late_ref": float(expected[0, 1]),
        "expected_early_alt": float(expected[1, 0]),
        "expected_early_ref": float(expected[1, 1]),
        "min_expected_count": float(np.min(expected)),
        "total_contingency_count": int(total),
        "odds_ratio": float(odds_ratio),
        "chi_square_statistic": np.nan,
    }

    # If one entire column is zero, there is no between-timepoint allele-frequency
    # information. Return p=1 rather than asking scipy to evaluate a degenerate table.
    if alt_total == 0 or ref_total == 0:
        out.update(
            {
                "test_method": "degenerate_no_allelic_variation",
                "test_p": 1.0,
                "test_log10_p": 0.0,
            }
        )
        return out

    late_vaf = late_alt / late_depth
    early_vaf = early_alt / early_depth

    # IMPORTANT: the threshold is applied to the EXPECTED CELL COUNTS, not to X^2.
    if np.all(expected >= chi2_min_expected):
        # Pearson X^2 for the 2x2 table. For one degree of freedom, signed sqrt(X^2)
        # is the pooled two-proportion score z statistic. The sign preserves the
        # requested one-sided alternative VAF_later > VAF_earlier.
        obs = np.array([[late_alt, late_ref], [early_alt, early_ref]], dtype=float)
        chi2_stat = float(np.sum((obs - expected) ** 2 / expected))
        sign = 1.0 if late_vaf > early_vaf else (-1.0 if late_vaf < early_vaf else 0.0)
        z = sign * math.sqrt(max(0.0, chi2_stat))
        log_p = float(norm.logsf(z))
        pval = float(norm.sf(z))
        out.update(
            {
                "test_method": "chi_square",
                "test_p": pval,
                "test_log10_p": log_p / math.log(10.0),
                "chi_square_statistic": chi2_stat,
            }
        )
        return out

    if total <= large_count_threshold:
        table = [[late_alt, late_ref], [early_alt, early_ref]]
        fisher = fisher_exact(table, alternative="greater")
        try:
            fisher_or = float(fisher.statistic)
            pval = float(fisher.pvalue)
        except AttributeError:  # scipy versions returning a 2-tuple
            fisher_or, pval = map(float, fisher)
        # Compute the log tail directly too, so we preserve information if p underflows.
        log_p = float(hypergeom.logsf(late_alt - 1, total, alt_total, late_depth))
        out.update(
            {
                "test_method": "fisher_exact",
                "test_p": pval,
                "test_log10_p": log_p / math.log(10.0),
                "odds_ratio": fisher_or,
            }
        )
        return out

    # With fixed margins, Fisher's one-sided 'greater' p-value is exactly the
    # hypergeometric upper tail P(X >= observed late ALT). Evaluating the log survival
    # function is fast and stable even for very large, sparse tables.
    log_p = float(hypergeom.logsf(late_alt - 1, total, alt_total, late_depth))
    pval = float(math.exp(log_p)) if log_p > math.log(np.nextafter(0.0, 1.0)) else 0.0
    out.update(
        {
            "test_method": "fisher_hypergeom_large",
            "test_p": pval,
            "test_log10_p": log_p / math.log(10.0),
        }
    )
    return out


def get_prev_row(
    prev: Optional[pd.DataFrame], mutation: str, sample: str
) -> Optional[pd.Series]:
    if prev is None:
        return None
    key = (mutation, sample)
    if key not in prev.index:
        return None
    row = prev.loc[key]
    if isinstance(row, pd.DataFrame):
        die(f"Unexpected duplicate prevalence rows for {mutation}/{sample}.")
    return row


def safe_float(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def cp_probability_exceeds(
    early_mean: float,
    early_sd: float,
    late_mean: float,
    late_sd: float,
    threshold: float,
) -> float:
    """
    Approximate P(CP_late - CP_early > threshold), assuming independent normals.
    This is only an annotation; CP is bounded and PyClone estimates can be correlated.
    """
    vals = [early_mean, early_sd, late_mean, late_sd]
    if not all(np.isfinite(v) for v in vals):
        return np.nan
    delta = late_mean - early_mean
    sd = math.sqrt(max(0.0, early_sd ** 2 + late_sd ** 2))
    if sd == 0:
        return 1.0 if delta > threshold else 0.0
    z = (threshold - delta) / sd
    return float(norm.sf(z))


def build_results(
    orders: Dict[str, List[str]],
    count_tables: Dict[Tuple[str, str], pd.DataFrame],
    prevalence_tables: Dict[str, pd.DataFrame],
    args: argparse.Namespace,
) -> pd.DataFrame:
    rows: List[dict] = []

    for patient, samples in orders.items():
        prev = prevalence_tables.get(patient)
        for early_sample, late_sample in comparisons_for_order(samples, args.comparison_mode):
            early = count_tables[(patient, early_sample)]
            late = count_tables[(patient, late_sample)]

            # Test the union, not only later-called mutations. This avoids defining the
            # multiple-testing family solely by the direction of observed change.
            mutations = sorted(set(early.index) | set(late.index))

            for mutation in mutations:
                early_present = mutation in early.index
                late_present = mutation in late.index

                base = {
                    "patient_id": patient,
                    "early_sample": early_sample,
                    "late_sample": late_sample,
                    "mutation_id": mutation,
                    "early_row_present": early_present,
                    "late_row_present": late_present,
                }

                erow = early.loc[mutation] if early_present else None
                lrow = late.loc[mutation] if late_present else None

                if not early_present or not late_present:
                    base.update(
                        {
                            "testable": False,
                            "not_testable_reason": (
                                "missing earlier count row" if not early_present else "missing later count row"
                            ),
                            "test_p": np.nan,
                        }
                    )
                    # Still attach any available counts/annotations below.
                else:
                    e_ref = int(erow["ref_counts"])
                    e_alt = int(erow["var_counts"])
                    l_ref = int(lrow["ref_counts"])
                    l_alt = int(lrow["var_counts"])
                    e_depth = e_ref + e_alt
                    l_depth = l_ref + l_alt

                    if e_depth == 0 or l_depth == 0:
                        base.update(
                            {
                                "testable": False,
                                "not_testable_reason": "zero total depth in one or both samples",
                                "test_p": np.nan,
                            }
                        )
                    else:
                        # IMPORTANT: the 2x2 cells are ALT and REF counts, never ALT and total.
                        # Rows are later/earlier and columns are ALT/REF.
                        test_result = hybrid_increase_test(
                            late_alt=l_alt,
                            late_ref=l_ref,
                            early_alt=e_alt,
                            early_ref=e_ref,
                            chi2_min_expected=args.chi2_min_expected,
                            large_count_threshold=args.large_count_threshold,
                        )
                        base.update(
                            {
                                "testable": True,
                                "not_testable_reason": "",
                                **test_result,
                            }
                        )

                # Count and copy-number annotations.
                for prefix, row in [("early", erow), ("late", lrow)]:
                    if row is None:
                        base.update(
                            {
                                f"{prefix}_ref_counts": np.nan,
                                f"{prefix}_var_counts": np.nan,
                                f"{prefix}_depth": np.nan,
                                f"{prefix}_vaf": np.nan,
                                f"{prefix}_normal_cn": np.nan,
                                f"{prefix}_minor_cn": np.nan,
                                f"{prefix}_major_cn": np.nan,
                            }
                        )
                    else:
                        ref = int(row["ref_counts"])
                        alt = int(row["var_counts"])
                        depth = ref + alt
                        base.update(
                            {
                                f"{prefix}_ref_counts": ref,
                                f"{prefix}_var_counts": alt,
                                f"{prefix}_depth": depth,
                                f"{prefix}_vaf": (alt / depth if depth > 0 else np.nan),
                                f"{prefix}_normal_cn": row["normal_cn"],
                                f"{prefix}_minor_cn": row["minor_cn"],
                                f"{prefix}_major_cn": row["major_cn"],
                            }
                        )

                if np.isfinite(base["early_vaf"]) and np.isfinite(base["late_vaf"]):
                    base["delta_vaf"] = base["late_vaf"] - base["early_vaf"]
                else:
                    base["delta_vaf"] = np.nan

                if not bool(base.get("testable", False)) or not np.isfinite(base["delta_vaf"]):
                    base["direction"] = "not_testable"
                elif base["delta_vaf"] > 0:
                    base["direction"] = "higher"
                elif base["delta_vaf"] < 0:
                    base["direction"] = "lower"
                else:
                    base["direction"] = "equal"

                if early_present:
                    e_alt = int(erow["var_counts"])
                    e_depth = int(erow["ref_counts"] + erow["var_counts"])
                    base["early_vaf_upper_bound"] = upper_binomial_bound(
                        e_alt, e_depth, args.early_vaf_confidence
                    )
                else:
                    base["early_vaf_upper_bound"] = np.nan

                base["newly_observed"] = bool(
                    early_present
                    and late_present
                    and base["early_depth"] > 0
                    and base["late_depth"] > 0
                    and base["early_var_counts"] == 0
                    and base["late_var_counts"] > 0
                )

                # PyClone annotations.
                eprev = get_prev_row(prev, mutation, early_sample)
                lprev = get_prev_row(prev, mutation, late_sample)
                for prefix, prow in [("early", eprev), ("late", lprev)]:
                    if prow is None:
                        base[f"{prefix}_cluster_id"] = np.nan
                        base[f"{prefix}_cellular_prevalence"] = np.nan
                        base[f"{prefix}_cellular_prevalence_std"] = np.nan
                        base[f"{prefix}_pyclone_vaf"] = np.nan
                    else:
                        base[f"{prefix}_cluster_id"] = prow["cluster_id"]
                        base[f"{prefix}_cellular_prevalence"] = safe_float(
                            prow["cellular_prevalence"]
                        )
                        base[f"{prefix}_cellular_prevalence_std"] = safe_float(
                            prow["cellular_prevalence_std"]
                        )
                        base[f"{prefix}_pyclone_vaf"] = safe_float(
                            prow["variant_allele_frequency"]
                        )

                ecp = base["early_cellular_prevalence"]
                lcp = base["late_cellular_prevalence"]
                base["delta_cellular_prevalence"] = (
                    lcp - ecp if np.isfinite(ecp) and np.isfinite(lcp) else np.nan
                )
                base["cp_increase_probability"] = cp_probability_exceeds(
                    ecp,
                    base["early_cellular_prevalence_std"],
                    lcp,
                    base["late_cellular_prevalence_std"],
                    args.min_cp_delta,
                )

                rows.append(base)

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def apply_fdr_and_labels(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    df = df.copy()
    df["test_q"] = np.nan

    if args.fdr_scope == "comparison":
        group_cols = ["patient_id", "early_sample", "late_sample"]
        groups = df.groupby(group_cols, sort=False, dropna=False).groups.values()
    elif args.fdr_scope == "patient":
        groups = df.groupby(["patient_id"], sort=False, dropna=False).groups.values()
    else:
        groups = [df.index]

    for idx in groups:
        idx = list(idx)
        df.loc[idx, "test_q"] = bh_adjust(df.loc[idx, "test_p"].to_numpy())

    df["significant_increase"] = (
        df["testable"].fillna(False)
        & df["test_q"].le(args.alpha)
        & df["delta_vaf"].gt(0)
        & df["delta_vaf"].ge(args.min_delta_vaf)
        & df["late_var_counts"].ge(args.min_late_alt_reads)
    )

    # 'Emergent' means statistically increased AND the earlier data are deep enough
    # that the one-sided upper confidence bound says the mutation was rare initially.
    df["emergent"] = (
        df["significant_increase"]
        & df["early_vaf_upper_bound"].le(args.max_early_vaf)
    )

    df["pyclone_supported"] = (
        df["delta_cellular_prevalence"].ge(args.min_cp_delta)
        & df["cp_increase_probability"].ge(args.min_cp_prob)
    )

    if args.require_pyclone_support:
        df["high_confidence_emergent"] = df["emergent"] & df["pyclone_supported"]
    else:
        df["high_confidence_emergent"] = df["emergent"]

    def category(row: pd.Series) -> str:
        if not bool(row.get("testable", False)):
            return "not_testable"
        if bool(row.get("high_confidence_emergent", False)):
            if bool(row.get("newly_observed", False)):
                return "emergent_newly_observed"
            return "emergent_low_level_baseline"
        if (
            bool(row.get("emergent", False))
            and args.require_pyclone_support
            and not bool(row.get("pyclone_supported", False))
        ):
            return "emergent_by_read_counts_not_pyclone_supported"
        if bool(row.get("significant_increase", False)):
            return "significant_increase_not_confidently_rare_at_baseline"
        if bool(row.get("newly_observed", False)):
            return "newly_observed_not_significant"
        if row.get("direction") == "higher":
            return "increased_not_significant"
        if row.get("direction") == "lower":
            return "lower"
        if row.get("direction") == "equal":
            return "equal"
        return "not_testable"

    df["classification"] = df.apply(category, axis=1)
    return df


def make_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(["patient_id", "early_sample", "late_sample"], sort=False):
        patient, early, late = key
        rows.append(
            {
                "patient_id": patient,
                "early_sample": early,
                "late_sample": late,
                "n_mutations_in_union": len(g),
                "n_testable": int(g["testable"].fillna(False).sum()),
                "n_newly_observed": int(g["newly_observed"].fillna(False).sum()),
                "n_higher": int((g["direction"] == "higher").sum()),
                "n_lower": int((g["direction"] == "lower").sum()),
                "n_equal": int((g["direction"] == "equal").sum()),
                "n_significant_increase": int(g["significant_increase"].fillna(False).sum()),
                "n_emergent": int(g["emergent"].fillna(False).sum()),
                "n_pyclone_supported": int(g["pyclone_supported"].fillna(False).sum()),
                "n_high_confidence_emergent": int(
                    g["high_confidence_emergent"].fillna(False).sum()
                ),
                "n_not_testable": int((~g["testable"].fillna(False)).sum()),
            }
        )
    return pd.DataFrame(rows)


def validate_args(args: argparse.Namespace) -> None:
    for name in ["alpha", "early_vaf_confidence", "max_early_vaf", "min_cp_prob"]:
        value = getattr(args, name.replace("-", "_"), None)
    if not 0 < args.alpha < 1:
        die("--alpha must be between 0 and 1.")
    if not 0 < args.early_vaf_confidence < 1:
        die("--early-vaf-confidence must be between 0 and 1.")
    if not 0 <= args.max_early_vaf <= 1:
        die("--max-early-vaf must be between 0 and 1.")
    if args.min_delta_vaf < 0:
        die("--min-delta-vaf must be >= 0.")
    if args.min_late_alt_reads < 0:
        die("--min-late-alt-reads must be >= 0.")
    if not 0 <= args.min_cp_delta <= 1:
        die("--min-cp-delta must be between 0 and 1.")
    if not 0 <= args.min_cp_prob <= 1:
        die("--min-cp-prob must be between 0 and 1.")
    if args.chi2_min_expected <= 0:
        die("--chi2-min-expected must be > 0.")
    if args.large_count_threshold < 0:
        die("--large-count-threshold must be >= 0.")


def main() -> None:
    args = parse_args()
    validate_args(args)

    orders = parse_orders(args.order)
    count_paths = parse_count_specs(args.counts)
    prevalence_paths = parse_mapping(args.prevalence, "--prevalence")

    # Validate that every ordered sample has a count file.
    expected = {(p, s) for p, samples in orders.items() for s in samples}
    missing = sorted(expected - set(count_paths))
    if missing:
        die(
            "Missing --counts files for: "
            + ", ".join(f"{p}:{s}" for p, s in missing)
        )

    extra = sorted(set(count_paths) - expected)
    if extra:
        print(
            "WARNING: count files supplied for samples not present in --order: "
            + ", ".join(f"{p}:{s}" for p, s in extra),
            file=sys.stderr,
        )

    count_tables: Dict[Tuple[str, str], pd.DataFrame] = {}
    for key in sorted(expected):
        patient, sample = key
        path = count_paths[key]
        count_tables[key] = load_counts(path, args.sep, patient, sample)

    prevalence_tables: Dict[str, pd.DataFrame] = {}
    for patient, path in prevalence_paths.items():
        if patient not in orders:
            print(
                f"WARNING: prevalence file for patient {patient} has no --order entry; ignoring.",
                file=sys.stderr,
            )
            continue
        prevalence_tables[patient] = load_prevalence(path, args.sep, patient)

    results = build_results(orders, count_tables, prevalence_tables, args)
    if results.empty:
        die("No comparisons were generated.")

    results = apply_fdr_and_labels(results, args)

    # A useful output ordering: strongest evidence first within each comparison.
    results = results.sort_values(
        ["patient_id", "early_sample", "late_sample", "high_confidence_emergent", "test_q", "delta_vaf"],
        ascending=[True, True, True, False, True, False],
        na_position="last",
    ).reset_index(drop=True)

    emergent = results.loc[results["high_confidence_emergent"]].copy()
    summary = make_summary(results)

    prefix = Path(args.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    all_path = str(prefix) + ".comparisons.tsv"
    emergent_path = str(prefix) + ".emergent.tsv"
    summary_path = str(prefix) + ".summary.tsv"

    results.to_csv(all_path, sep="\t", index=False, na_rep="NA")
    emergent.to_csv(emergent_path, sep="\t", index=False, na_rep="NA")
    summary.to_csv(summary_path, sep="\t", index=False, na_rep="NA")

    print(f"Wrote: {all_path}")
    print(f"Wrote: {emergent_path}")
    print(f"Wrote: {summary_path}")
    print()
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
