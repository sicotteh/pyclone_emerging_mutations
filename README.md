# Emerging / changing mutations in longitudinal tumor samples

`emerging_mutations.py` compares somatic mutation read counts across ordered tumor samples from the same patient. It is intended for longitudinal cancer-genomics data where the later sample was collected after progression or treatment and the goal is to identify mutations that are newly observed or significantly enriched in later samples.

The script also reports whether each mutation's observed VAF is **higher**, **lower**, **equal**, or **not testable** in the later sample.
The script only test wether the mutations are emerging (lower/absent in earlier sample).
    To test wether a mutation decreased in later sample (protective, less aggressive), run the script and reverse the order of samples in the -order option.

## Statistical design

For each mutation and each ordered sample comparison, the observed 2x2 table is:

```text
                 ALT reads     REF reads
later sample      late_alt      late_ref
earlier sample    early_alt     early_ref
```

The cells are **alternate-read and reference-read counts**. Total depth is calculated only as:

```text
ALT + REF
```

and is **never used as a cell in the contingency table**.

The primary one-sided hypothesis is:

```text
H1: VAF_later > VAF_earlier
```

The program uses a hybrid test:

1. If every expected cell count is at least `--chi2-min-expected` (default 5), use the one-sided Pearson chi-square / pooled two-proportion score approximation. **The threshold specified here is the minimum expected cell counts, not the chi-square statistic.**
2. Otherwise, if the total number of reads in the 2x2 table is at most `--large-count-threshold` (default 2000), use `scipy.stats.fisher_exact(..., alternative="greater")`.
3. Otherwise, use the mathematically equivalent one-sided Fisher hypergeometric upper tail, evaluated with `scipy.stats.hypergeom.logsf`. This is fast and numerically stable for very large sparse tables.

P-values are adjusted with Benjamini-Hochberg FDR.

The script also computes a one-sided exact Clopper-Pearson upper confidence bound for the earlier VAF. This lets the analysis distinguish:

- a mutation that was not observed because baseline depth was insufficient; from
- a mutation for which the baseline data support a genuinely low initial VAF.

PyClone cellular prevalence can be supplied as an additional annotation/effect-size criterion.

## Direction flag

The output column `direction` is based on the observed VAF change:

```text
higher        late VAF > early VAF
lower         late VAF < early VAF
equal         late VAF = early VAF
not_testable  one of the two samples cannot be tested
```

A newly observed mutation with zero ALT reads in the earlier sample and ALT reads in the later sample is therefore `direction=higher` and `newly_observed=True`.

The formal significance calculation remains one-sided for **increases**, because the main emergence analysis tests whether the mutation increased in the later sample. `direction=lower` identifies mutations that decreased even though they are not emergence calls.

## Requirements

- Python 3.9 or newer recommended
- NumPy
- pandas
- SciPy

## Installation with a virtual environment

From the package directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

Then install the requirements:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

When finished:

```bash
deactivate
```

## Input 1: per-sample PyClone count file

Provide one file per tumor sample. Required columns are:

```text
mutation_id	ref_counts	var_counts	normal_cn	minor_cn	major_cn
chr1:942934:G>C	237	229	2	1	1
chr1:1000079:A>G	0	73	2	1	1
```

`ref_counts` is the number of reference-supporting reads and `var_counts` is the number of alternate-supporting reads.

### Important: force genotype the union of loci

A mutation absent from the earlier VCF should not simply be missing from the earlier count file. If a mutation appears in any time point, ideally interrogate that locus in every sample from the patient and write the resulting counts.

For example, this is informative:

```text
chr1:1000079:A>G	487	0	2	1	1
```

A missing row is not equivalent to zero alternate reads. Missing rows are reported as `not_testable`.

## Input 2: PyClone cellular prevalence file

One file can contain multiple samples from one patient. Required columns are:

```text
mutation_id	sample_id	cluster_id	cellular_prevalence	cellular_prevalence_std	variant_allele_frequency
chr10:100297255:C>T	SC-1E	0	0.9593301104694744	0.13005331727705433	0.46153846153846156
chr10:100297255:C>T	SC-1	0	0.9627758469919384	0.1283060067411293	0.49523809523809526
```

The prevalence file is optional. If it is supplied, the script reports PyClone-based cellular-prevalence changes and an approximate probability that the increase exceeds `--min-cp-delta`.

## Example: two samples from one patient

```bash
python emerging_mutations.py \
  --order P001=SC-1,SC-1E \
  --counts P001:SC-1=P001_SC-1.tsv \
  --counts P001:SC-1E=P001_SC-1E.tsv \
  --prevalence P001=P001_pyclone_prevalence.tsv \
  --comparison-mode baseline \
  --out-prefix results/P001
```

## Example: several patients

```bash
python emerging_mutations.py \
  --order P001=SC-1,SC-1E \
  --order P002=SC-2,SC-2E \
  --order P003=SC-3,SC-3A,SC-3E \
  --counts P001:SC-1=P001_SC-1.tsv \
  --counts P001:SC-1E=P001_SC-1E.tsv \
  --counts P002:SC-2=P002_SC-2.tsv \
  --counts P002:SC-2E=P002_SC-2E.tsv \
  --counts P003:SC-3=P003_SC-3.tsv \
  --counts P003:SC-3A=P003_SC-3A.tsv \
  --counts P003:SC-3E=P003_SC-3E.tsv \
  --prevalence P001=P001_prevalence.tsv \
  --prevalence P002=P002_prevalence.tsv \
  --prevalence P003=P003_prevalence.tsv \
  --comparison-mode baseline \
  --out-prefix results/all_patients
```

## Time-point comparison modes

### Baseline

```bash
--comparison-mode baseline
```

For samples `T1,T2,T3,T4`, tests:

```text
T1 -> T2
T1 -> T3
T1 -> T4
```

### Consecutive

```bash
--comparison-mode consecutive
```

Tests:

```text
T1 -> T2
T2 -> T3
T3 -> T4
```

### All ordered pairs

```bash
--comparison-mode all
```

Tests every valid earlier/later pair.

## Important options

```text
--alpha 0.05
    FDR threshold.

--fdr-scope comparison
    Apply BH correction per patient/sample comparison. Other choices: patient, global.

--chi2-min-expected 5
    Use chi-square only when every expected cell is at least this value.

--large-count-threshold 2000
    For sparse tables above this total count, use the direct hypergeometric Fisher tail.

--max-early-vaf 0.02
    For an emergent call, require the upper confidence bound on earlier VAF to be <= 2%.

--min-delta-vaf 0
    Minimum observed VAF increase required for significant_increase.

--min-late-alt-reads 3
    Minimum later-sample ALT reads for an emergence call.

--min-cp-delta 0.10
    Cellular-prevalence increase used for PyClone support.

--min-cp-prob 0.95
    Minimum approximate probability of exceeding --min-cp-delta.

--require-pyclone-support
    Require PyClone support for high_confidence_emergent.
```

## Outputs

Given:

```text
--out-prefix results/P001
```

the script writes:

```text
results/P001.comparisons.tsv
results/P001.emergent.tsv
results/P001.summary.tsv
```

### Main comparison output

Important fields include:

```text
patient_id
early_sample
late_sample
mutation_id

early_ref_counts
early_var_counts
early_depth
early_vaf
late_ref_counts
late_var_counts
late_depth
late_vaf
delta_vaf
direction

# Raw audited 2x2 cells
table_late_alt
table_late_ref
table_early_alt
table_early_ref

# Hybrid statistical test
test_method
test_p
test_q
test_log10_p
odds_ratio
chi_square_statistic
expected_late_alt
expected_late_ref
expected_early_alt
expected_early_ref
min_expected_count
total_contingency_count

# Emergence annotations
early_vaf_upper_bound
newly_observed
significant_increase
emergent
high_confidence_emergent
classification

# PyClone annotations
early_cellular_prevalence
late_cellular_prevalence
delta_cellular_prevalence
cp_increase_probability
pyclone_supported
```

`test_log10_p` is useful for extremely large read counts, where a very small ordinary floating-point p-value can underflow to zero.

## Classification labels

The `classification` column can contain values such as:

```text
emergent_newly_observed
emergent_low_level_baseline
emergent_by_read_counts_not_pyclone_supported
significant_increase_not_confidently_rare_at_baseline
newly_observed_not_significant
increased_not_significant
lower
equal
not_testable
```

Use the simpler `direction` column when the main question is only whether the mutation moved higher or lower.

## Run the tests

The package contains synthetic integration tests and statistical branch tests.

With the virtual environment activated:

```bash
python tests/test_emerging_mutations.py
```

Expected output:

```text
PASS: all tests passed
Validated: ALT/REF 2x2 construction, higher/lower/equal direction flag,
hybrid chi-square/Fisher dispatch, large-count numerical behavior, FDR,
emergence labels, PyClone gating, missing/zero-depth handling, and time ordering.
```

The tests specifically verify that the 2x2 table contains ALT and REF counts rather than ALT and total depth, and they exercise the chi-square, ordinary Fisher, large sparse hypergeometric-Fisher, and very-large-count numerical paths.
