# DecrowdTCR: Accounting for Memory Crowding in Single-Snapshot T-Cell Repertoires

Installable Python and R packages, a reproducible analysis pipeline, and a native R coauthor walkthrough for:

> **Accounting for memory crowding prioritizes antigen-driven T-cell clones from single repertoire snapshots**  
> Amir Asiaee<sup>1,*</sup>, Polina Bombina<sup>2</sup>, and Kevin R. Coombes<sup>2</sup>  
> <sup>1</sup>Department of Biostatistics, Vanderbilt University Medical Center, Nashville, TN, USA (`amir.asiaeetaheri@vumc.org`)  
> <sup>2</sup>Department of Biostatistics, Data Science, and Epidemiology, Georgia Cancer Center at Augusta University, Augusta, GA, USA

---

## Overview

In routine clinical sequencing of T-cell receptor β-chains (*TRB*), only a single post-exposure blood draw or tumor biopsy is typically available. Lifelong memory expansions (especially cytomegalovirus-driven clones) crowd the top abundance ranks of adult peripheral blood, displacing newly expanding antigen-specific T-cell clones to intermediate frequencies and breaking naive abundance ranking.

This repository separates **reproducible production code** from the **step-by-step coauthor walkthrough**:

1. **Reproducible Python Pipeline (`src/`, `scripts/`, `tests/`, `results/`):**
   - Paralog-canonical, singleton-invariant **dominant-clone concentration** $\Omega(R) = \log_{10}(\sum_{r=1}^{1000} \tilde{f}_r^2)$ across 560 healthy blood repertoires (485 unique donors aged 0.7–74.0 years) and 125 CMV-serotyped adults.
   - **DecrowdTCR** Proposition-1 Generative Bayes scorer combining each donor's unsupervised Pareto upper-tail decay index, donor-balanced truncated-normal MAP acute burst density, and a sign-constrained L2-regularized mark Bayes factor over null-calibrated sequence convergence and healthy-donor sharing (zero hand-picked weights).
   - Multi-cohort validation across yellow-fever vaccination (Pogorelyy UMI-RNA, DeWitt gDNA, donor S1 day-15 effector and 2-year NS4b-dextramer sorts), bundled and shared-shortlist ALICE comparisons using the available OLGA 1.3.0 scores, 64 external SARS-CoV-2 patients (nested 4-step ablation + Omer V-set and exact-key sensitivity), analytical Propositions 1–3, downsampling + Eberhardt HPV single-cell TILs, and public-repository curation audits.
2. **R Coauthor Walkthrough (`walkthrough-r/`):**
   - Four chained, self-contained **native R** R Markdown reports (`00_index.Rmd` through `03_depth_dilution_and_repository_hazards.Rmd`, rendered to `*.html`) using `data.table`, `ggplot2`, `sandwich`, `lmtest`, and `stats::optim(..., method = "L-BFGS-B")` with zero Python `reticulate` wrappers for core math or statistics.
   - Designed for code-savvy R users to inspect every formula, regression, paired Wilcoxon test, 4,000-draw cluster bootstrap, and theoretical curve directly in R.

---

## Public Dataset Accessions

All analyses use publicly deposited human *TRB* sequencing cohorts:

| Cohort / Dataset | Role in Study | Repository & Accession / DOI |
| :--- | :--- | :--- |
| **Rawat et al. (2026)** | Healthy lifespan atlas (n = 188 controls) + T1D age-confound audit | iReceptor ADC (`t1d-3.ireceptor.org`, `IR-T1D-000004`) |
| **Karakus et al. (2025)** | Lifespan atlas (n = 147), multi-year stability (16 donors / 61 draws), T1D audit | iReceptor ADC (`t1d-2.ireceptor.org`, `IR-T1D-000005`) |
| **Mitchell et al. (2022)** | Longitudinal healthy controls (n = 100 / 25 donors) + T1D audit | iReceptor ADC (`t1d-1.ireceptor.org`, `DOI:10.21417/AMM2022JCII`) |
| **Emerson et al. (2017)** | Adult lifespan atlas (n = 125, ages 1–74 y), CMV serostatus validation (59+ / 66−), gDNA null | VDJServer ADC (`emerson-2017-natgen`, `DOI:10.21417/B7001Z`) |
| **Pogorelyy et al. (2018)** | YF-17D twin UMI-RNA cohort (n = 6) + donor S1 day-15 FACS (`SRR7958117`) & 2-year NS4b dextramer (`SRR7958119`) | NCBI BioProject `PRJNA493983` |
| **DeWitt et al. (2015)** | Adult YF-17D gDNA longitudinal & day-14 CD38<sup>+</sup>HLA-DR<sup>+</sup> FACS (n = 9) | VDJServer ADC (`dewitt-2015-jvi`) |
| **Minervina et al. (2021)** | External adult COVID-19 UMI-RNA cohort (n = 2) + epitope tables | Zenodo `4065547`; GitHub `pogorely/Minervina_COVID` |
| **ImmuneCODE & Adaptive MIRA** | External multi-center COVID-19 gDNA cohorts (64 verified / 62 evaluable patients across ISB, NIH/NIAID, DLS, HUniv12Oct) + MIRA epitopes | AIRR Data Commons (`covid19-1.ireceptor.org` to `covid19-4.ireceptor.org`) |
| **Eberhardt et al. (2021)** | Shallow single-cell HPV<sup>+</sup> HNSCC PD-1<sup>+</sup>CD8<sup>+</sup> TIL biopsies (n = 6 biopsies, 3 patients) | AIRR Data Commons / ENA `PRJNA747292` |

---

## Directory Layout

```text
decrowd-tcr/
├── README.md
├── LICENSE                         # MIT license
├── environment.yml                 # Conda environment (Python + R)
├── requirements.txt                # Analysis and test dependencies
├── pyproject.toml                  # Python package and CLI installation
├── src/decrowdtcr/                 # Public API, CLI and frozen model checkpoints
├── r-package/decrowdtcr/           # Native R API, Python bridge, help and tests
├── Makefile                        # Build targets
├── run_all.sh                      # End-to-end Python pipeline wrapper
├── walkthrough-r/                  # Pure-R coauthor walkthrough (zero reticulate)
│   ├── 00_index.Rmd / .html        # Master index, two-layer math summary & crosswalk
│   ├── 01_lifespan_and_cmv_crowding.Rmd / .html
│   ├── 02_decrowdtcr_and_nested_ablation.Rmd / .html
│   ├── 03_depth_dilution_and_repository_hazards.Rmd / .html
│   └── derived/                    # Chained RDS artifacts (step01, step02)
├── src/bystander_ceiling/          # Core algorithms installed with decrowdtcr
├── scripts/
│   ├── 00_download_data.py         # Public accession downloader (--check-only supported)
│   ├── 01_preprocess.py            # 335-donor healthy sharing index builder
│   ├── 02_analyze.py               # Multi-cohort benchmarks, depth curves & theory checks
│   ├── 03_make_figures_tables.py   # Figure & table generator
│   └── audit_r1/                   # CMV construct, nested 4-step ablation, ALICE parity & Omer V-set scripts
├── tests/                          # Unit invariants & numerical integrity tests
├── results/                        # Compact derived CSV/JSON summary tables (< 2 MB)
└── figures/                        # Publication figures (Figures 1–5, PDF/PNG)
```

---

## Quick Start

### Score a single repertoire

Install the Python package from the deposit root. The installation includes the published yellow-fever checkpoints for all three V-gene units and all 15 training splits per unit.

```bash
python3 -m pip install .
```

```python
from decrowdtcr import compute_omega, plot_decrowd, score_repertoire
omega = compute_omega("snapshot.tsv")["omega_ceiling"]
ranked = score_repertoire("snapshot.tsv", assay="gdna")
fig, axes = plot_decrowd(ranked, top_n=25, out_path="diagnostic.pdf")
```

The same operations are available in the shell.

```bash
decrowdtcr omega snapshot.tsv --json
decrowdtcr score snapshot.tsv --assay gdna --out ranked.tsv --plot diagnostic.png --top-n 25
decrowdtcr score snapshot.tsv --assay rna --unit exact --top-k 750 --out ranked_exact.tsv
```

Install the R package from the deposit root, or use the GitHub command once the package is available on the repository's default branch.

```r
devtools::install_local("r-package/decrowdtcr")
# From GitHub: remotes::install_github("AsiaeeLab/decrowd-tcr", subdir = "r-package/decrowdtcr")
```

```r
library(decrowdtcr)
omega <- compute_omega("snapshot.tsv")$omega_ceiling
ranked <- score_repertoire("snapshot.tsv", assay = "gdna")
plot_decrowd(ranked, top_n = 25L, out_path = "diagnostic.pdf")
```

R computes concentration, tail rates, and scores for feature data frames natively. For raw sequence scoring, install the Python package above and the R package `reticulate`. If you have several Python environments, set `RETICULATE_PYTHON` to the installed interpreter before starting R, or pass its path as the `python` argument of `score_repertoire_py()`.

Supply **one repertoire at a time**, as an AIRR, ImmunoSEQ, MIGEC, MiXCR, or canonical clone table (CSV or TSV, optionally gzipped). Raw inputs are canonicalized before counting non-singletons. By default, the scorer standardizes abundance and fits the wave background within the repertoire, labels the output `self_calibrated`, and uses zero for unavailable healthy sharing counts. To use an external reference, pass `ref_cal` from `bystander_ceiling.build_reference_calibration` with matching clone unit and `k_core`, and the corresponding `healthy_idx`, to the Python API or R bridge. The published benchmark uses pre-extracted features.

For direct scoring, supply `z_core`, `syn_excess`, `nbr_excess`, `healthy_chronic_hits`, `log_naive_share`, and `noncanonical_outlier`. The output includes the four ablation scores, the ordinary donor tail estimate `alpha_R`, and the full score `decrowdtcr_score` in descending rank order. By default up to 1,500 clones enter the model. Other rows retain the benchmark value of `-1e6 + 0.01 * z_core`. The assay label records the input type. Both assays default to the pooled model.

The diagnostic compares the top picks by score and abundance within the candidate shortlist. Its second panel shows the full score, the donor abundance curve and clones with excess convergence. Pass `omega` to display a separately computed concentration. The R plot prints directly in a report and requires **ggplot2** plus **patchwork** or **gridExtra**.

### 1. Run the R Coauthor Walkthrough (Out-of-the-Box)

Compact derived tables are bundled in `results/`, so all four R reports knit immediately without downloading multi-gigabyte raw FASTQ/TSV archives:

```bash
cd walkthrough-r
R CMD INSTALL ../r-package/decrowdtcr
Rscript -e '
for (f in c("01_lifespan_and_cmv_crowding.Rmd",
            "02_decrowdtcr_and_nested_ablation.Rmd",
            "03_depth_dilution_and_repository_hazards.Rmd",
            "00_index.Rmd")) {
  rmarkdown::render(f)
}
'
```

### 2. Refit the current analysis

Run the following from the deposit root. The default analysis refits all three clone units from the numeric candidate and outer-fold training inputs in `inputs/prop1/`. The figure script uses the resulting tables. The raw-data reconstruction tools require archived calibration libraries, molecule counts and the upstream MIGEC/ALICE outputs. The numeric replay starts after those inputs were prepared.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 scripts/02_analyze.py
python3 scripts/03_make_figures_tables.py
python3 verify_numbers.py
python3 -m pytest -q tests
```

The native R refits read `inputs/prop1/shortlist_{subfamily,omer,exact}.rds`. Each is the data frame from the corresponding `scripts/prop1_bayes/export_r_inputs.py` CSV export, saved with `saveRDS(as.data.frame(data.table::fread(csv)), path, compress = "xz")`. Historical Gate 0, Phase 1, depth and theory analyses can be selected explicitly with the Python analysis script's --only option. The current checkpoints, integer hits, signed-rank tests and permutation totals are in results/prop1_bayes/.

## License

MIT License (see `LICENSE`).
