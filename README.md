# Data and code for: Density–nitrogen responses and genotype context in maize: a contrast-based meta-analysis of predominantly Chinese studies

Public data and analysis code accompanying the meta-analysis of maize yield
responses to plant density and nitrogen (N) intensification, including the
incremental nitrogen productivity (INP) metric.

The repository contains analysis data derived exclusively from published
studies (all cited in the manuscript and in the study inventory), derived
contrast tables, and the analysis scripts. No unpublished original data are
included.

## Repository contents

| Path | Description |
|---|---|
| `data/maize_density_nitrogen_workbook.xlsx` | Source workbook: a verified secondary compilation extracted and harmonized from published studies (64 studies; 589 treatment arms; 128 control arms; 24 countries). Three linked sheets: study metadata, treatment arms, control arms. |
| `data/arms_clean.csv` | Cleaned arm-level dataset (717 arms) after unit harmonization, thousands-separator repair, and SD reconstruction/imputation (see `results/cleaning_summary.json`). |
| `data/density_contrasts.csv` | 196 within-study density contrasts from 14 studies, reconstructed against agronomically matched baselines, with arm IDs enabling reconstruction of the shared-arm covariance structure. |
| `data/nitrogen_contrasts.csv` | 175 within-study nitrogen contrasts from 9 studies, with per-contrast INP values. |
| `data/study_inventory.csv` | Per-study screening log and inventory for all 64 workbook studies: bibliographic record, country, model membership, contrast counts, and screening status (candidate / contrast contributor / excluded). |
| `results/results_summary.json` | Pooled estimates, heterogeneity statistics, Egger tests, leave-one-study-out ranges, complete-case sensitivity, Pareto window audit, and software versions. |
| `results/cleaning_summary.json` | Data-cleaning audit (imputation counts, unit rescaling counts, excluded records). |
| `results/tables/*.csv` | Subgroup summaries (with Q/I²/τ²), model coefficients, complete leave-one-study-out tables, and density–N cell summaries with INP confidence intervals. |
| `scripts/run_analysis.py` | Full analysis pipeline: contrast reconstruction with shared-arm covariance, within-study GLS aggregation, DerSimonian–Laird synthesis, WLS meta-regressions with study-clustered robust SEs, Egger tests, leave-one-study-out and complete-case sensitivity analyses, and all manuscript figures. |

In `data/arms_clean.csv`, the `note` column preserves the original Chinese
data-extraction notes recorded while compiling the workbook. These notes
document how each dispersion value was obtained from the source paper (for
example, "SD estimated from the LSD in Table 4" or "2015 N0 yield") and are
kept verbatim to maintain faithful provenance.

## Reproducibility

```bash
pip install pandas numpy scipy statsmodels matplotlib seaborn openpyxl
python scripts/run_analysis.py
```

Run from the repository root with Python 3.11 or later. Developed and tested
with Python 3.14.4, pandas 3.1.0, numpy 2.5.4, scipy 1.18.1, statsmodels
0.15.0, matplotlib 3.11.2 and seaborn 0.13.2; exact versions are recorded in
`results/results_summary.json` (key `software`). The pipeline reads
`data/*.xlsx`, regenerates the contrast tables, all results, and the
manuscript figures in `output/` (created on run).

## Provenance and attribution

The source workbook is a harmonized secondary extraction from peer-reviewed
publications; every contributing study is cited in the manuscript's reference
list and identified in `data/study_inventory.csv` (authors, year, title,
journal, DOI). When reusing the arm-level or contrast data, please cite the
corresponding primary studies.

## License

- Data (`data/`, `results/`): [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Code (`scripts/`): [MIT](LICENSE)

## Citation

If you use this dataset or code, please cite the accompanying manuscript and
this repository (a versioned DOI is available via the Zenodo–GitHub
integration; use the release tagged `v1.0`).
