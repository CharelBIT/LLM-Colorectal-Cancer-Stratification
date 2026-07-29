# Revised analysis code

This directory contains the analyses used for the revised manuscript. Patient-level inputs are not distributed.

## Main scripts

| Script | Purpose |
|---|---|
| `revision_figures.R` | Main feature-extraction and 15-pipeline ESMO analysis, patient-level bootstrap, paired comparisons, tables, and figures |
| `tumor_length_agreement.R` | Continuous tumor-length agreement, availability, errors, CCC, and Bland-Altman summaries |
| `esmo_confusion_matrices_supplement.R` | Per-method ESMO confusion matrices |
| `esmo_kappa_severity_redesign.R` | Reader/model pairwise agreement and ordinal error severity |
| `llm_fe_repeatability_supplement.R` | Two-run feature-extraction input audit and exact repeatability |
| `statistical_methods.R` | Dependency-free reference implementations of the principal estimands |
| `test_statistical_methods.R` | Synthetic checks for the reference implementations |

## Expected private layout

The study scripts are executed from the repository root and expect the locked, de-identified study workbooks under:

```text
内部数据/prepared_data/
外部验证/prepared_data/
```

The main analysis reads cohort-specific ground truth (`FE_GT_encode.xlsx`, `ESMO_GT.xlsx`) and the prespecified model-output workbooks. The repeatability script additionally reads first- and second-run feature-extraction files. Reader analyses use the four locked reader-study workbooks. Filenames are intentionally retained in the study scripts to make the mapping to archived analysis inputs auditable.

Generated material is written below `output/revision_figures/`, including figures, source-data tables, manuscript tables, and QA/session-information files. These paths are ignored by Git.

## Analysis contract

- Seed: `20260621`.
- Bootstrap resamples: 2,000 at the patient level.
- Primary analysis: intention-to-diagnose; invalid/missing outputs count as incorrect.
- Risk-class order: low, intermediate, high.
- Primary risk metric: macro-F1, supplemented by accuracy, weighted F1, class-specific metrics, and failure rate.
- Paired comparison: paired bootstrap difference and exact McNemar test; Holm adjustment within cohort.
- Repeatability: exact match after pairing by patient identifier, with a separate same-input text audit.

Run the dependency-free checks with:

```bash
Rscript analysis/test_statistical_methods.R
```

Run the complete study analysis only after mounting the authorized private inputs:

```bash
Rscript analysis/revision_figures.R
Rscript analysis/tumor_length_agreement.R
Rscript analysis/esmo_confusion_matrices_supplement.R
Rscript analysis/esmo_kappa_severity_redesign.R
Rscript analysis/llm_fe_repeatability_supplement.R
```

Do not substitute public or synthetic inputs when reporting the manuscript's numerical results.
