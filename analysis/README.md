# Analysis scripts

- `revision_figures.R` — main feature-extraction and 15-pipeline ESMO analysis (patient-level bootstrap, paired comparisons, tables, figures)
- `tumor_length_agreement.R` — tumor-length agreement metrics
- `esmo_confusion_matrices_supplement.R` — per-method ESMO confusion matrices
- `esmo_kappa_severity_redesign.R` — reader/model agreement and error severity
- `llm_fe_repeatability_supplement.R` — two-run agreement audit
- `statistical_methods.R` — dependency-free implementations of the main estimands

Scripts read the de-identified study workbooks from `内部数据/prepared_data/` and `外部验证/prepared_data/` and write to `output/revision_figures/`; those inputs are not distributed. Seed 20260621; 2,000 patient-level bootstrap resamples; intention-to-diagnose scoring.
