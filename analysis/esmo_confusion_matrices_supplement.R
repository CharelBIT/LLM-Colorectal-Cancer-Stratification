#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(svglite)
  library(ragg)
  library(scales)
  library(stringr)
})

set.seed(20260621)

required_packages <- c("dplyr", "tidyr", "ggplot2", "svglite", "ragg", "scales", "stringr")
missing_packages <- required_packages[
  !vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)
]
if (length(missing_packages) > 0) {
  stop("Missing required R packages: ", paste(missing_packages, collapse = ", "))
}

root_dir <- normalizePath(getwd(), mustWork = TRUE)
out_dir <- file.path(root_dir, "output", "revision_figures")
fig_dir <- file.path(out_dir, "figures")
src_dir <- file.path(out_dir, "source_data")
qa_dir <- file.path(out_dir, "qa")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(src_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(qa_dir, recursive = TRUE, showWarnings = FALSE)

palette_contract <- c(
  neutral_dark = "#272727",
  neutral_mid = "#767676",
  neutral_light = "#D8D8D8",
  signal_blue = "#0F4D92",
  signal_blue_mid = "#8AAFD6",
  signal_blue_light = "#F2F6FA"
)
pc <- function(name) unname(palette_contract[name])

theme_nature_contract <- function(base_size = 6.2, base_family = "Helvetica") {
  theme_classic(base_size = base_size, base_family = base_family) +
    theme(
      axis.line = element_line(linewidth = 0.28, colour = "black"),
      axis.ticks = element_line(linewidth = 0.24, colour = "black"),
      axis.title = element_text(size = base_size),
      axis.text = element_text(size = base_size - 0.55, colour = "black"),
      legend.title = element_text(size = base_size - 0.2),
      legend.text = element_text(size = base_size - 0.45),
      strip.text = element_text(size = base_size - 0.15, face = "bold"),
      strip.background = element_rect(fill = "white", colour = "black", linewidth = 0.22),
      plot.title = element_text(size = base_size + 1.0, face = "bold"),
      plot.subtitle = element_text(size = base_size - 0.15, colour = pc("neutral_mid")),
      panel.grid = element_blank(),
      plot.margin = margin(5, 5, 5, 5)
    )
}
theme_set(theme_nature_contract())

save_pub_r <- function(plot, filename, width_mm = 183, height_mm = 245, dpi = 600) {
  w <- width_mm / 25.4
  h <- height_mm / 25.4

  svglite::svglite(paste0(filename, ".svg"), width = w, height = h)
  print(plot)
  dev.off()

  grDevices::pdf(paste0(filename, ".pdf"), width = w, height = h, family = "Helvetica", useDingbats = FALSE)
  print(plot)
  dev.off()

  ragg::agg_tiff(paste0(filename, ".tiff"), width = w, height = h, units = "in", res = dpi)
  print(plot)
  dev.off()

  ragg::agg_png(paste0(filename, ".png"), width = w, height = h, units = "in", res = dpi)
  print(plot)
  dev.off()
}

write_csv_utf8 <- function(x, path) {
  write.csv(x, path, row.names = FALSE, fileEncoding = "UTF-8", na = "")
}

normalize_patient_id <- function(x) {
  stringr::str_remove(as.character(x), "\\.[^.]*$")
}

standardize_risk <- function(x) {
  x <- as.character(x)
  x <- stringr::str_squish(x)
  x[x == "" | stringr::str_to_lower(x) %in% c("na", "n/a", "nan", "none", "null")] <- NA_character_
  dplyr::case_when(
    x %in% c("低", "低风险", "Low", "low", "LOW") ~ "低",
    x %in% c("中", "中风险", "Intermediate", "intermediate", "INTERMEDIATE", "Medium", "medium") ~ "中",
    x %in% c("高", "高风险", "High", "high", "HIGH") ~ "高",
    TRUE ~ NA_character_
  )
}

method_map <- tibble::tibble(
  method_key = c(
    "qwen3_direct", "dsr1_direct", "reasoner_direct",
    "qwen3_rule", "dsr1_rule", "reasoner_rule",
    "qwen3_to_qwen3", "qwen3_to_dsr1", "qwen3_to_reasoner",
    "dsr1_to_qwen3", "dsr1_to_dsr1", "dsr1_to_reasoner",
    "reasoner_to_qwen3", "reasoner_to_dsr1", "reasoner_to_reasoner"
  ),
  method_label_plot = c(
    "Qwen direct", "DS-R1 direct", "DS-R direct",
    "FE-Qwen + rule", "FE-DS-R1 + rule", "FE-DS-R + rule",
    "Qwen -> Qwen", "Qwen -> DS-R1", "Qwen -> DS-R",
    "DS-R1 -> Qwen", "DS-R1 -> DS-R1", "DS-R1 -> DS-R",
    "DS-R -> Qwen", "DS-R -> DS-R1", "DS-R -> DS-R"
  ),
  method_family_plot = c(
    rep("Direct", 3),
    rep("Feature + rule", 3),
    rep("Two-stage", 9)
  )
)

risk_levels_cn <- c("低", "中", "高")
truth_levels <- c("High", "Intermediate", "Low")
pred_levels <- c("Low", "Intermediate", "High", "Missing/invalid")
risk_to_label <- c("低" = "Low", "中" = "Intermediate", "高" = "High")

risk_cases <- read.csv(
  file.path(src_dir, "risk_case_predictions.csv"),
  check.names = FALSE,
  fileEncoding = "UTF-8-BOM"
) |>
  mutate(
    patient_id = as.character(patient_id),
    patient_id_norm = normalize_patient_id(patient_id),
    truth = standardize_risk(truth),
    pred = standardize_risk(pred)
  )

external_exclusions <- read.csv(
  file.path(src_dir, "external_low_quality_report_exclusions_20_13_7_11.csv"),
  check.names = FALSE,
  fileEncoding = "UTF-8-BOM"
)
external_exclusion_ids <- unique(normalize_patient_id(external_exclusions$patient_id))

confusion_cases <- risk_cases |>
  filter(method_key %in% method_map$method_key) |>
  filter(!(cohort == "External" & patient_id_norm %in% external_exclusion_ids)) |>
  left_join(method_map, by = "method_key") |>
  mutate(
    cohort = factor(cohort, levels = c("Internal", "External")),
    method_label_plot = factor(method_label_plot, levels = method_map$method_label_plot),
    method_family_plot = factor(method_family_plot, levels = c("Direct", "Feature + rule", "Two-stage")),
    truth_display = factor(unname(risk_to_label[truth]), levels = truth_levels),
    pred_display = factor(ifelse(is.na(pred), "Missing/invalid", unname(risk_to_label[pred])), levels = pred_levels)
  )

case_counts <- confusion_cases |>
  count(cohort, method_key, name = "n")
if (!all(case_counts$n[case_counts$cohort == "Internal"] == 195L) ||
    !all(case_counts$n[case_counts$cohort == "External"] == 177L)) {
  stop("Cohort/method n check failed after external exclusions.")
}

confusion_source <- confusion_cases |>
  count(cohort, method_key, method_label_plot, method_family_plot, truth_display, pred_display, name = "n") |>
  complete(
    cohort = factor(c("Internal", "External"), levels = c("Internal", "External")),
    method_key = method_map$method_key,
    truth_display = factor(truth_levels, levels = truth_levels),
    pred_display = factor(pred_levels, levels = pred_levels),
    fill = list(n = 0)
  ) |>
  left_join(method_map, by = "method_key", suffix = c("", ".map")) |>
  mutate(
    method_label_plot = coalesce(as.character(method_label_plot), method_label_plot.map),
    method_family_plot = coalesce(as.character(method_family_plot), method_family_plot.map),
    method_label_plot = factor(method_label_plot, levels = method_map$method_label_plot),
    method_family_plot = factor(method_family_plot, levels = c("Direct", "Feature + rule", "Two-stage"))
  ) |>
  group_by(cohort, method_key, method_label_plot, truth_display) |>
  mutate(
    row_total = sum(n),
    row_percent = ifelse(row_total > 0, n / row_total, 0),
    label = ifelse(n > 0, paste0(n, "\n", scales::percent(row_percent, accuracy = 1)), ""),
    label_colour = ifelse(row_percent >= 0.55, "white", pc("neutral_dark"))
  ) |>
  ungroup() |>
  arrange(cohort, method_label_plot, truth_display, pred_display)

confusion_plot <- function(df, title, subtitle) {
  df |>
    ggplot(aes(x = pred_display, y = truth_display, fill = row_percent)) +
    geom_tile(colour = "white", linewidth = 0.22) +
    geom_text(aes(label = label, colour = label_colour), size = 1.75, lineheight = 0.86, family = "Helvetica") +
    facet_wrap(~ method_label_plot, ncol = 3) +
    scale_fill_gradient(
      low = pc("signal_blue_light"),
      high = pc("signal_blue"),
      labels = percent,
      limits = c(0, 1),
      name = "Row %"
    ) +
    scale_colour_identity() +
    coord_fixed() +
    labs(
      x = "Predicted ESMO risk class",
      y = "Reference ESMO risk class",
      title = title,
      subtitle = subtitle
    ) +
    theme(
      legend.position = "bottom",
      legend.key.width = grid::unit(15, "mm"),
      axis.text.x = element_text(angle = 35, hjust = 1, vjust = 1, size = 5.0),
      axis.text.y = element_text(size = 5.1),
      axis.title.x = element_text(margin = margin(t = 4)),
      axis.title.y = element_text(margin = margin(r = 4)),
      strip.text = element_text(size = 5.7, face = "bold"),
      panel.spacing = grid::unit(1.7, "mm")
    )
}

internal_plot <- confusion_plot(
  confusion_source |> filter(cohort == "Internal"),
  "Internal ESMO confusion matrices",
  "Fifteen LLM pipelines; Missing/invalid predictions retained as a separate prediction class; n=195 per method"
)

external_plot <- confusion_plot(
  confusion_source |> filter(cohort == "External"),
  "External ESMO confusion matrices",
  "Fifteen LLM pipelines after locked 45-case low-quality report exclusion; Missing/invalid retained; n=177 per method"
)

save_pub_r(internal_plot, file.path(fig_dir, "SupFig_ESMO_confusion_internal"), width_mm = 183, height_mm = 245)
save_pub_r(external_plot, file.path(fig_dir, "SupFig_ESMO_confusion_external"), width_mm = 183, height_mm = 245)

write_csv_utf8(confusion_source, file.path(src_dir, "SupFig_ESMO_confusion_matrices_source_data.csv"))
write_csv_utf8(confusion_source |> filter(cohort == "Internal"), file.path(src_dir, "SupFig_ESMO_confusion_internal_source_data.csv"))
write_csv_utf8(confusion_source |> filter(cohort == "External"), file.path(src_dir, "SupFig_ESMO_confusion_external_source_data.csv"))
write_csv_utf8(confusion_cases, file.path(src_dir, "SupFig_ESMO_confusion_case_source_data.csv"))

qa_lines <- c(
  "# Supplementary ESMO confusion matrices QA",
  "",
  "Core conclusion: case-level ESMO agreement patterns and missing/invalid outputs are visible for all 15 LLM pipelines in internal and external cohorts.",
  "Figure archetype: quantitative grid.",
  "Backend: R/ggplot2 only.",
  "Panels: two standalone supplementary figures, one internal and one external.",
  "Methods: 3 direct pipelines, 3 feature-extraction + deterministic-rule pipelines, and 9 two-stage pipelines.",
  "Rows are reference ESMO risk categories; columns are predicted ESMO categories, including Missing/invalid.",
  "Tile fill is row-normalized percentage; labels show count and row percentage.",
  "Internal cohort: n=195 per method.",
  "External cohort: locked 45-case low-quality raw-report exclusion applied; n=177 per method.",
  "",
  "## Output files",
  "figures/SupFig_ESMO_confusion_internal.{svg,pdf,tiff,png}",
  "figures/SupFig_ESMO_confusion_external.{svg,pdf,tiff,png}",
  "",
  "## Source data",
  "source_data/SupFig_ESMO_confusion_matrices_source_data.csv",
  "source_data/SupFig_ESMO_confusion_internal_source_data.csv",
  "source_data/SupFig_ESMO_confusion_external_source_data.csv",
  "source_data/SupFig_ESMO_confusion_case_source_data.csv"
)
writeLines(qa_lines, file.path(qa_dir, "SupFig_ESMO_confusion_matrices_QA.md"), useBytes = TRUE)

message("Supplementary ESMO confusion matrices written to: ", fig_dir)
