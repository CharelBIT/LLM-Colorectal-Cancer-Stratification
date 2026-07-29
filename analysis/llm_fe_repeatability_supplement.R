#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(readxl)
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(patchwork)
  library(svglite)
  library(ragg)
  library(scales)
  library(stringr)
})

required_packages <- c(
  "readxl", "dplyr", "tidyr", "ggplot2", "patchwork",
  "svglite", "ragg", "scales", "stringr"
)
missing_packages <- required_packages[
  !vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)
]
if (length(missing_packages) > 0) {
  stop("Missing required R packages: ", paste(missing_packages, collapse = ", "))
}

root_dir <- normalizePath(getwd(), mustWork = TRUE)
out_dir <- file.path(root_dir, "output", "revision_figures")
fig_dir <- file.path(out_dir, "figures")
table_dir <- file.path(out_dir, "tables")
source_dir <- file.path(out_dir, "source_data")
qa_dir <- file.path(out_dir, "qa")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(table_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(source_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(qa_dir, recursive = TRUE, showWarnings = FALSE)

baseline_source_path <- file.path(source_dir, "supplementary_baseline_source_cases.csv")
if (!file.exists(baseline_source_path)) {
  stop("Locked cohort source is missing: ", baseline_source_path)
}

model_files <- tibble::tribble(
  ~cohort, ~model_key, ~model, ~first_path, ~second_path,
  "Internal", "qwen3", "Qwen3-8B",
  file.path(root_dir, "内部数据", "prepared_data", "FE_qwen3_encode.xlsx"),
  file.path(root_dir, "内部数据", "prepared_data", "FE_qwen3_chatoffline_second.xlsx"),
  "Internal", "dsr1", "DeepSeek-R1-8B",
  file.path(root_dir, "内部数据", "prepared_data", "FE_dsr1_encode.xlsx"),
  file.path(root_dir, "内部数据", "prepared_data", "FE_dsr1_second.xlsx"),
  "Internal", "reasoner", "DeepSeek-Reasoner",
  file.path(root_dir, "内部数据", "prepared_data", "FE_reasoner_encode.xlsx"),
  file.path(root_dir, "内部数据", "prepared_data", "FE_reasoner_second.xlsx"),
  "External", "qwen3", "Qwen3-8B",
  file.path(root_dir, "外部验证", "prepared_data", "FE_qwen3_encode.xlsx"),
  file.path(root_dir, "外部验证", "prepared_data", "FE_qwen3_second.xlsx"),
  "External", "dsr1", "DeepSeek-R1-8B",
  file.path(root_dir, "外部验证", "prepared_data", "FE_dsr1_encode.xlsx"),
  file.path(root_dir, "外部验证", "prepared_data", "FE_dsr1_second.xlsx"),
  "External", "reasoner", "DeepSeek-Reasoner",
  file.path(root_dir, "外部验证", "prepared_data", "FE_reasoner_encode.xlsx"),
  file.path(root_dir, "外部验证", "prepared_data", "FE_reasoner_second.xlsx")
)

missing_inputs <- unique(c(
  model_files$first_path[!file.exists(model_files$first_path)],
  model_files$second_path[!file.exists(model_files$second_path)]
))
if (length(missing_inputs) > 0) {
  stop("Missing model workbooks: ", paste(missing_inputs, collapse = "; "))
}

qwen_parse_audit_path <- file.path(
  root_dir, "output", "revision_figures", "source_data", "FE_qwen3_chatoffline_parse_audit.csv"
)
if (!file.exists(qwen_parse_audit_path)) {
  stop("Missing Qwen ChatOffline parse audit: ", qwen_parse_audit_path)
}
qwen_parse_audit <- read.csv(
  qwen_parse_audit_path,
  check.names = FALSE,
  fileEncoding = "UTF-8",
  stringsAsFactors = FALSE
)
qwen_parse_counts <- qwen_parse_audit |>
  count(parse_status, name = "n")
if (
  nrow(qwen_parse_audit) != 195L ||
    sum(qwen_parse_counts$n[qwen_parse_counts$parse_status == "missing_final_json"]) != 5L ||
    sum(qwen_parse_counts$n[qwen_parse_counts$parse_status == "repaired_fullwidth_colon"]) != 2L
) {
  stop("Unexpected Qwen ChatOffline parse audit counts")
}

feature_map <- tibble::tribble(
  ~feature_key, ~table_label, ~plot_label,
  "肿瘤的位置", "Tumor level", "Tumor\nlevel",
  "肿瘤累及长度", "Tumor length", "Tumor\nlength",
  "肿瘤浸润深度", "Invasion depth", "Invasion\ndepth",
  "直肠系膜内淋巴结评估", "Mesorectal LN", "Mesorectal\nLN",
  "直肠系膜外淋巴结评估", "Extramesorectal LN", "Extramesorectal\nLN",
  "CRM受累情况", "CRM", "CRM",
  "EMVI受累情况", "EMVI", "EMVI"
)
feature_columns <- feature_map$feature_key

normalize_patient_id <- function(x) {
  x <- stringr::str_trim(as.character(x))
  stringr::str_remove(x, "\\.[^.]*$")
}

canonical_value <- function(x) {
  value <- stringr::str_trim(as.character(x))
  none_mask <- is.na(x) | value == "" | stringr::str_to_lower(value) %in% c(
    "none", "na", "n/a", "nan", "null"
  )
  numeric_value <- suppressWarnings(as.numeric(value))
  result <- value
  numeric_mask <- !none_mask & !is.na(numeric_value)
  result[numeric_mask] <- sprintf("%.12g", numeric_value[numeric_mask])
  result[none_mask] <- "None"
  result
}

normalize_report <- function(x) {
  x <- as.character(x)
  x[is.na(x)] <- ""
  x <- stringr::str_replace_all(x, "[\\r\\n\\t\\u3000]+", " ")
  stringr::str_squish(x)
}

read_encoded <- function(path) {
  data <- readxl::read_excel(path, col_types = "text")
  required <- c("patient_id", "Report", feature_columns)
  missing <- setdiff(required, names(data))
  if (length(missing) > 0) {
    stop(basename(path), " is missing columns: ", paste(missing, collapse = ", "))
  }
  data |>
    mutate(
      patient_id = as.character(patient_id),
      patient_id_norm = normalize_patient_id(patient_id),
      Report = as.character(Report)
    ) |>
    select(patient_id, patient_id_norm, Report, all_of(feature_columns))
}

baseline_source <- read.csv(
  baseline_source_path,
  check.names = FALSE,
  fileEncoding = "UTF-8-BOM",
  stringsAsFactors = FALSE
) |>
  transmute(
    cohort = as.character(cohort),
    patient_id_norm = normalize_patient_id(patient_id_norm)
  ) |>
  distinct()

locked_counts <- baseline_source |>
  count(cohort, name = "n")
if (
  locked_counts$n[locked_counts$cohort == "Internal"] != 195L ||
    locked_counts$n[locked_counts$cohort == "External"] != 177L
) {
  stop(
    "Unexpected locked cohort sizes: ",
    paste(paste0(locked_counts$cohort, "=", locked_counts$n), collapse = ", ")
  )
}

paired_cells <- vector("list", nrow(model_files))
pairing_audit <- vector("list", nrow(model_files))
report_mismatch_cases <- vector("list", nrow(model_files))

for (index in seq_len(nrow(model_files))) {
  task <- model_files[index, ]
  first <- read_encoded(task$first_path)
  second <- read_encoded(task$second_path)
  eligible_ids <- baseline_source |>
    filter(cohort == task$cohort) |>
    pull(patient_id_norm)

  if (anyDuplicated(first$patient_id_norm) || anyDuplicated(second$patient_id_norm)) {
    stop(task$cohort, " / ", task$model, ": duplicate patient_id after normalization")
  }

  missing_first <- setdiff(eligible_ids, first$patient_id_norm)
  missing_second <- setdiff(eligible_ids, second$patient_id_norm)
  if (length(missing_first) > 0 || length(missing_second) > 0) {
    stop(
      task$cohort, " / ", task$model,
      ": locked cases missing from first/second run (",
      length(missing_first), "/", length(missing_second), ")"
    )
  }

  first_locked <- first |>
    filter(patient_id_norm %in% eligible_ids) |>
    arrange(match(patient_id_norm, eligible_ids))
  second_locked <- second |>
    filter(patient_id_norm %in% eligible_ids) |>
    arrange(match(patient_id_norm, eligible_ids))

  reports_exact_match <- as.character(first_locked$Report) == as.character(second_locked$Report)
  reports_exact_match[is.na(reports_exact_match)] <- FALSE
  reports_match <- normalize_report(first_locked$Report) == normalize_report(second_locked$Report)
  if (!all(reports_match)) {
    report_mismatch_cases[[index]] <- tibble::tibble(
      cohort = task$cohort,
      model = task$model,
      patient_id_norm = first_locked$patient_id_norm[!reports_match],
      first_chars = nchar(normalize_report(first_locked$Report[!reports_match])),
      second_chars = nchar(normalize_report(second_locked$Report[!reports_match]))
    )
    message(
      task$cohort, " / ", task$model, ": retaining ", sum(!reports_match),
      " ID-matched cases with non-identical supplied Report text; see pairing audit."
    )
  } else {
    report_mismatch_cases[[index]] <- tibble::tibble(
      cohort = character(), model = character(), patient_id_norm = character(),
      first_chars = integer(), second_chars = integer()
    )
  }

  first_long <- first_locked |>
    select(patient_id_norm, all_of(feature_columns)) |>
    pivot_longer(
      cols = all_of(feature_columns),
      names_to = "feature_key",
      values_to = "first_raw"
    )
  second_long <- second_locked |>
    select(patient_id_norm, all_of(feature_columns)) |>
    pivot_longer(
      cols = all_of(feature_columns),
      names_to = "feature_key",
      values_to = "second_raw"
    )

  paired <- first_long |>
    inner_join(second_long, by = c("patient_id_norm", "feature_key")) |>
    mutate(
      cohort = task$cohort,
      model_key = task$model_key,
      model = task$model,
      first_value = canonical_value(first_raw),
      second_value = canonical_value(second_raw),
      exact_match = first_value == second_value
    ) |>
    select(
      cohort, model_key, model, patient_id_norm, feature_key,
      first_value, second_value, exact_match
    )

  expected_rows <- length(eligible_ids) * length(feature_columns)
  if (nrow(paired) != expected_rows) {
    stop(task$cohort, " / ", task$model, ": expected ", expected_rows, " paired cells, found ", nrow(paired))
  }

  paired_cells[[index]] <- paired
  pairing_audit[[index]] <- tibble::tibble(
    cohort = task$cohort,
    model = task$model,
    locked_n = length(eligible_ids),
    first_rows = nrow(first),
    second_rows = nrow(second),
    paired_n = nrow(first_locked),
    report_format_mismatches = sum(!reports_exact_match),
    report_mismatches = sum(!reports_match),
    report_identical_n = sum(reports_match),
    report_identical_percent = 100 * mean(reports_match),
    paired_feature_cells = nrow(paired)
  )
}

paired_cells <- bind_rows(paired_cells)
pairing_audit <- bind_rows(pairing_audit)
report_mismatch_cases <- bind_rows(report_mismatch_cases)

feature_summary <- paired_cells |>
  group_by(cohort, model_key, model, feature_key) |>
  summarise(
    n_agree = sum(exact_match),
    n_total = n(),
    agreement_percent = 100 * n_agree / n_total,
    .groups = "drop"
  ) |>
  left_join(feature_map, by = "feature_key")

overall_summary <- paired_cells |>
  group_by(cohort, model_key, model) |>
  summarise(
    n_agree = sum(exact_match),
    n_total = n(),
    agreement_percent = 100 * n_agree / n_total,
    .groups = "drop"
  ) |>
  mutate(
    feature_key = "Overall",
    table_label = "Overall",
    plot_label = "Overall"
  )

heatmap_source <- bind_rows(feature_summary, overall_summary) |>
  mutate(
    cohort = factor(cohort, levels = c("Internal", "External")),
    model = factor(model, levels = c("Qwen3-8B", "DeepSeek-R1-8B", "DeepSeek-Reasoner")),
    table_label = factor(
      table_label,
      levels = c(feature_map$table_label, "Overall")
    ),
    plot_label = factor(
      plot_label,
      levels = c(feature_map$plot_label, "Overall")
    ),
    display = sprintf("%d/%d (%.1f%%)", n_agree, n_total, agreement_percent),
    tile_label = sprintf("%.1f%%", agreement_percent),
    is_overall = feature_key == "Overall"
  )

case_counts <- pairing_audit |>
  select(cohort, model, N = locked_n)

table_output <- heatmap_source |>
  mutate(
    cohort = as.character(cohort),
    model = as.character(model),
    table_label = as.character(table_label)
  ) |>
  select(cohort, model, table_label, display) |>
  pivot_wider(names_from = table_label, values_from = display) |>
  left_join(case_counts, by = c("cohort", "model")) |>
  mutate(
    cohort = factor(cohort, levels = c("Internal", "External")),
    model = factor(model, levels = c("Qwen3-8B", "DeepSeek-R1-8B", "DeepSeek-Reasoner"))
  ) |>
  arrange(cohort, model) |>
  select(
    Cohort = cohort,
    Model = model,
    N,
    all_of(feature_map$table_label),
    Overall
  ) |>
  mutate(
    Cohort = as.character(Cohort),
    Model = as.character(Model)
  )

case_source_path <- file.path(source_dir, "SuppFig_LLM_FE_test_retest_agreement_case_source.csv")
heatmap_source_path <- file.path(source_dir, "SuppFig_LLM_FE_test_retest_agreement_source_data.csv")
table_csv_path <- file.path(table_dir, "SuppTable_LLM_FE_test_retest_agreement.csv")
table_rtf_path <- file.path(table_dir, "SuppTable_LLM_FE_test_retest_agreement.rtf")
pairing_audit_path <- file.path(source_dir, "SuppTable_LLM_FE_test_retest_pairing_audit.csv")
report_mismatch_path <- file.path(source_dir, "SuppTable_LLM_FE_test_retest_report_mismatch_cases.csv")
figure_base <- file.path(fig_dir, "SuppFig_LLM_FE_test_retest_agreement")
qa_path <- file.path(qa_dir, "Supp_LLM_FE_test_retest_agreement_QA.md")

write.csv(paired_cells, case_source_path, row.names = FALSE, fileEncoding = "UTF-8", na = "")
write.csv(
  heatmap_source |>
    mutate(across(where(is.factor), as.character)) |>
    select(cohort, model, feature_key, table_label, n_agree, n_total, agreement_percent),
  heatmap_source_path,
  row.names = FALSE,
  fileEncoding = "UTF-8",
  na = ""
)
write.csv(table_output, table_csv_path, row.names = FALSE, fileEncoding = "UTF-8", na = "")
write.csv(pairing_audit, pairing_audit_path, row.names = FALSE, fileEncoding = "UTF-8", na = "")
write.csv(report_mismatch_cases, report_mismatch_path, row.names = FALSE, fileEncoding = "UTF-8", na = "")

rtf_escape <- function(x) {
  x <- gsub("\\\\", "\\\\\\\\", as.character(x))
  x <- gsub("\\{", "\\\\{", x)
  gsub("\\}", "\\\\}", x)
}

rtf_row <- function(values, widths, bold = FALSE, top = FALSE, bottom = FALSE) {
  positions <- cumsum(widths)
  cell_definitions <- paste0(
    if (top) "\\clbrdrt\\brdrs\\brdrw18" else "",
    if (bottom) "\\clbrdrb\\brdrs\\brdrw18" else "",
    "\\clvertalc\\cellx", positions,
    collapse = ""
  )
  cells <- vapply(
    values,
    function(value) paste0(
      "\\pard\\intbl\\qc\\f0\\fs14 ",
      if (bold) "\\b " else "",
      rtf_escape(value),
      if (bold) "\\b0" else "",
      "\\cell\n"
    ),
    character(1)
  )
  paste0(
    "\\trowd\\trgaph45\\trleft0\\trautofit0",
    cell_definitions,
    "\n",
    paste0(cells, collapse = ""),
    "\\row\n"
  )
}

rtf_headers <- names(table_output)
rtf_widths <- c(920, 1420, 420, rep(1170, 7), 1420)
rtf_lines <- c(
  "{\\rtf1\\ansi\\deff0{\\fonttbl{\\f0 Helvetica;}}",
  "\\landscape\\paperw15840\\paperh12240\\margl360\\margr360\\margt360\\margb360",
  "{\\pard\\qc\\b\\f0\\fs18 Supplementary Table. Test-retest agreement of LLM-extracted MRI features\\par}",
  "{\\pard\\qc\\f0\\fs14 Values are concordant outputs/paired outputs (percentage).\\par\\par}",
  rtf_row(rtf_headers, rtf_widths, bold = TRUE, top = TRUE, bottom = TRUE)
)
for (row_index in seq_len(nrow(table_output))) {
  rtf_lines <- c(
    rtf_lines,
    rtf_row(
      as.character(table_output[row_index, ]),
      rtf_widths,
      bottom = row_index == nrow(table_output)
    )
  )
}
rtf_lines <- c(
  rtf_lines,
  paste0(
    "{\\pard\\f0\\fs14\\sa60 Notes. First- and second-run outputs were paired by patient identifier. ",
    "Tumor length agreement required identical millimetre values after encoding. ",
    "None-None pairs were counted as concordant, whereas one-sided None values were discordant. ",
    "Overall agreement was the number of concordant feature-level outputs divided by 7 x N. ",
    "The locked external validation cohort included 177 cases. Supplied Report text differences, if present, ",
    "are documented in the pairing audit and were retained for the requested before-versus-after comparison. ",
    "For internal Qwen ChatOffline, five responses without a final JSON were encoded as missing/negative, ",
    "and two JSON responses required punctuation-only repair.\\par}"
  ),
  "}"
)
writeLines(rtf_lines, table_rtf_path, useBytes = TRUE)

palette_contract <- c(
  low = "#F2F6FA",
  mid = "#8AAFD6",
  high = "#0F4D92",
  neutral_dark = "#272727",
  neutral_mid = "#767676"
)

theme_heatmap <- function() {
  theme_minimal(base_size = 6.8, base_family = "Helvetica") +
    theme(
      panel.grid = element_blank(),
      axis.title = element_blank(),
      axis.text.x = element_text(size = 6.2, colour = "black", lineheight = 0.9),
      axis.text.y = element_text(size = 6.4, colour = "black"),
      plot.title = element_text(size = 7.6, face = "bold", colour = "black", hjust = 0),
      legend.title = element_text(size = 6.4),
      legend.text = element_text(size = 6.0),
      legend.key.width = grid::unit(26, "mm"),
      legend.key.height = grid::unit(2.6, "mm"),
      plot.margin = margin(4, 5, 4, 5)
    )
}

make_heatmap_panel <- function(data, title, show_x = TRUE) {
  panel_data <- data |>
    mutate(
      text_colour = if_else(agreement_percent >= 67, "white", palette_contract[["neutral_dark"]])
    )
  ggplot(panel_data, aes(x = plot_label, y = model, fill = agreement_percent)) +
    geom_tile(
      aes(colour = is_overall),
      linewidth = 0.42,
      width = 0.98,
      height = 0.92
    ) +
    geom_text(aes(label = tile_label, colour = text_colour), size = 2.35, show.legend = FALSE) +
    scale_fill_gradient2(
      low = palette_contract[["low"]],
      mid = palette_contract[["mid"]],
      high = palette_contract[["high"]],
      midpoint = 60,
      limits = c(0, 100),
      breaks = c(0, 25, 50, 75, 100),
      labels = function(x) paste0(x, "%"),
      name = "Exact agreement"
    ) +
    scale_colour_manual(
      values = c(
        "FALSE" = "#FFFFFF",
        "TRUE" = palette_contract[["neutral_dark"]],
        "white" = "white",
        "#272727" = palette_contract[["neutral_dark"]]
      ),
      guide = "none"
    ) +
    scale_x_discrete(drop = FALSE, position = "top") +
    scale_y_discrete(
      drop = FALSE,
      limits = rev(c("Qwen3-8B", "DeepSeek-R1-8B", "DeepSeek-Reasoner"))
    ) +
    labs(title = title) +
    theme_heatmap() +
    theme(
      axis.text.x = if (show_x) {
        element_text(size = 6.2, colour = "black", lineheight = 0.9)
      } else {
        element_blank()
      },
      axis.ticks.x = element_blank()
    )
}

internal_plot <- make_heatmap_panel(
  heatmap_source |> filter(cohort == "Internal"),
  "a  Internal cohort (n = 195)",
  show_x = TRUE
)
external_plot <- make_heatmap_panel(
  heatmap_source |> filter(cohort == "External"),
  "b  External validation cohort (n = 177)",
  show_x = TRUE
)

final_figure <- internal_plot / external_plot +
  plot_layout(guides = "collect", heights = c(1, 1)) &
  theme(legend.position = "bottom")

save_pub_r <- function(plot, filename, width_mm = 183, height_mm = 105, dpi = 600) {
  width_in <- width_mm / 25.4
  height_in <- height_mm / 25.4

  svglite::svglite(paste0(filename, ".svg"), width = width_in, height = height_in)
  print(plot)
  dev.off()

  grDevices::pdf(
    paste0(filename, ".pdf"),
    width = width_in,
    height = height_in,
    family = "Helvetica",
    useDingbats = FALSE
  )
  print(plot)
  dev.off()

  ragg::agg_tiff(
    paste0(filename, ".tiff"),
    width = width_in,
    height = height_in,
    units = "in",
    res = dpi,
    background = "white"
  )
  print(plot)
  dev.off()

  ragg::agg_png(
    paste0(filename, ".png"),
    width = width_in,
    height = height_in,
    units = "in",
    res = dpi,
    background = "white"
  )
  print(plot)
  dev.off()
}

save_pub_r(final_figure, figure_base)

expected_cell_rows <- (195L + 177L) * 3L * 7L
if (nrow(paired_cells) != expected_cell_rows) {
  stop("Unexpected case-level source rows: ", nrow(paired_cells), " vs ", expected_cell_rows)
}
if (nrow(table_output) != 6L || nrow(heatmap_source) != 48L) {
  stop("Unexpected summary dimensions")
}
if (any(heatmap_source$agreement_percent < 0 | heatmap_source$agreement_percent > 100)) {
  stop("Agreement percentage outside 0-100")
}
report_mismatch_total <- sum(pairing_audit$report_mismatches)
report_mismatch_summary <- pairing_audit |>
  filter(report_mismatches > 0) |>
  transmute(label = paste0(cohort, " / ", model, ": ", report_mismatches)) |>
  pull(label)

qa_lines <- c(
  "# LLM feature-extraction test-retest agreement QA",
  "",
  "## Figure contract",
  "",
  "- Core conclusion: Exact feature-extraction repeatability differs by model and feature across the locked internal and external cohorts.",
  "- Archetype: quantitative grid (two-panel heatmap).",
  "- Backend: R only.",
  "- Final size: 183 x 105 mm.",
  "- Panel a: Internal cohort, n=195.",
  "- Panel b: External validation cohort, n=177.",
  "",
  "## Data and statistic checks",
  "",
  paste0("- Paired case-feature rows: ", nrow(paired_cells), " (expected ", expected_cell_rows, ")."),
  paste0("- Table rows: ", nrow(table_output), "."),
  paste0("- Heatmap cells: ", nrow(heatmap_source), "."),
  "- All six model-cohort pairs matched the locked patient set.",
  paste0("- Non-identical supplied Report texts retained by patient ID: ", report_mismatch_total, "."),
  if (length(report_mismatch_summary) > 0) {
    paste0("- Affected model-cohort pairs: ", paste(report_mismatch_summary, collapse = "; "), ".")
  } else {
    "- Affected model-cohort pairs: none."
  },
  "- These rows remain in the requested before-versus-after comparison and are flagged in the pairing audit.",
  "- Internal Qwen ChatOffline parsing: 188 direct, 2 punctuation-only repairs, 5 missing final JSON outputs.",
  "- Agreement values are within 0-100%.",
  "- None-None is concordant; one-sided None is discordant.",
  "- Overall denominator is 7 x N.",
  "",
  "## Outputs",
  "",
  paste0("- Table CSV: ", basename(table_csv_path)),
  paste0("- Editable table RTF: ", basename(table_rtf_path)),
  paste0("- Figure SVG/PDF/TIFF/PNG: ", basename(figure_base), ".*"),
  paste0("- Figure source data: ", basename(heatmap_source_path)),
  paste0("- Case-level source data: ", basename(case_source_path))
)
writeLines(qa_lines, qa_path, useBytes = TRUE)

cat("Wrote table CSV:", table_csv_path, "\n")
cat("Wrote editable table RTF:", table_rtf_path, "\n")
cat("Wrote figure bundle:", paste0(figure_base, ".{svg,pdf,tiff,png}"), "\n")
cat("Internal n:", locked_counts$n[locked_counts$cohort == "Internal"], "\n")
cat("External n:", locked_counts$n[locked_counts$cohort == "External"], "\n")
cat("Overall agreement summary:\n")
print(
  overall_summary |>
    select(cohort, model, n_agree, n_total, agreement_percent) |>
    arrange(cohort, factor(model, levels = c("Qwen3-8B", "DeepSeek-R1-8B", "DeepSeek-Reasoner")))
)
