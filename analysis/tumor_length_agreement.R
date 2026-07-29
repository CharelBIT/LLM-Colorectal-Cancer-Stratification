#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(patchwork)
  library(svglite)
  library(ragg)
  library(scales)
})

root_dir <- normalizePath(getwd(), mustWork = TRUE)
src_path <- file.path(root_dir, "output", "revision_figures", "source_data", "feature_length_case_predictions.csv")
out_dir <- file.path(root_dir, "output", "revision_figures", "length_agreement")
fig_dir <- file.path(out_dir, "figures")
table_dir <- file.path(out_dir, "tables")
src_dir <- file.path(out_dir, "source_data")
qa_dir <- file.path(out_dir, "qa")
main_fig_dir <- file.path(root_dir, "output", "revision_figures", "figures")
main_src_dir <- file.path(root_dir, "output", "revision_figures", "source_data")
main_table_dir <- file.path(root_dir, "output", "revision_figures", "tables")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(table_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(src_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(qa_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(main_fig_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(main_src_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(main_table_dir, recursive = TRUE, showWarnings = FALSE)

pc <- c(
  reasoner = "#0F4D92",
  qwen = "#42949E",
  dsr1 = "#E28E2C",
  neutral_dark = "#272727",
  neutral_mid = "#767676",
  neutral_light = "#D8D8D8",
  accent_red = "#D24B40",
  accent_orange = "#E28E2C",
  band = "#E8EEF5"
)

model_order <- c("DeepSeek-Reasoner", "Qwen3-8B", "DeepSeek-R1-8B")
model_cols <- c(
  "DeepSeek-Reasoner" = pc[["reasoner"]],
  "Qwen3-8B" = pc[["qwen"]],
  "DeepSeek-R1-8B" = pc[["dsr1"]]
)
cohort_cols <- c("Internal" = pc[["neutral_mid"]], "External" = pc[["reasoner"]])

theme_nature_contract <- function(base_size = 6.5, base_family = "Helvetica") {
  theme_classic(base_size = base_size, base_family = base_family) +
    theme(
      axis.line = element_line(linewidth = 0.35, colour = "black"),
      axis.ticks = element_line(linewidth = 0.35, colour = "black"),
      axis.title = element_text(size = base_size),
      axis.text = element_text(size = base_size - 0.4, colour = "black"),
      legend.title = element_text(size = base_size - 0.3),
      legend.text = element_text(size = base_size - 0.7),
      strip.text = element_text(size = base_size - 0.2, face = "bold"),
      strip.background = element_rect(fill = "white", colour = "black", linewidth = 0.25),
      plot.title = element_text(size = base_size + 0.7, face = "bold"),
      panel.grid = element_blank(),
      plot.margin = margin(5, 5, 5, 5)
    )
}
theme_set(theme_nature_contract())

save_pub_r <- function(plot, filename, width_mm = 183, height_mm = 135, dpi = 600) {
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

ccc <- function(x, y) {
  keep <- !is.na(x) & !is.na(y)
  x <- x[keep]
  y <- y[keep]
  if (length(x) < 2) return(NA_real_)
  vx <- stats::var(x)
  vy <- stats::var(y)
  mx <- mean(x)
  my <- mean(y)
  cov_xy <- stats::cov(x, y)
  (2 * cov_xy) / (vx + vy + (mx - my)^2)
}

fmt_pct <- function(x) sprintf("%.1f", 100 * x)

external_exclusion_path <- file.path(main_src_dir, "external_low_quality_report_exclusions_20_13_7_11.csv")
locked_external_exclusion_ids <- character()
if (file.exists(external_exclusion_path)) {
  external_exclusions <- read.csv(external_exclusion_path, check.names = FALSE, fileEncoding = "UTF-8-BOM")
  if ("patient_id" %in% names(external_exclusions)) {
    locked_external_exclusion_ids <- as.character(external_exclusions$patient_id)
  }
}

length_cases_all <- read.csv(src_path, check.names = FALSE) |>
  mutate(
    cohort = factor(cohort, levels = c("Internal", "External")),
    model_label = factor(model_label, levels = model_order),
    patient_id = as.character(patient_id),
    excluded_locked_external = cohort == "External" & patient_id %in% locked_external_exclusion_ids,
    truth_available = !is.na(truth),
    pred_available = !is.na(pred),
    complete_case = truth_available & pred_available,
    signed_error_mm = pred - truth,
    abs_error_mm = abs(signed_error_mm),
    gross_error_gt50 = complete_case & abs_error_mm > 50,
    within_5mm = complete_case & abs_error_mm <= 5,
    within_10mm = complete_case & abs_error_mm <= 10,
    within_20mm = complete_case & abs_error_mm <= 20,
    exact_match = complete_case & abs_error_mm == 0,
    error_band = case_when(
      !truth_available ~ "No reference length",
      !pred_available ~ "Missing/invalid prediction",
      abs_error_mm == 0 ~ "Exact",
      abs_error_mm <= 5 ~ "<=5 mm",
      abs_error_mm <= 10 ~ "5-10 mm",
      abs_error_mm <= 20 ~ "10-20 mm",
      abs_error_mm <= 50 ~ "20-50 mm",
      TRUE ~ ">50 mm"
    )
  )

length_cases <- length_cases_all |>
  filter(!excluded_locked_external)

metric_table <- length_cases |>
  group_by(cohort, model_key, model_label) |>
  summarise(
    n_total = n(),
    n_truth_available = sum(truth_available),
    n_pred_available = sum(pred_available),
    complete_case_n = sum(complete_case),
    missing_output_all_rate = sum(!pred_available) / n_total,
    missing_ref_available_rate = sum(truth_available & !pred_available) / n_truth_available,
    mean_reference_mm = mean(truth[truth_available], na.rm = TRUE),
    mean_prediction_mm = mean(pred[complete_case], na.rm = TRUE),
    mean_bias_mm = mean(signed_error_mm, na.rm = TRUE),
    median_bias_mm = median(signed_error_mm, na.rm = TRUE),
    loa_low_mm = mean(signed_error_mm, na.rm = TRUE) - 1.96 * sd(signed_error_mm, na.rm = TRUE),
    loa_high_mm = mean(signed_error_mm, na.rm = TRUE) + 1.96 * sd(signed_error_mm, na.rm = TRUE),
    mae_mm = mean(abs_error_mm, na.rm = TRUE),
    median_abs_error_mm = median(abs_error_mm, na.rm = TRUE),
    iqr_abs_error_mm = IQR(abs_error_mm, na.rm = TRUE),
    rmse_mm = sqrt(mean(signed_error_mm^2, na.rm = TRUE)),
    exact_rate = sum(exact_match, na.rm = TRUE) / n_truth_available,
    within_5mm_itd_rate = sum(within_5mm, na.rm = TRUE) / n_truth_available,
    within_10mm_itd_rate = sum(within_10mm, na.rm = TRUE) / n_truth_available,
    within_20mm_itd_rate = sum(within_20mm, na.rm = TRUE) / n_truth_available,
    gross_error_gt50_rate = sum(gross_error_gt50, na.rm = TRUE) / n_truth_available,
    pearson_r = suppressWarnings(cor(truth, pred, use = "complete.obs", method = "pearson")),
    spearman_r = suppressWarnings(cor(truth, pred, use = "complete.obs", method = "spearman")),
    concordance_ccc = ccc(truth, pred),
    .groups = "drop"
  ) |>
  mutate(across(where(is.numeric), ~ round(.x, 3)))

error_band_source <- length_cases |>
  filter(truth_available) |>
  count(cohort, model_label, error_band, name = "n") |>
  group_by(cohort, model_label) |>
  mutate(total = sum(n), proportion = n / total) |>
  ungroup()

write_csv_utf8(length_cases_all, file.path(src_dir, "tumor_length_case_error_source_all_rows.csv"))
write_csv_utf8(length_cases, file.path(src_dir, "tumor_length_case_error_source.csv"))
write_csv_utf8(metric_table, file.path(table_dir, "tumor_length_agreement_metrics.csv"))
write_csv_utf8(error_band_source, file.path(src_dir, "tumor_length_error_band_source.csv"))
write_csv_utf8(length_cases, file.path(main_src_dir, "Figure_3_tumor_length_agreement_source_data.csv"))
write_csv_utf8(length_cases_all, file.path(main_src_dir, "Figure_3_tumor_length_agreement_all_cases_source_data.csv"))
write_csv_utf8(metric_table, file.path(main_table_dir, "Figure_3_tumor_length_agreement_metrics.csv"))
write_csv_utf8(error_band_source, file.path(main_src_dir, "Figure_3_tumor_length_error_band_source_data.csv"))

qwen_external_errors <- length_cases |>
  filter(cohort == "External", model_label == "Qwen3-8B", truth_available, !within_10mm) |>
  transmute(
    patient_id,
    reference_length_mm = truth,
    qwen_prediction_mm = pred,
    signed_error_mm,
    absolute_error_mm = abs_error_mm,
    error_band,
    error_pattern = case_when(
      !pred_available ~ "Missing/invalid prediction",
      pred_available & !is.na(truth) & truth != 0 & abs((pred / truth) - 10) < 0.01 ~ "Tenfold numeric-scale error",
      abs_error_mm > 50 ~ "Gross numeric extraction error",
      abs_error_mm > 20 ~ "Likely non-target dimension or distance selected",
      TRUE ~ "Moderate numeric extraction error"
    )
  ) |>
  arrange(desc(absolute_error_mm))
write_csv_utf8(qwen_external_errors, file.path(table_dir, "external_qwen3_length_error_audit.csv"))
write_csv_utf8(qwen_external_errors, file.path(main_table_dir, "Figure_3_qwen_external_length_error_audit.csv"))

summarise_length_agreement <- function(df, label) {
  data.frame(
    analysis_set = label,
    complete_case_n = nrow(df),
    mae_mm = mean(abs(df$pred - df$truth), na.rm = TRUE),
    mean_bias_mm = mean(df$pred - df$truth, na.rm = TRUE),
    rmse_mm = sqrt(mean((df$pred - df$truth)^2, na.rm = TRUE)),
    pearson_r = suppressWarnings(cor(df$truth, df$pred, use = "complete.obs", method = "pearson")),
    spearman_r = suppressWarnings(cor(df$truth, df$pred, use = "complete.obs", method = "spearman")),
    concordance_ccc = ccc(df$truth, df$pred)
  )
}

qwen_external_complete <- length_cases |>
  filter(cohort == "External", model_label == "Qwen3-8B", complete_case)

qwen_sensitivity <- bind_rows(
  summarise_length_agreement(qwen_external_complete, "All complete cases"),
  summarise_length_agreement(filter(qwen_external_complete, abs_error_mm <= 50), "Excluding >50 mm gross errors"),
  summarise_length_agreement(filter(qwen_external_complete, abs_error_mm <= 20), "Excluding >20 mm errors")
) |>
  mutate(across(where(is.numeric), ~ round(.x, 3)))
write_csv_utf8(qwen_sensitivity, file.path(table_dir, "external_qwen3_length_sensitivity.csv"))

manuscript_table <- metric_table |>
  transmute(
    Cohort = cohort,
    Model = model_label,
    `Reference-available n` = n_truth_available,
    `Complete-case n` = complete_case_n,
    `MAE, mm` = mae_mm,
    `Mean bias, mm` = mean_bias_mm,
    `95% LoA, mm` = sprintf("%.1f to %.1f", loa_low_mm, loa_high_mm),
    `Within +/-10 mm, %` = fmt_pct(within_10mm_itd_rate),
    `Gross error >50 mm, %` = fmt_pct(gross_error_gt50_rate),
    `Missing when ref available, %` = fmt_pct(missing_ref_available_rate),
    `All-case missing output, %` = fmt_pct(missing_output_all_rate),
    CCC = concordance_ccc
  )
write_csv_utf8(manuscript_table, file.path(table_dir, "tumor_length_agreement_manuscript_table.csv"))

external_complete <- length_cases |>
  filter(cohort == "External", complete_case) |>
  mutate(
    model_label = factor(model_label, levels = model_order),
    model_short = factor(
      as.character(model_label),
      levels = model_order,
      labels = c("Reasoner", "Qwen", "DS-R1")
    ),
    abs_error_plot = pmin(abs_error_mm, 1000),
    signed_error_plot = pmax(pmin(signed_error_mm, 80), -80),
    capped_error = abs(signed_error_mm) > 80,
    capped_label = ifelse(capped_error, ">|80| mm", "Within display")
  )

ecdf_breaks <- c(0, 5, 10, 20, 100, 1000)

p_a <- external_complete |>
  ggplot(aes(x = abs_error_mm, colour = model_label)) +
  stat_ecdf(linewidth = 0.55) +
  geom_vline(xintercept = c(5, 10, 20), linetype = "dashed", linewidth = 0.25, colour = pc[["neutral_mid"]]) +
  annotate("text", x = c(5, 10, 20), y = 0.06, label = c("5", "10", "20 mm"), angle = 90, vjust = -0.35, size = 2, colour = pc[["neutral_mid"]]) +
  scale_x_continuous(trans = scales::pseudo_log_trans(sigma = 1), breaks = ecdf_breaks) +
  scale_y_continuous(labels = percent, limits = c(0, 1)) +
  scale_colour_manual(values = model_cols) +
  labs(x = "Absolute error (mm, pseudo-log scale)", y = "Cumulative proportion", colour = NULL, title = "External absolute-error distribution") +
  guides(colour = guide_legend(nrow = 1, byrow = TRUE)) +
  theme(
    legend.position = "bottom",
    legend.key.width = grid::unit(5, "mm"),
    legend.margin = margin(0, 0, 0, 0)
  )

p_b <- external_complete |>
  ggplot(aes(x = truth, y = signed_error_plot, colour = model_label, shape = capped_label)) +
  annotate("rect", xmin = -Inf, xmax = Inf, ymin = -10, ymax = 10, fill = pc[["band"]], alpha = 0.7) +
  geom_hline(yintercept = 0, linewidth = 0.3, colour = pc[["neutral_dark"]]) +
  geom_hline(yintercept = c(-20, 20), linetype = "dotted", linewidth = 0.25, colour = pc[["neutral_mid"]]) +
  geom_point(size = 1.25, alpha = 0.65, position = position_jitter(width = 0.25, height = 0.25)) +
  facet_wrap(~ model_short, nrow = 1) +
  scale_colour_manual(values = model_cols) +
  scale_shape_manual(values = c("Within display" = 16, ">|80| mm" = 17)) +
  scale_y_continuous(breaks = c(-80, -40, 0, 40, 80), labels = c("<-80", "-40", "0", "40", ">80")) +
  labs(x = "Reference length (mm)", y = "Prediction error (mm)", colour = NULL, shape = NULL, title = "External signed-error plot") +
  guides(colour = "none", shape = guide_legend(nrow = 1, byrow = TRUE)) +
  theme(
    legend.position = "bottom",
    legend.margin = margin(0, 0, 0, 0)
  )

p_c_data <- metric_table |>
  mutate(
    cohort = factor(as.character(cohort), levels = c("Internal", "External")),
    model_label = factor(as.character(model_label), levels = rev(model_order)),
    within_10 = within_10mm_itd_rate,
    missing = missing_ref_available_rate,
    gross = gross_error_gt50_rate
  ) |>
  select(cohort, model_label, within_10, missing, gross) |>
  pivot_longer(c(within_10, missing, gross), names_to = "metric", values_to = "value") |>
  mutate(
    metric = recode(metric, within_10 = "Within +/-10 mm", missing = "Missing when ref available", gross = ">50 mm error"),
    metric = factor(metric, levels = c("Within +/-10 mm", "Missing when ref available", ">50 mm error"))
  )

p_c <- p_c_data |>
  ggplot(aes(x = value, y = model_label, colour = cohort)) +
  geom_point(size = 1.8, position = position_dodge(width = 0.45)) +
  facet_wrap(~ metric, nrow = 1, scales = "free_x") +
  scale_x_continuous(labels = percent, breaks = scales::breaks_pretty(n = 3)) +
  scale_colour_manual(values = cohort_cols) +
  labs(x = NULL, y = NULL, colour = NULL, title = "Clinically interpretable length metrics") +
  guides(colour = guide_legend(nrow = 1, byrow = TRUE)) +
  theme(
    legend.position = "bottom",
    legend.key.width = grid::unit(4, "mm"),
    legend.margin = margin(0, 0, 0, 0)
  )

band_levels <- c("Exact", "<=5 mm", "5-10 mm", "10-20 mm", "20-50 mm", ">50 mm", "Missing/invalid prediction")
band_cols <- c(
  "Exact" = "#D8D8D8",
  "<=5 mm" = "#B4C0E4",
  "5-10 mm" = "#7884B4",
  "10-20 mm" = pc[["qwen"]],
  "20-50 mm" = pc[["accent_orange"]],
  ">50 mm" = pc[["accent_red"]],
  "Missing/invalid prediction" = pc[["neutral_dark"]]
)
p_d <- error_band_source |>
  filter(cohort == "External", error_band != "No reference length") |>
  mutate(
    model_label = factor(model_label, levels = rev(model_order)),
    error_band = factor(error_band, levels = band_levels)
  ) |>
  ggplot(aes(x = proportion, y = model_label, fill = error_band)) +
  geom_col(width = 0.7) +
  scale_x_continuous(labels = percent) +
  scale_fill_manual(values = band_cols, drop = FALSE) +
  labs(x = "Share of external cases with reference length", y = NULL, fill = NULL, title = "External error-band audit") +
  guides(fill = guide_legend(nrow = 2, byrow = TRUE)) +
  theme(
    legend.position = "bottom",
    legend.key.size = grid::unit(3, "mm"),
    legend.margin = margin(0, 0, 0, 0)
  )

top_row <- p_a + p_b + plot_layout(widths = c(1, 1.35))

fig <- top_row / p_c / p_d +
  plot_layout(heights = c(1.1, 0.85, 0.95)) +
  plot_annotation(tag_levels = "a") &
  theme(plot.tag = element_text(size = 8, face = "bold"))

save_pub_r(fig, file.path(fig_dir, "Figure_tumor_length_agreement"), width_mm = 183, height_mm = 180)
save_pub_r(fig, file.path(main_fig_dir, "Figure_3_tumor_length_agreement"), width_mm = 183, height_mm = 180)

qa_lines <- c(
  "# Tumor Length Agreement Figure QA",
  "",
  "Core conclusion: tumor length extraction is better evaluated by agreement and clinically interpretable error thresholds than by correlation alone.",
  "Figure archetype: quantitative grid.",
  "Backend: R/ggplot2/patchwork.",
  "Primary external analysis excludes the locked 45 low-quality external raw-report cases when the exclusion file is present.",
  "Primary measurement denominator: cases with available reference tumor length; missing/invalid predictions are counted as failures for threshold rates within this evaluable set.",
  "The output table also reports all-case missing/invalid output rate to keep extraction reliability separate from measurement agreement.",
  "Panel a: external complete-case empirical cumulative absolute-error distribution with 5, 10, and 20 mm tolerance markers.",
  "Panel b: external signed-error plot; errors beyond +/-80 mm are capped visually and retained in source data and tables.",
  "Panel c: internal/external comparison of within-10-mm rate, missing/invalid rate, and gross-error rate.",
  "Panel d: external error-band audit including missing/invalid predictions.",
  "",
  "Generated files:",
  "figures/Figure_tumor_length_agreement.svg",
  "figures/Figure_tumor_length_agreement.pdf",
  "figures/Figure_tumor_length_agreement.tiff",
  "figures/Figure_tumor_length_agreement.png",
  "../figures/Figure_3_tumor_length_agreement.svg",
  "../figures/Figure_3_tumor_length_agreement.pdf",
  "../figures/Figure_3_tumor_length_agreement.tiff",
  "../figures/Figure_3_tumor_length_agreement.png",
  "tables/tumor_length_agreement_metrics.csv",
  "tables/tumor_length_agreement_manuscript_table.csv",
  "source_data/tumor_length_case_error_source.csv",
  "../source_data/Figure_3_tumor_length_agreement_source_data.csv"
)
writeLines(qa_lines, file.path(qa_dir, "tumor_length_agreement_QA.md"), useBytes = TRUE)

message("Done. Outputs written to: ", out_dir)
