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

set.seed(20260621)

required_packages <- c("readxl", "dplyr", "tidyr", "ggplot2", "patchwork", "svglite", "ragg", "scales", "stringr")
missing_packages <- required_packages[
  !vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)
]
if (length(missing_packages) > 0) {
  stop("Missing required R packages: ", paste(missing_packages, collapse = ", "))
}

root_dir <- normalizePath(getwd(), mustWork = TRUE)
work_dir <- file.path(root_dir, "之前的工作")
out_dir <- file.path(root_dir, "output", "revision_figures")
fig_dir <- file.path(out_dir, "figures")
src_dir <- file.path(out_dir, "source_data")
qa_dir <- file.path(out_dir, "qa")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(src_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(qa_dir, recursive = TRUE, showWarnings = FALSE)

B_BOOT <- 2000L
risk_levels <- c("低", "中", "高")
risk_rank <- c("低" = 1, "中" = 2, "高" = 3)

palette_contract <- c(
  neutral_dark = "#272727",
  neutral_mid = "#767676",
  neutral_light = "#D8D8D8",
  original = "#767676",
  structured = "#0F4D92",
  reader = "#535353",
  direct = "#9C6B30",
  rule = "#0F4D92",
  twostage = "#42949E",
  adjacent = "#8E8E8E",
  severe = "#D24B40",
  invalid = "#272727"
)
pc <- function(name) unname(palette_contract[name])

theme_nature_contract <- function(base_size = 6.1, base_family = "Helvetica") {
  theme_classic(base_size = base_size, base_family = base_family) +
    theme(
      axis.line = element_line(linewidth = 0.32, colour = "black"),
      axis.ticks = element_line(linewidth = 0.32, colour = "black"),
      axis.title = element_text(size = base_size),
      axis.text = element_text(size = base_size - 0.25, colour = "black"),
      legend.title = element_text(size = base_size - 0.2),
      legend.text = element_text(size = base_size - 0.45),
      strip.text = element_text(size = base_size - 0.1, face = "bold"),
      strip.background = element_rect(fill = "white", colour = "black", linewidth = 0.25),
      plot.title = element_text(size = base_size + 0.8, face = "bold", margin = margin(b = 2)),
      plot.subtitle = element_blank(),
      panel.grid = element_blank(),
      plot.margin = margin(4, 4, 4, 4)
    )
}
theme_set(theme_nature_contract())

save_pub_r <- function(plot, filename, width_mm = 183, height_mm = 210, dpi = 600) {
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

standardize_risk <- function(x) {
  x <- as.character(x)
  x <- str_trim(x)
  case_when(
    x %in% c("低", "低风险", "low", "Low", "LOW") ~ "低",
    x %in% c("中", "中风险", "intermediate", "Intermediate", "INTERMEDIATE", "medium", "Medium") ~ "中",
    x %in% c("高", "高风险", "high", "High", "HIGH") ~ "高",
    TRUE ~ NA_character_
  )
}

normalize_patient_id <- function(x) {
  str_remove(as.character(x), "\\.[^.]*$")
}

parse_cn_datetime <- function(x) {
  x <- as.character(x)
  x <- gsub("年|月", "-", x)
  x <- gsub("日|，|,", " ", x)
  x <- gsub("：", ":", x)
  as.POSIXct(x, format = "%Y-%m-%d %H:%M", tz = "Asia/Shanghai")
}

load_reader_time <- function(path, reader, condition, mode, time_col, pred_col) {
  d <- readxl::read_excel(path)
  id_col <- names(d)[1]
  pred <- standardize_risk(d[[pred_col]])
  if (mode == "seconds") {
    time_seconds <- suppressWarnings(as.numeric(d[[time_col]]))
    time_raw <- as.character(d[[time_col]])
    include_time <- !is.na(time_seconds)
    time_source <- "recorded per-case seconds"
  } else if (mode == "timestamp_interval") {
    finished_at <- parse_cn_datetime(d[[time_col]])
    interval <- as.numeric(difftime(finished_at, dplyr::lag(finished_at), units = "secs"))
    include_time <- !is.na(interval) & interval >= 0 & interval <= 600
    time_seconds <- ifelse(include_time, interval, NA_real_)
    time_raw <- as.character(d[[time_col]])
    time_source <- "derived from sequential timestamp intervals"
  } else {
    stop("Unknown time mode: ", mode)
  }
  tibble(
    patient_id = as.character(d[[id_col]]),
    reader = reader,
    condition = condition,
    pred = pred,
    time_raw = time_raw,
    time_seconds = time_seconds,
    include_time = include_time,
    time_source = time_source
  )
}

load_reader_prediction <- function(path, pred_col, method_key) {
  d <- readxl::read_excel(path)
  id_col <- names(d)[1]
  tibble(
    patient_id = as.character(d[[id_col]]),
    pred = standardize_risk(d[[pred_col]]),
    method_key = method_key
  )
}

boot_ci_mean <- function(x, b = B_BOOT) {
  x <- x[!is.na(x)]
  if (length(x) == 0) return(c(NA_real_, NA_real_))
  vals <- replicate(b, mean(sample(x, length(x), replace = TRUE)))
  c(quantile(vals, 0.025, na.rm = TRUE), quantile(vals, 0.975, na.rm = TRUE))
}

weighted_kappa_penalized <- function(truth, pred, levels = risk_levels) {
  truth <- standardize_risk(truth)
  pred <- standardize_risk(pred)
  keep <- !is.na(truth)
  truth <- truth[keep]
  pred <- pred[keep]
  if (length(truth) == 0) return(NA_real_)
  pred_cmp <- pred
  pred_cmp[is.na(pred_cmp)] <- "__invalid__"
  levels_ext <- c(levels, "__invalid__")
  obs <- table(
    factor(truth, levels = levels_ext),
    factor(pred_cmp, levels = levels_ext)
  )
  obs <- obs[levels_ext, levels_ext, drop = FALSE]
  n <- sum(obs)
  if (n == 0) return(NA_real_)
  row_m <- rowSums(obs)
  col_m <- colSums(obs)
  exp <- outer(row_m, col_m) / n
  k <- length(levels)
  weights <- matrix(1, nrow = length(levels_ext), ncol = length(levels_ext))
  weights[seq_len(k), seq_len(k)] <- outer(seq_len(k), seq_len(k), function(i, j) ((i - j)^2) / ((k - 1)^2))
  weights[length(levels_ext), length(levels_ext)] <- 0
  obs_dis <- sum(weights * obs) / n
  exp_dis <- sum(weights * exp) / n
  if (exp_dis == 0) return(NA_real_)
  1 - obs_dis / exp_dis
}

pairwise_weighted_kappa <- function(pred_a, pred_b, levels = risk_levels) {
  pred_a <- standardize_risk(pred_a)
  pred_b <- standardize_risk(pred_b)
  levels_ext <- c(levels, "__invalid__")
  pred_a[is.na(pred_a)] <- "__invalid__"
  pred_b[is.na(pred_b)] <- "__invalid__"
  obs <- table(
    factor(pred_a, levels = levels_ext),
    factor(pred_b, levels = levels_ext)
  )
  obs <- obs[levels_ext, levels_ext, drop = FALSE]
  n <- sum(obs)
  if (n == 0) return(NA_real_)
  row_m <- rowSums(obs)
  col_m <- colSums(obs)
  exp <- outer(row_m, col_m) / n
  k <- length(levels)
  weights <- matrix(1, nrow = length(levels_ext), ncol = length(levels_ext))
  weights[seq_len(k), seq_len(k)] <- outer(seq_len(k), seq_len(k), function(i, j) ((i - j)^2) / ((k - 1)^2))
  weights[length(levels_ext), length(levels_ext)] <- 0
  obs_dis <- sum(weights * obs) / n
  exp_dis <- sum(weights * exp) / n
  if (exp_dis == 0) return(NA_real_)
  1 - obs_dis / exp_dis
}

kappa_ci <- function(df, b = B_BOOT) {
  base <- weighted_kappa_penalized(df$truth, df$pred)
  boot <- replicate(b, {
    idx <- sample.int(nrow(df), nrow(df), replace = TRUE)
    weighted_kappa_penalized(df$truth[idx], df$pred[idx])
  })
  tibble(
    kappa = base,
    kappa_low = quantile(boot, 0.025, na.rm = TRUE),
    kappa_high = quantile(boot, 0.975, na.rm = TRUE)
  )
}

pairwise_kappa_for_cohort <- function(df, cohort_label) {
  cohort_df <- df |>
    filter(cohort == cohort_label) |>
    select(patient_id, method_key, pred)
  pairs <- tidyr::expand_grid(
    method_key_y = method_map$method_key,
    method_key_x = method_map$method_key
  ) |>
    mutate(
      y_index = match(method_key_y, method_map$method_key),
      x_index = match(method_key_x, method_map$method_key)
    ) |>
    filter(x_index <= y_index)
  pairs |>
    rowwise() |>
    mutate(
      n = {
        left <- cohort_df |> filter(method_key == method_key_y) |> select(patient_id, pred_y = pred)
        right <- cohort_df |> filter(method_key == method_key_x) |> select(patient_id, pred_x = pred)
        nrow(inner_join(left, right, by = "patient_id"))
      },
      kappa = {
        left <- cohort_df |> filter(method_key == method_key_y) |> select(patient_id, pred_y = pred)
        right <- cohort_df |> filter(method_key == method_key_x) |> select(patient_id, pred_x = pred)
        joined <- inner_join(left, right, by = "patient_id")
        pairwise_weighted_kappa(joined$pred_y, joined$pred_x)
      }
    ) |>
    ungroup() |>
    left_join(
      method_map |> transmute(method_key_y = method_key, method_label_y = method_label_plot, method_family_y = method_family_plot),
      by = "method_key_y"
    ) |>
    left_join(
      method_map |> transmute(method_key_x = method_key, method_label_x = method_label_plot, method_family_x = method_family_plot),
      by = "method_key_x"
    ) |>
    mutate(
      cohort = cohort_label,
      method_label_y = factor(method_label_y, levels = rev(method_map$method_label_plot)),
      method_label_x = factor(method_label_x, levels = method_map$method_label_plot),
      kappa_label = ifelse(abs(kappa) < 0.005, "0.00", sprintf("%.2f", kappa)),
      label_colour = ifelse(kappa >= 0.78 | kappa < 0.05, "white", pc("neutral_dark"))
    )
}

method_map <- tibble(
  method_key = c(
    "senior_reader", "junior_reader",
    "qwen3_direct", "dsr1_direct", "reasoner_direct",
    "qwen3_rule", "dsr1_rule", "reasoner_rule",
    "qwen3_to_qwen3", "qwen3_to_dsr1", "qwen3_to_reasoner",
    "dsr1_to_qwen3", "dsr1_to_dsr1", "dsr1_to_reasoner",
    "reasoner_to_qwen3", "reasoner_to_dsr1", "reasoner_to_reasoner"
  ),
  method_label_plot = c(
    "Senior reader", "Junior reader",
    "Qwen direct", "DS-R1 direct", "DS-R direct",
    "FE-Qwen + rule", "FE-DS-R1 + rule", "FE-DS-R + rule",
    "Qwen -> Qwen", "Qwen -> DS-R1", "Qwen -> DS-R",
    "DS-R1 -> Qwen", "DS-R1 -> DS-R1", "DS-R1 -> DS-R",
    "DS-R -> Qwen", "DS-R -> DS-R1", "DS-R -> DS-R"
  ),
  method_family_plot = c(
    "Reader", "Reader",
    rep("Direct", 3),
    rep("Feature + rule", 3),
    rep("Two-stage", 9)
  )
)

method_levels <- rev(method_map$method_label_plot)
family_values <- c(
  "Reader" = pc("reader"),
  "Direct" = pc("direct"),
  "Feature + rule" = pc("rule"),
  "Two-stage" = pc("twostage")
)

reader_time_cases <- bind_rows(
  load_reader_time(
    file.path(work_dir, "副本高年资医师直肠癌原始报告的风险等级评估..xlsx"),
    "Senior reader", "Original report", "seconds", "评估时间（s）", "医师1风险等级评估"
  ),
  load_reader_time(
    file.path(work_dir, "副本高年资医师直肠癌结构化报告的风险等级评估.xlsx"),
    "Senior reader", "Structured report", "seconds", "评估时间（s）", "医师1风险等级评估"
  ),
  load_reader_time(
    file.path(work_dir, "副本低年资直肠癌原始报告的风险等级评估..xlsx"),
    "Junior reader", "Original report", "timestamp_interval", "时间", "（分险分层）医师2"
  ),
  load_reader_time(
    file.path(work_dir, "副本低年资直肠癌结构化报告的风险等级评估.xlsx"),
    "Junior reader", "Structured report", "timestamp_interval", "时间记录", "（分险分层）医师2"
  )
) |>
  mutate(
    reader = factor(reader, levels = c("Junior reader", "Senior reader")),
    condition = factor(condition, levels = c("Original report", "Structured report"))
  )

reader_time_summary <- reader_time_cases |>
  filter(include_time) |>
  group_by(reader, condition, time_source) |>
  summarise(
    n = n(),
    mean_seconds = mean(time_seconds),
    median_seconds = median(time_seconds),
    q1_seconds = quantile(time_seconds, 0.25),
    q3_seconds = quantile(time_seconds, 0.75),
    .groups = "drop"
  ) |>
  rowwise() |>
  mutate(
    mean_low = unname(boot_ci_mean(reader_time_cases$time_seconds[
      reader_time_cases$reader == reader &
        reader_time_cases$condition == condition &
        reader_time_cases$include_time
    ])[1]),
    mean_high = unname(boot_ci_mean(reader_time_cases$time_seconds[
      reader_time_cases$reader == reader &
        reader_time_cases$condition == condition &
        reader_time_cases$include_time
    ])[2])
  ) |>
  ungroup()

time_segments <- reader_time_summary |>
  select(reader, condition, mean_seconds, mean_low, mean_high) |>
  pivot_wider(names_from = condition, values_from = c(mean_seconds, mean_low, mean_high), names_sep = "__") |>
  mutate(
    delta_seconds = `mean_seconds__Structured report` - `mean_seconds__Original report`,
    reduction = 1 - `mean_seconds__Structured report` / `mean_seconds__Original report`,
    delta_label = paste0("mean -", round(-delta_seconds), " s (", percent(reduction, accuracy = 1), " faster)"),
    label_x = (`mean_seconds__Original report` + `mean_seconds__Structured report`) / 2
  )

time_points <- bind_rows(
  time_segments |>
    transmute(reader, condition = "Original report", mean_seconds = `mean_seconds__Original report`, low = `mean_low__Original report`, high = `mean_high__Original report`),
  time_segments |>
    transmute(reader, condition = "Structured report", mean_seconds = `mean_seconds__Structured report`, low = `mean_low__Structured report`, high = `mean_high__Structured report`)
) |>
  mutate(condition = factor(condition, levels = c("Original report", "Structured report")))

risk_cases <- read.csv(file.path(src_dir, "risk_case_predictions.csv"), check.names = FALSE, fileEncoding = "UTF-8-BOM") |>
  mutate(patient_id = as.character(patient_id), truth = standardize_risk(truth), pred = standardize_risk(pred))

external_exclusions <- read.csv(
  file.path(src_dir, "external_low_quality_report_exclusions_20_13_7_11.csv"),
  check.names = FALSE,
  fileEncoding = "UTF-8-BOM"
)
external_exclusion_ids_norm <- unique(normalize_patient_id(external_exclusions$patient_id))

model_cases <- risk_cases |>
  filter(method_key %in% method_map$method_key) |>
  mutate(patient_id_norm = normalize_patient_id(patient_id)) |>
  filter(!(cohort == "External" & patient_id_norm %in% external_exclusion_ids_norm)) |>
  select(cohort, patient_id, truth, pred, method_key) |>
  left_join(method_map, by = "method_key")

internal_truth <- risk_cases |>
  filter(cohort == "Internal") |>
  distinct(patient_id, truth)

internal_reader_cases <- bind_rows(
  load_reader_prediction(
    file.path(work_dir, "副本高年资医师直肠癌原始报告的风险等级评估..xlsx"),
    "医师1风险等级评估",
    "senior_reader"
  ),
  load_reader_prediction(
    file.path(work_dir, "副本低年资直肠癌原始报告的风险等级评估..xlsx"),
    "（分险分层）医师2",
    "junior_reader"
  )
) |>
  left_join(internal_truth, by = "patient_id") |>
  mutate(cohort = "Internal") |>
  left_join(method_map, by = "method_key")

external_reader_raw <- readxl::read_excel(file.path(root_dir, "外部验证", "副本rectal_mri_分险分层.xlsx"))
external_reader_cases <- external_reader_raw |>
  transmute(
    patient_id = as.character(patient_id),
    patient_id_norm = normalize_patient_id(patient_id),
    truth = standardize_risk(.data[["分险分层金标准"]]),
    senior_reader = standardize_risk(.data[["医师1分险分层"]]),
    junior_reader = standardize_risk(.data[["医师2分险分层"]])
  ) |>
  filter(!patient_id_norm %in% external_exclusion_ids_norm) |>
  select(-patient_id_norm) |>
  pivot_longer(c(senior_reader, junior_reader), names_to = "method_key", values_to = "pred") |>
  mutate(cohort = "External") |>
  left_join(method_map, by = "method_key")

analysis_cases <- bind_rows(model_cases, internal_reader_cases, external_reader_cases) |>
  mutate(
    method_label_plot = factor(method_label_plot, levels = method_levels),
    method_family_plot = factor(method_family_plot, levels = c("Reader", "Direct", "Feature + rule", "Two-stage")),
    pred_rank = unname(risk_rank[pred]),
    truth_rank = unname(risk_rank[truth]),
    ordinal_distance = abs(pred_rank - truth_rank),
    severity = case_when(
      is.na(pred) ~ "Invalid/missing",
      ordinal_distance == 0 ~ "Correct",
      ordinal_distance == 1 ~ "One-level error",
      ordinal_distance == 2 ~ "Two-level error",
      TRUE ~ "Invalid/missing"
    ),
    severity = factor(severity, levels = c("One-level error", "Two-level error", "Invalid/missing", "Correct"))
  )

case_counts <- analysis_cases |>
  count(cohort, method_key, method_label_plot, name = "n")
if (!all(case_counts$n[case_counts$cohort == "Internal"] == 195L) || !all(case_counts$n[case_counts$cohort == "External"] == 177L)) {
  stop("Cohort n check failed.")
}

pairwise_kappa_summary <- bind_rows(
  pairwise_kappa_for_cohort(analysis_cases, "Internal"),
  pairwise_kappa_for_cohort(analysis_cases, "External")
)

severity_summary <- analysis_cases |>
  count(cohort, method_key, method_label_plot, method_family_plot, severity, name = "n") |>
  group_by(cohort, method_key, method_label_plot, method_family_plot) |>
  mutate(total = sum(n), rate = n / total) |>
  ungroup() |>
  filter(severity != "Correct") |>
  complete(
    cohort = c("Internal", "External"),
    method_key = method_map$method_key,
    severity = factor(c("One-level error", "Two-level error", "Invalid/missing"), levels = c("One-level error", "Two-level error", "Invalid/missing")),
    fill = list(n = 0, rate = 0)
  ) |>
  left_join(method_map, by = "method_key", suffix = c("", ".map")) |>
  mutate(
    method_label_plot = coalesce(as.character(method_label_plot), method_label_plot.map),
    method_family_plot = coalesce(as.character(method_family_plot), method_family_plot.map),
    total = ifelse(cohort == "Internal", 195L, 177L),
    method_label_plot = factor(method_label_plot, levels = method_levels),
    method_family_plot = factor(method_family_plot, levels = c("Reader", "Direct", "Feature + rule", "Two-stage")),
    severity = factor(as.character(severity), levels = c("One-level error", "Two-level error", "Invalid/missing"))
  ) |>
  arrange(cohort, method_label_plot, severity)

p_a <- ggplot() +
  geom_segment(
    data = time_segments,
    aes(x = `mean_seconds__Original report`, xend = `mean_seconds__Structured report`, y = reader, yend = reader),
    linewidth = 0.58,
    colour = pc("neutral_mid"),
    arrow = grid::arrow(length = grid::unit(1.35, "mm"), type = "closed")
  ) +
  geom_errorbarh(
    data = time_points,
    aes(xmin = low, xmax = high, y = reader, colour = condition),
    height = 0.12,
    linewidth = 0.32
  ) +
  geom_point(
    data = time_points,
    aes(x = mean_seconds, y = reader, colour = condition),
    size = 1.95
  ) +
  geom_text(
    data = time_segments,
    aes(x = label_x, y = reader, label = delta_label),
    size = 2.0,
    colour = pc("neutral_dark"),
    vjust = -1.05
  ) +
  scale_x_continuous(labels = function(x) paste0(round(x), " s"), breaks = pretty_breaks(n = 5), expand = expansion(mult = c(0.06, 0.12))) +
  scale_colour_manual(values = c("Original report" = pc("original"), "Structured report" = pc("structured"))) +
  labs(
    x = "Mean reader assessment time per case",
    y = NULL,
    colour = NULL,
    title = "Structured reports reduce reader assessment time"
  ) +
  theme(legend.position = "top", legend.key.width = grid::unit(4, "mm"))

pairwise_kappa_plot <- function(df, title) {
  df |>
    ggplot(aes(x = method_label_x, y = method_label_y, fill = kappa)) +
    geom_tile(colour = "white", linewidth = 0.10) +
    geom_text(aes(label = kappa_label, colour = label_colour), size = 1.35, family = "Helvetica") +
    scale_fill_gradient2(
      low = pc("severe"),
      mid = "#F7F7F7",
      high = pc("rule"),
      midpoint = 0.50,
      limits = c(-0.05, 1),
      oob = scales::squish,
      name = "Pairwise\nkappa"
    ) +
    scale_colour_identity() +
    coord_fixed() +
    labs(
      x = NULL,
      y = NULL,
      title = title
    ) +
    theme(
      legend.position = "top",
      legend.key.width = grid::unit(10, "mm"),
      legend.key.height = grid::unit(2.5, "mm"),
      axis.text.x = element_text(size = 4.35, angle = 45, hjust = 1, vjust = 1, colour = "black"),
      axis.text.y = element_text(size = 4.45, colour = "black"),
      axis.ticks = element_blank(),
      axis.line = element_blank(),
      plot.margin = margin(4, 5, 4, 4)
    )
}

p_b <- pairwise_kappa_plot(
  pairwise_kappa_summary |> filter(cohort == "Internal"),
  "Internal pairwise ESMO kappa"
)
p_c <- pairwise_kappa_plot(
  pairwise_kappa_summary |> filter(cohort == "External"),
  "External pairwise ESMO kappa"
)

severity_plot <- function(df, title) {
  df |>
    filter(n > 0) |>
    ggplot(aes(x = rate, y = method_label_plot, fill = severity)) +
    geom_col(width = 0.68, colour = "white", linewidth = 0.12) +
    scale_x_continuous(labels = percent, limits = c(0, 1), breaks = c(0, 0.25, 0.50, 0.75, 1.00), expand = expansion(mult = c(0, 0.02))) +
    scale_fill_manual(values = c("One-level error" = pc("adjacent"), "Two-level error" = pc("severe"), "Invalid/missing" = pc("invalid"))) +
    labs(
      x = "Event rate among cases",
      y = NULL,
      fill = NULL,
      title = title
    ) +
    theme(legend.position = "top", legend.key.width = grid::unit(3.5, "mm"), axis.text.y = element_text(size = 5.35))
}

p_d <- severity_plot(
  severity_summary |> filter(cohort == "Internal"),
  "Internal discordance severity"
)
p_e <- severity_plot(
  severity_summary |> filter(cohort == "External"),
  "External discordance severity"
)

layout_design <- "
AA
BC
DE
"
fig_abcde <- p_a + p_b + p_c + p_d + p_e +
  plot_layout(design = layout_design, widths = c(1, 1), heights = c(0.68, 1.48, 1.48)) +
  plot_annotation(tag_levels = list(c("a", "b", "c", "d", "e"))) &
  theme(
    plot.tag = element_text(size = 8.5, face = "bold", colour = "black"),
    plot.tag.position = c(0, 1)
  )

save_pub_r(p_a, file.path(fig_dir, "ESMO_reader_kappa_panel_a_time"), width_mm = 183, height_mm = 58)
save_pub_r(p_b, file.path(fig_dir, "ESMO_reader_kappa_panel_b_internal_kappa"), width_mm = 90, height_mm = 96)
save_pub_r(p_c, file.path(fig_dir, "ESMO_reader_kappa_panel_c_external_kappa"), width_mm = 90, height_mm = 96)
save_pub_r(p_d, file.path(fig_dir, "ESMO_reader_kappa_panel_d_internal_severity"), width_mm = 90, height_mm = 96)
save_pub_r(p_e, file.path(fig_dir, "ESMO_reader_kappa_panel_e_external_severity"), width_mm = 90, height_mm = 96)
save_pub_r(fig_abcde, file.path(fig_dir, "ESMO_reader_kappa_abcde_layout"), width_mm = 183, height_mm = 210)

write_csv_utf8(reader_time_cases, file.path(src_dir, "ESMO_reader_kappa_panel_a_time_case_source_data.csv"))
write_csv_utf8(reader_time_summary, file.path(src_dir, "ESMO_reader_kappa_panel_a_time_summary_source_data.csv"))
write_csv_utf8(analysis_cases, file.path(src_dir, "ESMO_reader_kappa_case_source_data.csv"))
write_csv_utf8(pairwise_kappa_summary, file.path(src_dir, "ESMO_reader_kappa_panels_b_c_source_data.csv"))
write_csv_utf8(severity_summary, file.path(src_dir, "ESMO_reader_kappa_panels_d_e_source_data.csv"))

qa_lines <- c(
  "# ESMO Reader Kappa/Severity Figure QA",
  "",
  "Core conclusion: Structured reports reduce reader time, while pairwise ESMO agreement and discordance severity can be compared across two readers and 15 LLM pipelines in both internal and external cohorts.",
  "Figure archetype: asymmetric quantitative grid.",
  "Backend: R/ggplot2/patchwork only.",
  "Panel a: time comparison from the four internal reader-study Excel files. Senior reader uses recorded per-case seconds; junior reader uses sequential timestamp intervals with the first timestamp and pauses >10 minutes excluded.",
  "Panels b/c: lower-triangle matrix heatmaps of pairwise ESMO agreement among two readers, 3 direct methods, 3 feature+rule methods, and 9 two-stage methods. Kappa is penalized quadratic weighted kappa; invalid/missing outputs are counted as maximum disagreement with valid risk labels.",
  "Panel b internal reader rows use original-report assessments for the two doctors.",
  "Panel c external reader mapping follows the user instruction: 医师1分险分层 = senior reader; 医师2分险分层 = junior reader.",
  "Panels d/e: severity categories are one-level ordinal error, two-level ordinal error, and invalid/missing output.",
  "External cohort: the locked 45-case low-quality raw-report exclusion set is applied to both external model predictions and the external reader attachment; external n=177.",
  "",
  "## Output files",
  "figures/ESMO_reader_kappa_panel_a_time.{svg,pdf,tiff,png}",
  "figures/ESMO_reader_kappa_panel_b_internal_kappa.{svg,pdf,tiff,png}",
  "figures/ESMO_reader_kappa_panel_c_external_kappa.{svg,pdf,tiff,png}",
  "figures/ESMO_reader_kappa_panel_d_internal_severity.{svg,pdf,tiff,png}",
  "figures/ESMO_reader_kappa_panel_e_external_severity.{svg,pdf,tiff,png}",
  "figures/ESMO_reader_kappa_abcde_layout.{svg,pdf,tiff,png}",
  "",
  "## Source data",
  "source_data/ESMO_reader_kappa_panel_a_time_case_source_data.csv",
  "source_data/ESMO_reader_kappa_panel_a_time_summary_source_data.csv",
  "source_data/ESMO_reader_kappa_case_source_data.csv",
  "source_data/ESMO_reader_kappa_panels_b_c_source_data.csv",
  "source_data/ESMO_reader_kappa_panels_d_e_source_data.csv"
)
writeLines(qa_lines, file.path(qa_dir, "ESMO_reader_kappa_abcde_QA.md"), useBytes = TRUE)

message("ESMO reader kappa/severity panels written to: ", fig_dir)
