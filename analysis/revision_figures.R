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
  library(purrr)
})

set.seed(20260621)

required_packages <- c(
  "readxl", "dplyr", "tidyr", "ggplot2", "patchwork",
  "svglite", "ragg", "scales", "stringr", "purrr"
)
missing_packages <- required_packages[
  !vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)
]
if (length(missing_packages) > 0) {
  stop("Missing required R packages: ", paste(missing_packages, collapse = ", "))
}

root_dir <- normalizePath(file.path(getwd()), mustWork = TRUE)
internal_dir <- file.path(root_dir, "内部数据", "prepared_data")
external_dir <- file.path(root_dir, "外部验证", "prepared_data")
reader_dir <- file.path(root_dir, "内部数据")

out_dir <- file.path(root_dir, "output", "revision_figures")
fig_dir <- file.path(out_dir, "figures")
src_dir <- file.path(out_dir, "source_data")
table_dir <- file.path(out_dir, "tables")
qa_dir <- file.path(out_dir, "qa")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(src_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(table_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(qa_dir, recursive = TRUE, showWarnings = FALSE)

B_BOOT <- 2000L
risk_levels <- c("低", "中", "高")
risk_level_labels <- c("Low", "Intermediate", "High")
names(risk_level_labels) <- risk_levels

model_labels <- c(
  qwen3 = "Qwen3-8B",
  dsr1 = "DeepSeek-R1-8B",
  reasoner = "DeepSeek-Reasoner"
)
model_order <- c("DeepSeek-Reasoner", "Qwen3-8B", "DeepSeek-R1-8B")

feature_cols <- c(
  "肿瘤的位置",
  "肿瘤累及长度",
  "肿瘤浸润深度",
  "直肠系膜内淋巴结评估",
  "直肠系膜外淋巴结评估",
  "CRM受累情况",
  "EMVI受累情况"
)
length_feature <- "肿瘤累及长度"
categorical_features <- setdiff(feature_cols, length_feature)
feature_labels <- c(
  "肿瘤的位置" = "Tumor level",
  "肿瘤累及长度" = "Tumor length",
  "肿瘤浸润深度" = "Tumor invasion depth",
  "直肠系膜内淋巴结评估" = "Mesorectal LN",
  "直肠系膜外淋巴结评估" = "Extramesorectal LN",
  "CRM受累情况" = "CRM involvement",
  "EMVI受累情况" = "EMVI"
)

palette_contract <- c(
  neutral_dark = "#272727",
  neutral_mid = "#767676",
  neutral_light = "#D8D8D8",
  signal_blue = "#0F4D92",
  signal_teal = "#42949E",
  accent_orange = "#E28E2C",
  accent_red = "#D24B40",
  reasoner = "#0F4D92",
  qwen = "#42949E",
  dsr1 = "#E28E2C",
  direct = "#8F8F8F",
  rule = "#0F4D92",
  twostage = "#42949E"
)

pc <- function(name) unname(palette_contract[name])

theme_nature_contract <- function(base_size = 6.5, base_family = "Helvetica") {
  theme_classic(base_size = base_size, base_family = base_family) +
    theme(
      axis.line = element_line(linewidth = 0.35, colour = "black"),
      axis.ticks = element_line(linewidth = 0.35, colour = "black"),
      axis.title = element_text(size = base_size),
      axis.text = element_text(size = base_size - 0.5, colour = "black"),
      legend.title = element_text(size = base_size - 0.3),
      legend.text = element_text(size = base_size - 0.7),
      strip.text = element_text(size = base_size - 0.3, face = "bold"),
      strip.background = element_rect(fill = "white", colour = "black", linewidth = 0.25),
      plot.title = element_text(size = base_size + 0.6, face = "bold"),
      plot.subtitle = element_text(size = base_size - 0.2, colour = pc("neutral_mid")),
      panel.grid = element_blank(),
      plot.margin = margin(4, 4, 4, 4)
    )
}
theme_set(theme_nature_contract())

save_pub_r <- function(plot, filename, width_mm = 183, height_mm = 130, dpi = 600) {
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

clean_chr <- function(x) {
  y <- as.character(x)
  y[is.na(x)] <- NA_character_
  y <- stringr::str_squish(y)
  y[y == ""] <- NA_character_
  y[stringr::str_to_lower(y) %in% c("none", "na", "n/a", "null", "nan", "missing")] <- NA_character_
  y
}

normalize_code <- function(x) {
  y <- clean_chr(x)
  y <- stringr::str_replace(y, "[.]0$", "")
  y
}

normalize_length <- function(x) {
  y <- clean_chr(x)
  suppressWarnings(as.numeric(stringr::str_extract(y, "-?[0-9]+[.]?[0-9]*")))
}

standardize_risk <- function(x) {
  y <- clean_chr(x)
  out <- rep(NA_character_, length(y))
  yl <- stringr::str_to_lower(y)
  out[!is.na(y) & (stringr::str_detect(y, "低") | stringr::str_detect(yl, "^low$|low-risk|low risk"))] <- "低"
  out[!is.na(y) & (stringr::str_detect(y, "中") | stringr::str_detect(yl, "intermediate|medium|mid"))] <- "中"
  out[!is.na(y) & (stringr::str_detect(y, "高") | stringr::str_detect(yl, "^high$|high-risk|high risk"))] <- "高"
  out
}

text_scalar <- function(x) {
  if (length(x) == 0 || is.na(x)) return("")
  stringr::str_squish(as.character(x))
}

yes_no_unknown <- function(x, blank_as_false = FALSE) {
  s <- text_scalar(x)
  if (s == "") return(ifelse(blank_as_false, FALSE, NA))
  lower <- stringr::str_to_lower(s)
  if (lower %in% c("yes", "positive", "true", "1", "1.0", "n1", "n2")) return(TRUE)
  if (lower %in% c("no", "negative", "false", "none", "nan", "na", "n/a", "0", "0.0", "n0")) return(FALSE)
  if (stringr::str_detect(s, "无|未见|未发现|阴性|否")) return(FALSE)
  if (stringr::str_detect(s, "有|阳性|受累|受侵|侵犯|可疑|N1|N2")) return(TRUE)
  NA
}

feature_state_rule <- function(x, blank_as_false = FALSE) {
  yes_no_unknown(x, blank_as_false = blank_as_false)
}

extract_invasion_depth_state_rule <- function(depth_value, report_value) {
  depth_text <- stringr::str_to_upper(text_scalar(depth_value)) |>
    stringr::str_replace_all("\\s+", "")
  encoded_map <- c("1" = "T1", "1.0" = "T1", "2" = "T2", "2.0" = "T2",
                   "3" = "T3", "3.0" = "T3", "4" = "T4", "4.0" = "T4")
  if (depth_text %in% names(encoded_map)) return(encoded_map[[depth_text]])
  if (depth_text %in% c("", "0", "0.0", "NONE", "NAN", "NA", "N/A")) depth_text <- ""

  m <- stringr::str_match(depth_text, "T\\s*([1-4])\\s*([A-Da-d]?)")
  if (!is.na(m[1, 1])) return(paste0("T", m[1, 2], stringr::str_to_lower(m[1, 3])))

  report <- text_scalar(report_value)
  if (report == "") return("")
  t4_patterns <- c(
    "腹膜返折.{0,12}(受累|受侵|侵犯)", "(受累|受侵|侵犯).{0,12}腹膜返折",
    "乙状结肠.{0,12}(受累|受侵|侵犯)", "(受累|受侵|侵犯).{0,12}乙状结肠",
    "(侵犯|受侵).{0,12}(膀胱|前列腺|子宫|宫颈|阴道|盆壁|骶前|精囊)",
    "(膀胱|前列腺|子宫|宫颈|阴道|盆壁|骶前|精囊).{0,12}(受侵|侵犯)"
  )
  if (any(stringr::str_detect(report, t4_patterns))) return("T4")
  if (stringr::str_detect(report, "累及管壁全层|肠壁全层|浆膜面毛糙|浆膜面不光滑|突破肌层|肌层连续性欠佳|系膜脂肪间隙模糊|直肠周围脂肪间隙模糊|邻近系膜脂肪间隙模糊|外膜")) return("T3")
  if (stringr::str_detect(report, "累及固有肌层|侵犯固有肌层|累及肌层|侵犯肌层")) return("T2")
  if (stringr::str_detect(report, "黏膜下|粘膜下|局限于黏膜|局限于粘膜")) return("T1")
  ""
}

parse_anorectal_distance_cm <- function(report_value) {
  report <- text_scalar(report_value)
  if (report == "") return(NA_real_)
  pattern <- "(距肛缘|距肛门|距离肛门|距离肛缘|下缘距肛缘|下缘距肛门|下缘距离肛门|下缘距离肛缘)约?\\s*([0-9]+(?:\\.[0-9]+)?)\\s*(cm|厘米|mm|毫米)"
  m <- stringr::str_match(report, regex(pattern, ignore_case = TRUE))
  if (is.na(m[1, 1])) return(NA_real_)
  value <- as.numeric(m[1, 3])
  unit <- stringr::str_to_lower(m[1, 4])
  if (unit %in% c("mm", "毫米")) value / 10 else value
}

low_tumor_state_rule <- function(location_value, report_value) {
  location <- text_scalar(location_value)
  encoded_map <- c("1" = FALSE, "1.0" = FALSE, "2" = FALSE, "2.0" = FALSE,
                   "3" = TRUE, "3.0" = TRUE, "4" = FALSE, "4.0" = FALSE,
                   "5" = TRUE, "5.0" = TRUE, "6" = TRUE, "6.0" = TRUE,
                   "7" = FALSE, "7.0" = FALSE)
  if (location %in% names(encoded_map)) return(encoded_map[[location]])
  if (stringr::str_to_lower(location) %in% c("none", "nan", "na", "n/a", "0", "0.0")) location <- ""
  if (location != "" && stringr::str_detect(location, "下段|低位|肛管|中下段|直肠全段|全段")) return(TRUE)
  if (location != "" && stringr::str_detect(location, "上段|中段|中上段|乙状结肠交界区")) return(FALSE)

  report <- text_scalar(report_value)
  if (stringr::str_detect(report, "直肠下段|低位直肠|累及肛管|中下段")) return(TRUE)
  if (stringr::str_detect(report, "直肠上段|直肠中段|中上段|直肠乙状结肠交界区")) return(FALSE)
  distance_cm <- parse_anorectal_distance_cm(report)
  if (!is.na(distance_cm)) return(distance_cm <= 5)
  NA
}

high_invasion_depth_state_rule <- function(invasion_depth_state) {
  if (is.na(invasion_depth_state) || invasion_depth_state == "") return(NA)
  invasion_depth_state %in% c("T4", "T4b", "T4c", "T4d")
}

intermediate_by_low_invasion_depth_state_rule <- function(invasion_depth_state, location_value, report_value) {
  if (!(invasion_depth_state %in% c("T2", "T3", "T3a", "T3b", "T3c", "T3d"))) return(FALSE)
  low_state <- low_tumor_state_rule(location_value, report_value)
  if (is.na(low_state)) return(NA)
  low_state
}

classify_esmo_rule <- function(location, invasion_depth_raw, iln, eln, crm, emvi, report) {
  invasion_depth_state <- extract_invasion_depth_state_rule(invasion_depth_raw, report)
  high_states <- c(
    feature_state_rule(crm, blank_as_false = TRUE),
    feature_state_rule(emvi, blank_as_false = TRUE),
    feature_state_rule(eln, blank_as_false = TRUE),
    high_invasion_depth_state_rule(invasion_depth_state)
  )
  if (any(high_states %in% TRUE)) return("高")
  if (any(is.na(high_states))) return(NA_character_)

  intermediate_states <- c(
    feature_state_rule(iln, blank_as_false = TRUE),
    ifelse(invasion_depth_state == "", NA, invasion_depth_state %in% c("T3c", "T3d", "T4a")),
    intermediate_by_low_invasion_depth_state_rule(invasion_depth_state, location, report)
  )
  if (any(intermediate_states %in% TRUE)) return("中")
  if (any(is.na(intermediate_states))) return(NA_character_)
  "低"
}

display_risk <- function(x) {
  factor(risk_level_labels[x], levels = risk_level_labels)
}

metric_from_vectors <- function(truth, pred, levels) {
  truth <- as.character(truth)
  pred <- as.character(pred)
  keep <- !is.na(truth)
  truth <- truth[keep]
  pred <- pred[keep]
  n <- length(truth)
  if (n == 0) {
    return(tibble(
      n = 0L, accuracy = NA_real_, macro_f1 = NA_real_,
      weighted_f1 = NA_real_, failure_rate = NA_real_
    ))
  }
  pred_cmp <- pred
  pred_cmp[is.na(pred_cmp)] <- "__invalid__"
  accuracy <- mean(pred_cmp == truth)
  class_rows <- lapply(levels, function(lv) {
    support <- sum(truth == lv)
    tp <- sum(truth == lv & pred_cmp == lv)
    fp <- sum(truth != lv & pred_cmp == lv)
    fn <- sum(truth == lv & pred_cmp != lv)
    precision <- ifelse(tp + fp == 0, 0, tp / (tp + fp))
    recall <- ifelse(tp + fn == 0, NA_real_, tp / (tp + fn))
    f1 <- ifelse(is.na(recall) || precision + recall == 0, 0, 2 * precision * recall / (precision + recall))
    tibble(class = lv, support = support, precision = precision, recall = recall, f1 = f1)
  }) |> bind_rows()
  class_rows <- class_rows |> filter(support > 0)
  tibble(
    n = n,
    accuracy = accuracy,
    macro_f1 = mean(class_rows$f1),
    weighted_f1 = weighted.mean(class_rows$f1, class_rows$support),
    failure_rate = mean(is.na(pred))
  )
}

macro_f1_fast <- function(truth, pred, levels) {
  truth <- as.character(truth)
  pred <- as.character(pred)
  keep <- !is.na(truth)
  truth <- truth[keep]
  pred <- pred[keep]
  if (length(truth) == 0) return(NA_real_)
  pred_cmp <- pred
  pred_cmp[is.na(pred_cmp)] <- "__invalid__"
  f1_vals <- numeric(0)
  for (lv in levels) {
    support <- sum(truth == lv)
    if (support == 0) next
    tp <- sum(truth == lv & pred_cmp == lv)
    fp <- sum(truth != lv & pred_cmp == lv)
    fn <- sum(truth == lv & pred_cmp != lv)
    precision <- ifelse(tp + fp == 0, 0, tp / (tp + fp))
    recall <- ifelse(tp + fn == 0, NA_real_, tp / (tp + fn))
    f1_vals <- c(f1_vals, ifelse(is.na(recall) || precision + recall == 0, 0, 2 * precision * recall / (precision + recall)))
  }
  mean(f1_vals)
}

class_metrics_from_vectors <- function(truth, pred, levels) {
  truth <- as.character(truth)
  pred <- as.character(pred)
  keep <- !is.na(truth)
  truth <- truth[keep]
  pred <- pred[keep]
  pred_cmp <- pred
  pred_cmp[is.na(pred_cmp)] <- "__invalid__"
  lapply(levels, function(lv) {
    support <- sum(truth == lv)
    tp <- sum(truth == lv & pred_cmp == lv)
    fp <- sum(truth != lv & pred_cmp == lv)
    fn <- sum(truth == lv & pred_cmp != lv)
    precision <- ifelse(tp + fp == 0, 0, tp / (tp + fp))
    recall <- ifelse(tp + fn == 0, NA_real_, tp / (tp + fn))
    f1 <- ifelse(is.na(recall) || precision + recall == 0, 0, 2 * precision * recall / (precision + recall))
    tibble(class = lv, support = support, precision = precision, recall = recall, f1 = f1)
  }) |> bind_rows()
}

weighted_kappa <- function(truth, pred, levels = risk_levels) {
  truth <- factor(truth, levels = levels)
  pred <- factor(pred, levels = levels)
  keep <- !is.na(truth) & !is.na(pred)
  truth <- truth[keep]
  pred <- pred[keep]
  if (length(truth) == 0) return(NA_real_)
  obs <- table(truth, pred)
  obs <- obs[levels, levels, drop = FALSE]
  n <- sum(obs)
  if (n == 0) return(NA_real_)
  row_m <- rowSums(obs)
  col_m <- colSums(obs)
  exp <- outer(row_m, col_m) / n
  k <- length(levels)
  weights <- outer(seq_len(k), seq_len(k), function(i, j) ((i - j)^2) / ((k - 1)^2))
  obs_dis <- sum(weights * obs) / n
  exp_dis <- sum(weights * exp) / n
  if (exp_dis == 0) return(NA_real_)
  1 - obs_dis / exp_dis
}

exact_mcnemar <- function(ref_correct, cmp_correct) {
  b <- sum(ref_correct & !cmp_correct, na.rm = TRUE)
  c <- sum(!ref_correct & cmp_correct, na.rm = TRUE)
  if (b + c == 0) return(1)
  min(1, 2 * stats::pbinom(min(b, c), size = b + c, prob = 0.5))
}

bootstrap_macro_f1 <- function(truth, pred, levels, b = B_BOOT) {
  n <- length(truth)
  if (n == 0) return(rep(NA_real_, b))
  vapply(seq_len(b), function(i) {
    idx <- sample.int(n, n, replace = TRUE)
    macro_f1_fast(truth[idx], pred[idx], levels)
  }, numeric(1))
}

bootstrap_accuracy_ci <- function(truth, pred, b = B_BOOT) {
  n <- length(truth)
  pred_cmp <- pred
  pred_cmp[is.na(pred_cmp)] <- "__invalid__"
  replicate(b, {
    idx <- sample.int(n, n, replace = TRUE)
    mean(pred_cmp[idx] == truth[idx])
  })
}

parse_esmo_method <- function(path) {
  stem <- basename(path) |>
    stringr::str_remove("[.]xlsx$") |>
    stringr::str_remove("^ESMO_")
  if (stringr::str_detect(stem, "_direct$")) {
    model <- stringr::str_remove(stem, "_direct$")
    return(tibble(
      method_key = paste0(model, "_direct"),
      method_label = paste(model_labels[[model]], "direct"),
      method_family = "Direct",
      extractor = model,
      stratifier = NA_character_
    ))
  }
  if (stringr::str_detect(stem, "_rule$")) {
    model <- stringr::str_remove(stem, "_rule$")
    return(tibble(
      method_key = paste0(model, "_rule"),
      method_label = paste(model_labels[[model]], "+ rule"),
      method_family = "Rule",
      extractor = model,
      stratifier = "rule"
    ))
  }
  if (stringr::str_detect(stem, "_2stage$")) {
    pair <- stringr::str_remove(stem, "_2stage$")
    parts <- stringr::str_split(pair, "-", simplify = TRUE)
    return(tibble(
      method_key = paste0(parts[1], "_to_", parts[2]),
      method_label = paste(model_labels[[parts[1]]], "->", model_labels[[parts[2]]]),
      method_family = "Two-stage",
      extractor = parts[1],
      stratifier = parts[2]
    ))
  }
  stop("Unrecognized ESMO method filename: ", path)
}

load_esmo_cohort <- function(cohort, data_dir) {
  gt <- readxl::read_excel(file.path(data_dir, "ESMO_GT.xlsx")) |>
    transmute(
      patient_id = as.character(patient_id),
      truth = standardize_risk(.data[["分险分层金标准"]])
    )
  files <- list.files(data_dir, pattern = "^ESMO_.*[.]xlsx$", full.names = TRUE)
  files <- files[!grepl("ESMO_GT[.]xlsx$", files)]
  pred_cases <- lapply(files, function(f) {
    meta <- parse_esmo_method(f)
    d <- readxl::read_excel(f)
    value_col <- intersect(c("ESMO", "ESMO风险分层"), names(d))[1]
    if (is.na(value_col)) stop("No ESMO prediction column in ", f)
    pred <- d |>
      transmute(
        patient_id = as.character(patient_id),
        pred_raw = as.character(.data[[value_col]]),
        pred = standardize_risk(.data[[value_col]]),
        has_model_row = TRUE
      ) |>
      distinct(patient_id, .keep_all = TRUE)
    gt |>
      left_join(pred, by = "patient_id") |>
      mutate(
        cohort = cohort,
        method_key = meta$method_key,
        method_label = meta$method_label,
        method_family = meta$method_family,
        extractor = meta$extractor,
        stratifier = meta$stratifier,
        has_model_row = ifelse(is.na(has_model_row), FALSE, has_model_row),
        is_failure = is.na(pred),
        is_correct = !is.na(pred) & pred == truth,
        failure_detail = case_when(
          !has_model_row ~ "missing row",
          has_model_row & is.na(pred) ~ "invalid/missing label",
          TRUE ~ "valid label"
        )
      )
  }) |>
    bind_rows()
  audit <- lapply(files, function(f) {
    meta <- parse_esmo_method(f)
    d <- readxl::read_excel(f)
    value_col <- intersect(c("ESMO", "ESMO风险分层"), names(d))[1]
    pred_ids <- unique(as.character(d$patient_id))
    gt_ids <- unique(as.character(gt$patient_id))
    tibble(
      cohort = cohort,
      data_type = "ESMO risk",
      method_key = meta$method_key,
      method_label = meta$method_label,
      method_family = meta$method_family,
      n_gt = length(gt_ids),
      n_model_rows = length(pred_ids),
      n_matched = length(intersect(gt_ids, pred_ids)),
      n_missing_rows = length(setdiff(gt_ids, pred_ids)),
      n_extra_rows = length(setdiff(pred_ids, gt_ids)),
      n_invalid_labels = sum(is.na(standardize_risk(d[[value_col]]))),
      source_file = basename(f)
    )
  }) |>
    bind_rows()
  list(cases = pred_cases, audit = audit)
}

load_fe_cohort <- function(cohort, data_dir) {
  gt <- readxl::read_excel(file.path(data_dir, "FE_GT_encode.xlsx")) |>
    mutate(patient_id = as.character(patient_id)) |>
    select(patient_id, all_of(feature_cols))
  model_files <- tibble(
    model_key = c("qwen3", "dsr1", "reasoner"),
    model_label = unname(model_labels[c("qwen3", "dsr1", "reasoner")]),
    path = file.path(data_dir, c("FE_qwen3_encode.xlsx", "FE_dsr1_encode.xlsx", "FE_reasoner_encode.xlsx"))
  )
  cat_cases <- lapply(seq_len(nrow(model_files)), function(i) {
    mf <- model_files[i, ]
    pred_wide <- readxl::read_excel(mf$path) |>
      mutate(patient_id = as.character(patient_id)) |>
      select(patient_id, all_of(feature_cols)) |>
      distinct(patient_id, .keep_all = TRUE)
    gt_long <- gt |>
      select(patient_id, all_of(categorical_features)) |>
      pivot_longer(
        -patient_id,
        names_to = "feature",
        values_to = "truth_raw",
        values_transform = list(truth_raw = as.character)
      ) |>
      mutate(truth = normalize_code(truth_raw))
    pred_long <- pred_wide |>
      select(patient_id, all_of(categorical_features)) |>
      pivot_longer(
        -patient_id,
        names_to = "feature",
        values_to = "pred_raw",
        values_transform = list(pred_raw = as.character)
      ) |>
      mutate(pred = normalize_code(pred_raw), has_model_row = TRUE)
    gt_long |>
      left_join(pred_long, by = c("patient_id", "feature")) |>
      mutate(
        cohort = cohort,
        model_key = mf$model_key,
        model_label = mf$model_label,
        has_model_row = ifelse(is.na(has_model_row), FALSE, has_model_row),
        pred = ifelse(has_model_row, pred, NA_character_),
        feature_label = feature_labels[feature],
        is_correct = !is.na(pred) & pred == truth,
        is_failure = is.na(pred)
      )
  }) |>
    bind_rows()
  length_cases <- lapply(seq_len(nrow(model_files)), function(i) {
    mf <- model_files[i, ]
    pred_wide <- readxl::read_excel(mf$path) |>
      mutate(patient_id = as.character(patient_id)) |>
      select(patient_id, all_of(length_feature)) |>
      distinct(patient_id, .keep_all = TRUE)
    gt |>
      select(patient_id, all_of(length_feature)) |>
      rename(truth_raw = all_of(length_feature)) |>
      mutate(truth_raw = as.character(truth_raw)) |>
      left_join(
        pred_wide |>
          rename(pred_raw = all_of(length_feature)) |>
          mutate(pred_raw = as.character(pred_raw)) |>
          mutate(has_model_row = TRUE),
        by = "patient_id"
      ) |>
      mutate(
        cohort = cohort,
        model_key = mf$model_key,
        model_label = mf$model_label,
        feature = length_feature,
        feature_label = feature_labels[[length_feature]],
        truth = normalize_length(truth_raw),
        pred = normalize_length(pred_raw),
        has_model_row = ifelse(is.na(has_model_row), FALSE, has_model_row),
        pred = ifelse(has_model_row, pred, NA_real_),
        abs_error_mm = abs(pred - truth),
        within_10mm = !is.na(truth) & !is.na(pred) & abs_error_mm <= 10,
        is_failure = is.na(pred)
      )
  }) |>
    bind_rows()
  audit <- lapply(seq_len(nrow(model_files)), function(i) {
    mf <- model_files[i, ]
    d <- readxl::read_excel(mf$path)
    pred_ids <- unique(as.character(d$patient_id))
    gt_ids <- unique(as.character(gt$patient_id))
    tibble(
      cohort = cohort,
      data_type = "Feature extraction",
      method_key = mf$model_key,
      method_label = mf$model_label,
      method_family = "Feature extraction",
      n_gt = length(gt_ids),
      n_model_rows = length(pred_ids),
      n_matched = length(intersect(gt_ids, pred_ids)),
      n_missing_rows = length(setdiff(gt_ids, pred_ids)),
      n_extra_rows = length(setdiff(pred_ids, gt_ids)),
      n_invalid_labels = sum(is.na(normalize_code(as.matrix(d[feature_cols])))),
      source_file = basename(mf$path)
    )
  }) |>
    bind_rows()
  list(categorical = cat_cases, length = length_cases, audit = audit)
}

load_gt_rule_cohort <- function(cohort, data_dir) {
  readxl::read_excel(file.path(data_dir, "FE_GT_encode.xlsx")) |>
    mutate(
      patient_id = as.character(patient_id),
      gt_rule = pmap_chr(
        list(
          .data[["肿瘤的位置"]],
          .data[["肿瘤浸润深度"]],
          .data[["直肠系膜内淋巴结评估"]],
          .data[["直肠系膜外淋巴结评估"]],
          .data[["CRM受累情况"]],
          .data[["EMVI受累情况"]],
          .data[["Report"]]
        ),
        classify_esmo_rule
      ),
      cohort = cohort
    ) |>
    select(cohort, patient_id, gt_rule)
}

message("Loading ESMO risk data...")
esmo_internal <- load_esmo_cohort("Internal", internal_dir)
esmo_external <- load_esmo_cohort("External", external_dir)
risk_cases <- bind_rows(esmo_internal$cases, esmo_external$cases) |>
  mutate(
    cohort = factor(cohort, levels = c("Internal", "External")),
    method_family = factor(method_family, levels = c("Rule", "Two-stage", "Direct"))
  )
risk_audit <- bind_rows(esmo_internal$audit, esmo_external$audit)

message("Loading feature extraction data...")
fe_internal <- load_fe_cohort("Internal", internal_dir)
fe_external <- load_fe_cohort("External", external_dir)
fe_cat_cases <- bind_rows(fe_internal$categorical, fe_external$categorical) |>
  mutate(
    cohort = factor(cohort, levels = c("Internal", "External")),
    model_label = factor(model_label, levels = model_order),
    feature_label = factor(feature_label, levels = feature_labels[categorical_features])
  )
fe_length_cases <- bind_rows(fe_internal$length, fe_external$length) |>
  mutate(
    cohort = factor(cohort, levels = c("Internal", "External")),
    model_label = factor(model_label, levels = model_order)
  )
fe_audit <- bind_rows(fe_internal$audit, fe_external$audit)
gt_rule_cases <- bind_rows(
  load_gt_rule_cohort("Internal", internal_dir),
  load_gt_rule_cohort("External", external_dir)
) |>
  mutate(cohort = factor(cohort, levels = c("Internal", "External")))

cohort_summary <- risk_cases |>
  filter(method_key == "reasoner_rule") |>
  distinct(cohort, patient_id, truth) |>
  count(cohort, truth, name = "n") |>
  group_by(cohort) |>
  mutate(total = sum(n), proportion = n / total, risk_level = risk_level_labels[truth]) |>
  ungroup()

expected_counts <- tibble(
  cohort = c("Internal", "External"),
  expected_n = c(195L, 222L)
)
observed_counts <- risk_cases |>
  filter(method_key == "reasoner_rule") |>
  distinct(cohort, patient_id) |>
  count(cohort, name = "observed_n") |>
  mutate(cohort = as.character(cohort))
data_count_checks <- expected_counts |>
  left_join(observed_counts, by = "cohort") |>
  mutate(pass = observed_n == expected_n)
if (!all(data_count_checks$pass)) {
  stop("Data count check failed: ", paste(capture.output(print(data_count_checks)), collapse = "\n"))
}

message("Computing risk-stratification metrics...")
risk_metrics_itd <- risk_cases |>
  group_by(cohort, method_key, method_label, method_family, extractor, stratifier) |>
  group_modify(~ metric_from_vectors(.x$truth, .x$pred, risk_levels)) |>
  ungroup() |>
  mutate(analysis_set = "Intention-to-diagnose")

risk_metrics_cc <- risk_cases |>
  filter(!is.na(pred)) |>
  group_by(cohort, method_key, method_label, method_family, extractor, stratifier) |>
  group_modify(~ metric_from_vectors(.x$truth, .x$pred, risk_levels)) |>
  ungroup() |>
  mutate(analysis_set = "Complete-case")

risk_metrics <- bind_rows(risk_metrics_itd, risk_metrics_cc)

risk_per_class <- risk_cases |>
  group_by(cohort, method_key, method_label, method_family) |>
  group_modify(~ class_metrics_from_vectors(.x$truth, .x$pred, risk_levels)) |>
  ungroup() |>
  mutate(class_label = factor(risk_level_labels[class], levels = risk_level_labels))

message("Bootstrapping risk-stratification macro-F1 CIs...")
risk_bootstrap <- risk_cases |>
  group_by(cohort, method_key, method_label, method_family) |>
  group_modify(~ {
    vals <- bootstrap_macro_f1(.x$truth, .x$pred, risk_levels)
    tibble(boot_id = seq_along(vals), macro_f1 = vals)
  }) |>
  ungroup()

risk_ci <- risk_bootstrap |>
  group_by(cohort, method_key, method_label, method_family) |>
  summarise(
    macro_f1_boot_mean = mean(macro_f1, na.rm = TRUE),
    macro_f1_low = quantile(macro_f1, 0.025, na.rm = TRUE),
    macro_f1_high = quantile(macro_f1, 0.975, na.rm = TRUE),
    .groups = "drop"
  )

reference_key <- "reasoner_rule"
risk_pairwise <- risk_cases |>
  group_by(cohort) |>
  group_modify(~ {
    ref <- .x |> filter(method_key == reference_key) |> select(patient_id, truth, ref_pred = pred)
    methods <- sort(unique(.x$method_key))
    rows <- lapply(setdiff(methods, reference_key), function(mk) {
      cmp <- .x |> filter(method_key == mk) |> select(patient_id, truth, method_label, method_family, cmp_pred = pred)
      joined <- ref |> inner_join(cmp, by = c("patient_id", "truth"))
      ref_correct <- !is.na(joined$ref_pred) & joined$ref_pred == joined$truth
      cmp_correct <- !is.na(joined$cmp_pred) & joined$cmp_pred == joined$truth
      n <- nrow(joined)
      diffs <- replicate(B_BOOT, {
        idx <- sample.int(n, n, replace = TRUE)
        macro_f1_fast(joined$truth[idx], joined$cmp_pred[idx], risk_levels) -
          macro_f1_fast(joined$truth[idx], joined$ref_pred[idx], risk_levels)
      })
      tibble(
        comparator_key = mk,
        comparator_label = joined$method_label[1],
        comparator_family = joined$method_family[1],
        reference_key = reference_key,
        reference_label = "DeepSeek-Reasoner + rule",
        macro_f1_difference = metric_from_vectors(joined$truth, joined$cmp_pred, risk_levels)$macro_f1 -
          metric_from_vectors(joined$truth, joined$ref_pred, risk_levels)$macro_f1,
        diff_low = quantile(diffs, 0.025, na.rm = TRUE),
        diff_high = quantile(diffs, 0.975, na.rm = TRUE),
        bootstrap_p_two_sided = min(1, 2 * min(mean(diffs <= 0, na.rm = TRUE), mean(diffs >= 0, na.rm = TRUE))),
        mcnemar_p = exact_mcnemar(ref_correct, cmp_correct)
      )
    })
    bind_rows(rows) |>
      mutate(
        bootstrap_p_holm = p.adjust(bootstrap_p_two_sided, method = "holm"),
        mcnemar_p_holm = p.adjust(mcnemar_p, method = "holm")
      )
  }) |>
  ungroup()

message("Computing feature-extraction metrics...")
fe_feature_metrics <- fe_cat_cases |>
  group_by(cohort, model_key, model_label, feature, feature_label) |>
  group_modify(~ {
    levels <- sort(unique(.x$truth[!is.na(.x$truth)]))
    metric_from_vectors(.x$truth, .x$pred, levels)
  }) |>
  ungroup() |>
  mutate(metric_type = "Categorical feature")

fe_overall_metrics <- fe_cat_cases |>
  group_by(cohort, model_key, model_label) |>
  group_modify(~ {
    feature_metric <- .x |>
      group_by(feature) |>
      group_modify(~ {
        levels <- sort(unique(.x$truth[!is.na(.x$truth)]))
        metric_from_vectors(.x$truth, .x$pred, levels)
      }) |>
      ungroup()
    all_levels <- sort(unique(.x$truth[!is.na(.x$truth)]))
    pooled <- metric_from_vectors(.x$truth, .x$pred, all_levels)
    tibble(
      categorical_accuracy = pooled$accuracy,
      categorical_macro_f1 = mean(feature_metric$macro_f1, na.rm = TRUE),
      categorical_weighted_f1 = pooled$weighted_f1,
      categorical_failure_rate = mean(is.na(.x$pred))
    )
  }) |>
  ungroup()

length_metrics <- fe_length_cases |>
  group_by(cohort, model_key, model_label) |>
  summarise(
    n = n(),
    n_truth_available = sum(!is.na(truth)),
    n_pred_available = sum(!is.na(pred)),
    missing_rate = mean(is.na(pred)),
    mae_mm = mean(abs_error_mm, na.rm = TRUE),
    median_abs_error_mm = median(abs_error_mm, na.rm = TRUE),
    within_10mm_rate = mean(within_10mm[!is.na(truth)], na.rm = TRUE),
    pearson_r = suppressWarnings(cor(truth, pred, use = "complete.obs")),
    .groups = "drop"
  )

fe_heat_data <- bind_rows(
  fe_feature_metrics |>
    transmute(cohort, model_key, model_label, feature, feature_label, metric = "Macro-F1", value = macro_f1, failure_rate),
  length_metrics |>
    transmute(
      cohort, model_key, model_label,
      feature = length_feature,
      feature_label = factor(feature_labels[[length_feature]], levels = feature_labels[feature_cols]),
      metric = "Within 10 mm",
      value = within_10mm_rate,
      failure_rate = missing_rate
    )
) |>
  mutate(
    cohort = factor(as.character(cohort), levels = c("Internal", "External")),
    model_label = factor(as.character(model_label), levels = model_order),
    feature_label = factor(as.character(feature_label), levels = feature_labels[feature_cols])
  )

fe_confusion <- fe_cat_cases |>
  mutate(
    truth_display = ifelse(is.na(truth), "Missing truth", truth),
    pred_display = ifelse(is.na(pred), "Invalid/missing", pred)
  ) |>
  count(cohort, model_key, model_label, feature, feature_label, truth_display, pred_display, name = "n") |>
  group_by(cohort, model_key, model_label, feature, feature_label, truth_display) |>
  mutate(row_total = sum(n), row_percent = n / row_total) |>
  ungroup()

message("Preparing error analysis...")
rule_feature_error <- risk_cases |>
  filter(method_family == "Rule") |>
  select(cohort, patient_id, method_key, method_label, truth, pred, is_correct, is_failure, extractor) |>
  left_join(
    fe_cat_cases |>
      mutate(
        feature_mismatch = case_when(
          is.na(truth) & is.na(pred) ~ FALSE,
          is.na(truth) & !is.na(pred) ~ TRUE,
          !is.na(truth) & is.na(pred) ~ TRUE,
          pred != truth ~ TRUE,
          TRUE ~ FALSE
        )
      ) |>
      group_by(cohort, patient_id, model_key) |>
      summarise(
        any_feature_mismatch = any(feature_mismatch, na.rm = TRUE),
        n_feature_mismatch = sum(feature_mismatch, na.rm = TRUE),
        .groups = "drop"
      ),
    by = c("cohort", "patient_id", "extractor" = "model_key")
  ) |>
  mutate(
    any_feature_mismatch = ifelse(is.na(any_feature_mismatch), FALSE, any_feature_mismatch),
    n_feature_mismatch = ifelse(is.na(n_feature_mismatch), 0L, n_feature_mismatch)
  ) |>
  select(cohort, patient_id, method_key, any_feature_mismatch, n_feature_mismatch)

risk_error_cases <- risk_cases |>
  left_join(rule_feature_error, by = c("cohort", "patient_id", "method_key")) |>
  left_join(gt_rule_cases, by = c("cohort", "patient_id")) |>
  mutate(
    truth_score = match(truth, risk_levels),
    pred_score = match(pred, risk_levels),
    reference_rule_discordance = method_family == "Rule" & !is.na(gt_rule) & pred == gt_rule & pred != truth,
    error_type = case_when(
      is_correct ~ "Correct",
      is_failure ~ "Missing/invalid output",
      truth == "高" & pred %in% c("低", "中") ~ "High-risk undercalling",
      reference_rule_discordance ~ "Reference-rule discordance",
      method_family == "Rule" & any_feature_mismatch ~ "Feature extraction error",
      method_family == "Rule" ~ "Reference-rule discordance",
      abs(truth_score - pred_score) == 1 ~ "Adjacent-risk misclassification",
      TRUE ~ "Other non-adjacent error"
    )
  )

error_type_levels <- c(
  "Correct", "Feature extraction error", "Reference-rule discordance",
  "Adjacent-risk misclassification", "High-risk undercalling",
  "Other non-adjacent error", "Missing/invalid output"
)
risk_error_summary <- risk_error_cases |>
  mutate(error_type = factor(error_type, levels = error_type_levels)) |>
  count(cohort, method_key, method_label, method_family, error_type, name = "n") |>
  group_by(cohort, method_key, method_label) |>
  mutate(total = sum(n), proportion = n / total) |>
  ungroup()

feature_error_contrib <- risk_error_cases |>
  filter(cohort == "External", method_family == "Rule", !is_correct, !is_failure) |>
  select(cohort, patient_id, method_key, method_label, extractor) |>
  left_join(
    fe_cat_cases |>
      mutate(
        feature_mismatch = case_when(
          is.na(truth) & is.na(pred) ~ FALSE,
          is.na(truth) & !is.na(pred) ~ TRUE,
          !is.na(truth) & is.na(pred) ~ TRUE,
          pred != truth ~ TRUE,
          TRUE ~ FALSE
        )
      ) |>
      select(cohort, patient_id, model_key, feature, feature_label, feature_mismatch),
    by = c("cohort", "patient_id", "extractor" = "model_key")
  ) |>
  group_by(method_key, method_label, feature, feature_label) |>
  summarise(
    n_error_cases = n_distinct(patient_id),
    n_with_feature_error = sum(feature_mismatch, na.rm = TRUE),
    feature_error_rate = n_with_feature_error / n_error_cases,
    .groups = "drop"
  )

message("Loading reader-study data...")
load_reader_file <- function(path, reader, condition, time_col = NULL, pred_col) {
  d <- readxl::read_excel(path)
  id_col <- names(d)[1]
  out <- d |>
    transmute(
      patient_id = as.character(.data[[id_col]]),
      reader = reader,
      condition = condition,
      pred_raw = as.character(.data[[pred_col]]),
      pred = standardize_risk(.data[[pred_col]]),
      time_seconds = if (!is.null(time_col)) suppressWarnings(as.numeric(.data[[time_col]])) else NA_real_
    )
  out
}

reader_internal <- bind_rows(
  load_reader_file(
    file.path(reader_dir, "副本高年资医师直肠癌原始报告的风险等级评估..xlsx"),
    "Senior reader", "Original report", "评估时间（s）", "医师1风险等级评估"
  ),
  load_reader_file(
    file.path(reader_dir, "副本高年资医师直肠癌结构化报告的风险等级评估.xlsx"),
    "Senior reader", "Structured report", "评估时间（s）", "医师1风险等级评估"
  ),
  load_reader_file(
    file.path(reader_dir, "副本低年资直肠癌原始报告的风险等级评估..xlsx"),
    "Junior reader", "Original report", NULL, "（分险分层）医师2"
  ),
  load_reader_file(
    file.path(reader_dir, "副本低年资直肠癌结构化报告的风险等级评估.xlsx"),
    "Junior reader", "Structured report", NULL, "（分险分层）医师2"
  )
) |>
  left_join(
    readxl::read_excel(file.path(internal_dir, "ESMO_GT.xlsx")) |>
      transmute(patient_id = as.character(patient_id), truth = standardize_risk(.data[["分险分层金标准"]])),
    by = "patient_id"
  ) |>
  mutate(
    cohort = "Internal",
    condition = factor(condition, levels = c("Original report", "Structured report")),
    reader = factor(reader, levels = c("Senior reader", "Junior reader")),
    is_correct = !is.na(pred) & pred == truth
  )

external_reader_path <- file.path(reader_dir, "ESMO_READER.xlsx")
reader_external <- if (file.exists(external_reader_path)) {
  ext <- readxl::read_excel(external_reader_path) |>
    transmute(
      patient_id = as.character(patient_id),
      `External reader 1` = standardize_risk(.data[["医师1分险分层"]]),
      `External reader 2` = standardize_risk(.data[["医师2分险分层"]])
    ) |>
    pivot_longer(-patient_id, names_to = "reader", values_to = "pred") |>
    left_join(
      readxl::read_excel(file.path(external_dir, "ESMO_GT.xlsx")) |>
        transmute(patient_id = as.character(patient_id), truth = standardize_risk(.data[["分险分层金标准"]])),
      by = "patient_id"
    ) |>
    mutate(cohort = "External", condition = "Reader assessment", is_correct = !is.na(pred) & pred == truth)
  ext
} else {
  tibble()
}

reader_metrics_internal <- reader_internal |>
  group_by(reader, condition) |>
  group_modify(~ {
    metric <- metric_from_vectors(.x$truth, .x$pred, risk_levels)
    acc_boot <- bootstrap_accuracy_ci(.x$truth, .x$pred)
    metric |>
      mutate(
        accuracy_low = quantile(acc_boot, 0.025, na.rm = TRUE),
        accuracy_high = quantile(acc_boot, 0.975, na.rm = TRUE),
        weighted_kappa = weighted_kappa(.x$truth, .x$pred, risk_levels)
      )
  }) |>
  ungroup() |>
  mutate(cohort = "Internal")

reader_metrics_external <- if (nrow(reader_external) > 0) {
  reader_external |>
    group_by(reader, condition) |>
    group_modify(~ {
      metric <- metric_from_vectors(.x$truth, .x$pred, risk_levels)
      acc_boot <- bootstrap_accuracy_ci(.x$truth, .x$pred)
      metric |>
        mutate(
          accuracy_low = quantile(acc_boot, 0.025, na.rm = TRUE),
          accuracy_high = quantile(acc_boot, 0.975, na.rm = TRUE),
          weighted_kappa = weighted_kappa(.x$truth, .x$pred, risk_levels)
        )
    }) |>
    ungroup() |>
    mutate(cohort = "External")
} else {
  tibble()
}

reader_metrics <- bind_rows(reader_metrics_internal, reader_metrics_external)

reader_time <- reader_internal |>
  filter(reader == "Senior reader", !is.na(time_seconds)) |>
  select(patient_id, condition, time_seconds) |>
  pivot_wider(names_from = condition, values_from = time_seconds) |>
  mutate(delta_seconds = `Structured report` - `Original report`)

reader_confusion <- bind_rows(
  reader_internal |>
    mutate(reader_label = paste(reader, condition, sep = ": ")),
  reader_external |>
    mutate(reader_label = paste(reader, condition, sep = ": "))
) |>
  mutate(
    truth_display = risk_level_labels[truth],
    pred_display = ifelse(is.na(pred), "Invalid/missing", risk_level_labels[pred])
  ) |>
  count(cohort, reader_label, truth_display, pred_display, name = "n") |>
  group_by(cohort, reader_label, truth_display) |>
  mutate(row_total = sum(n), row_percent = n / row_total) |>
  ungroup()

message("Writing source data and tables...")
write_csv_utf8(cohort_summary, file.path(table_dir, "cohort_summary.csv"))
write_csv_utf8(risk_cases |> select(-pred_raw), file.path(src_dir, "risk_case_predictions.csv"))
write_csv_utf8(risk_metrics |> left_join(risk_ci, by = c("cohort", "method_key", "method_label", "method_family")), file.path(table_dir, "risk_stratification_metrics.csv"))
write_csv_utf8(risk_per_class, file.path(table_dir, "risk_per_class_metrics.csv"))
write_csv_utf8(risk_pairwise, file.path(table_dir, "risk_pairwise_comparisons.csv"))
write_csv_utf8(risk_bootstrap, file.path(src_dir, "risk_bootstrap_macro_f1.csv"))
write_csv_utf8(risk_audit, file.path(table_dir, "risk_failure_audit.csv"))
write_csv_utf8(fe_cat_cases |> select(-truth_raw, -pred_raw), file.path(src_dir, "feature_categorical_case_predictions.csv"))
write_csv_utf8(fe_length_cases |> select(-truth_raw, -pred_raw), file.path(src_dir, "feature_length_case_predictions.csv"))
write_csv_utf8(fe_feature_metrics, file.path(table_dir, "feature_extraction_metrics_by_feature.csv"))
write_csv_utf8(fe_overall_metrics, file.path(table_dir, "feature_extraction_overall_metrics.csv"))
write_csv_utf8(length_metrics, file.path(table_dir, "feature_length_metrics.csv"))
write_csv_utf8(fe_confusion, file.path(src_dir, "feature_confusion_source_data.csv"))
write_csv_utf8(fe_audit, file.path(table_dir, "feature_failure_audit.csv"))
write_csv_utf8(risk_error_cases |> select(-pred_raw), file.path(src_dir, "risk_error_case_taxonomy.csv"))
write_csv_utf8(risk_error_summary, file.path(table_dir, "risk_error_summary.csv"))
write_csv_utf8(feature_error_contrib, file.path(table_dir, "feature_error_contribution.csv"))
write_csv_utf8(reader_internal |> select(-pred_raw), file.path(src_dir, "reader_internal_case_predictions.csv"))
write_csv_utf8(reader_external, file.path(src_dir, "reader_external_case_predictions.csv"))
write_csv_utf8(reader_metrics, file.path(table_dir, "reader_study_metrics.csv"))
write_csv_utf8(reader_time, file.path(table_dir, "reader_time_paired_senior.csv"))
write_csv_utf8(reader_confusion, file.path(src_dir, "reader_confusion_source_data.csv"))
write_csv_utf8(bind_rows(risk_audit, fe_audit), file.path(table_dir, "failure_audit_all.csv"))

selected_methods_main <- c(
  "reasoner_rule",
  "qwen3_rule",
  "dsr1_rule",
  "reasoner_to_reasoner",
  "qwen3_to_reasoner",
  "reasoner_direct",
  "qwen3_direct",
  "dsr1_direct"
)
confusion_methods <- c("reasoner_rule", "qwen3_rule", "reasoner_to_reasoner", "qwen3_direct")
selected_rule_methods <- c("reasoner_rule", "qwen3_rule")

method_order_main <- risk_metrics_itd |>
  filter(cohort == "External", method_key %in% selected_methods_main) |>
  arrange(desc(macro_f1)) |>
  pull(method_label)

method_family_colors <- c(
  "Rule" = pc("rule"),
  "Two-stage" = pc("twostage"),
  "Direct" = pc("direct")
)
cohort_colors <- c("Internal" = pc("neutral_mid"), "External" = pc("signal_blue"))
model_colors <- c(
  "DeepSeek-Reasoner" = pc("reasoner"),
  "Qwen3-8B" = pc("qwen"),
  "DeepSeek-R1-8B" = pc("dsr1")
)

message("Drawing Figure 1...")
fig1_a <- fe_heat_data |>
  ggplot(aes(x = feature_label, y = model_label, fill = value)) +
  geom_tile(colour = "white", linewidth = 0.35) +
  geom_text(aes(label = percent(value, accuracy = 1)), size = 1.7, colour = "black") +
  facet_wrap(~ cohort, nrow = 1) +
  scale_fill_gradient(low = "#F2F2F2", high = pc("signal_blue"), limits = c(0, 1), labels = percent) +
  labs(x = NULL, y = NULL, fill = "Performance", title = "Feature-level extraction performance") +
  theme(axis.text.x = element_text(angle = 35, hjust = 1), legend.position = "right")

fig1_b_data <- fe_overall_metrics |>
  select(cohort, model_label, categorical_accuracy, categorical_macro_f1, categorical_failure_rate) |>
  pivot_longer(c(categorical_accuracy, categorical_macro_f1, categorical_failure_rate), names_to = "metric", values_to = "value") |>
  mutate(
    metric = recode(
      metric,
      categorical_accuracy = "Accuracy",
      categorical_macro_f1 = "Macro-F1",
      categorical_failure_rate = "Missing/invalid"
    ),
    model_label = factor(as.character(model_label), levels = rev(model_order))
  )
fig1_b <- fig1_b_data |>
  ggplot(aes(x = value, y = model_label, colour = cohort)) +
  geom_point(size = 1.8, position = position_dodge(width = 0.45)) +
  facet_wrap(~ metric, nrow = 1, scales = "free_x") +
  scale_x_continuous(labels = percent, limits = c(0, NA), breaks = scales::breaks_pretty(n = 3)) +
  scale_colour_manual(values = cohort_colors) +
  labs(x = NULL, y = NULL, colour = NULL, title = "Overall categorical extraction") +
  theme(legend.position = "top")

fig1_c <- length_metrics |>
  mutate(model_label = factor(as.character(model_label), levels = rev(model_order))) |>
  ggplot(aes(x = mae_mm, y = model_label, colour = cohort)) +
  geom_point(size = 1.9, position = position_dodge(width = 0.45)) +
  scale_colour_manual(values = cohort_colors) +
  scale_x_continuous(expand = expansion(mult = c(0.02, 0.08))) +
  labs(x = "Mean absolute error (mm)", y = NULL, colour = NULL, title = "Tumor length extraction") +
  theme(legend.position = "top")

fig1_d <- fe_heat_data |>
  ggplot(aes(x = feature_label, y = model_label, fill = failure_rate)) +
  geom_tile(colour = "white", linewidth = 0.35) +
  geom_text(aes(label = percent(failure_rate, accuracy = 1)), size = 1.7, colour = "black") +
  facet_wrap(~ cohort, nrow = 1) +
  scale_fill_gradient(low = "#F7F7F7", high = pc("accent_red"), labels = percent) +
  labs(x = NULL, y = NULL, fill = "Failure", title = "Missing/invalid feature outputs") +
  theme(axis.text.x = element_text(angle = 35, hjust = 1), legend.position = "right")

fig1 <- (((fig1_a / fig1_b) | (fig1_c / fig1_d)) +
  plot_annotation(tag_levels = "a")) &
  theme(plot.tag = element_text(size = 8, face = "bold"))
save_pub_r(fig1, file.path(fig_dir, "Figure_1_feature_extraction_performance"), 183, 155)
write_csv_utf8(fe_heat_data, file.path(src_dir, "Figure_1_feature_extraction_performance_source_data.csv"))

message("Drawing Figure 2...")
fig2_data <- risk_metrics_itd |>
  filter(method_key %in% selected_methods_main, cohort == "External") |>
  left_join(risk_ci, by = c("cohort", "method_key", "method_label", "method_family")) |>
  mutate(method_label = factor(method_label, levels = rev(method_order_main)))
fig2_a <- fig2_data |>
  ggplot(aes(x = macro_f1, y = method_label, colour = method_family)) +
  geom_errorbarh(aes(xmin = macro_f1_low, xmax = macro_f1_high), height = 0.18, linewidth = 0.45) +
  geom_point(size = 1.9) +
  geom_vline(xintercept = fig2_data$macro_f1[fig2_data$method_key == reference_key], linetype = "dashed", linewidth = 0.3, colour = pc("neutral_mid")) +
  scale_x_continuous(labels = percent, limits = c(0, 1)) +
  scale_colour_manual(values = method_family_colors) +
  labs(x = "External macro-F1 (95% bootstrap CI)", y = NULL, colour = NULL, title = "External validation primary endpoint") +
  theme(legend.position = "top")

gap_data <- risk_metrics_itd |>
  filter(method_key %in% selected_methods_main) |>
  mutate(method_label = factor(method_label, levels = rev(method_order_main)))
fig2_b <- gap_data |>
  ggplot(aes(x = macro_f1, y = method_label, group = method_label)) +
  geom_line(linewidth = 0.35, colour = pc("neutral_light")) +
  geom_point(aes(colour = cohort), size = 1.6) +
  scale_x_continuous(labels = percent, limits = c(0, 1)) +
  scale_colour_manual(values = cohort_colors) +
  labs(x = "Macro-F1", y = NULL, colour = NULL, title = "Internal-to-external generalization") +
  theme(legend.position = "top")

fig2_c <- fig2_data |>
  ggplot(aes(x = failure_rate, y = method_label, fill = method_family)) +
  geom_col(width = 0.62) +
  scale_x_continuous(labels = percent, limits = c(0, max(fig2_data$failure_rate, na.rm = TRUE) * 1.25 + 0.01)) +
  scale_fill_manual(values = method_family_colors) +
  labs(x = "Missing/invalid output rate", y = NULL, fill = NULL, title = "External failure rate") +
  theme(legend.position = "none")

fig2_d <- risk_per_class |>
  filter(cohort == "External", method_key %in% c("reasoner_rule", "qwen3_rule", "reasoner_to_reasoner", "qwen3_direct")) |>
  mutate(method_label = factor(method_label, levels = rev(c("DeepSeek-Reasoner + rule", "Qwen3-8B + rule", "DeepSeek-Reasoner -> DeepSeek-Reasoner", "Qwen3-8B direct")))) |>
  ggplot(aes(x = class_label, y = method_label, fill = f1)) +
  geom_tile(colour = "white", linewidth = 0.35) +
  geom_text(aes(label = percent(f1, accuracy = 1)), size = 1.8) +
  scale_fill_gradient(low = "#F2F2F2", high = pc("signal_blue"), limits = c(0, 1), labels = percent) +
  labs(x = "Risk class", y = NULL, fill = "F1", title = "External per-class F1") +
  theme(legend.position = "right")

fig2 <- (((fig2_a | fig2_c) / (fig2_b | fig2_d)) +
  plot_layout(heights = c(1, 1.25)) +
  plot_annotation(tag_levels = "a")) &
  theme(plot.tag = element_text(size = 8, face = "bold"))
save_pub_r(fig2, file.path(fig_dir, "Figure_2_external_validation_esmo_risk"), 183, 155)
write_csv_utf8(fig2_data, file.path(src_dir, "Figure_2_external_validation_primary_source_data.csv"))

message("Drawing Figure 3...")
external_exclusion_file <- file.path(src_dir, "external_low_quality_report_exclusions_20_13_7_11.csv")
locked_external_exclusion_ids <- character()
if (file.exists(external_exclusion_file)) {
  external_exclusions <- read.csv(external_exclusion_file, check.names = FALSE, fileEncoding = "UTF-8-BOM")
  if ("patient_id" %in% names(external_exclusions)) {
    locked_external_exclusion_ids <- as.character(external_exclusions$patient_id)
  }
}

fig3_cases_all <- fe_length_cases |>
  mutate(
    patient_id = as.character(patient_id),
    excluded_locked_external = cohort == "External" & patient_id %in% locked_external_exclusion_ids
  )

fig3_cases <- fig3_cases_all |>
  filter(!excluded_locked_external) |>
  mutate(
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

fig3_metrics <- fig3_cases |>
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
  mutate(across(where(is.numeric), ~ round(.x, 4)))

fig3_error_band <- fig3_cases |>
  filter(truth_available) |>
  count(cohort, model_label, error_band, name = "n") |>
  group_by(cohort, model_label) |>
  mutate(total = sum(n), proportion = n / total) |>
  ungroup()

fig3_qwen_external_audit <- fig3_cases |>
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

write_csv_utf8(fig3_cases_all |> select(-truth_raw, -pred_raw), file.path(src_dir, "Figure_3_tumor_length_agreement_all_cases_source_data.csv"))
write_csv_utf8(fig3_cases |> select(-truth_raw, -pred_raw), file.path(src_dir, "Figure_3_tumor_length_agreement_source_data.csv"))
write_csv_utf8(fig3_metrics, file.path(table_dir, "Figure_3_tumor_length_agreement_metrics.csv"))
write_csv_utf8(fig3_error_band, file.path(src_dir, "Figure_3_tumor_length_error_band_source_data.csv"))
write_csv_utf8(fig3_qwen_external_audit, file.path(table_dir, "Figure_3_qwen_external_length_error_audit.csv"))

external_complete <- fig3_cases |>
  filter(cohort == "External", complete_case) |>
  mutate(
    model_label = factor(model_label, levels = model_order),
    model_short = factor(as.character(model_label), levels = model_order, labels = c("Reasoner", "Qwen", "DS-R1")),
    signed_error_plot = pmax(pmin(signed_error_mm, 80), -80),
    capped_error = abs(signed_error_mm) > 80,
    capped_label = ifelse(capped_error, ">|80| mm", "Within display")
  )

fig3_a <- external_complete |>
  ggplot(aes(x = abs_error_mm, colour = model_label)) +
  stat_ecdf(linewidth = 0.55) +
  geom_vline(xintercept = c(5, 10, 20), linetype = "dashed", linewidth = 0.25, colour = pc("neutral_mid")) +
  annotate("text", x = c(5, 10, 20), y = 0.06, label = c("5", "10", "20 mm"), angle = 90, vjust = -0.35, size = 2, colour = pc("neutral_mid")) +
  scale_x_continuous(trans = scales::pseudo_log_trans(sigma = 1), breaks = c(0, 5, 10, 20, 100, 1000)) +
  scale_y_continuous(labels = percent, limits = c(0, 1)) +
  scale_colour_manual(values = model_colors) +
  labs(x = "Absolute error (mm, pseudo-log scale)", y = "Cumulative proportion", colour = NULL, title = "External absolute-error distribution") +
  guides(colour = guide_legend(nrow = 1, byrow = TRUE)) +
  theme(legend.position = "bottom", legend.key.width = grid::unit(5, "mm"), legend.margin = margin(0, 0, 0, 0))

fig3_b <- external_complete |>
  ggplot(aes(x = truth, y = signed_error_plot, colour = model_label, shape = capped_label)) +
  annotate("rect", xmin = -Inf, xmax = Inf, ymin = -10, ymax = 10, fill = "#E8EEF5", alpha = 0.7) +
  geom_hline(yintercept = 0, linewidth = 0.3, colour = pc("neutral_dark")) +
  geom_hline(yintercept = c(-20, 20), linetype = "dotted", linewidth = 0.25, colour = pc("neutral_mid")) +
  geom_point(size = 1.25, alpha = 0.65, position = position_jitter(width = 0.25, height = 0.25)) +
  facet_wrap(~ model_short, nrow = 1) +
  scale_colour_manual(values = model_colors) +
  scale_shape_manual(values = c("Within display" = 16, ">|80| mm" = 17)) +
  scale_y_continuous(breaks = c(-80, -40, 0, 40, 80), labels = c("<-80", "-40", "0", "40", ">80")) +
  labs(x = "Reference length (mm)", y = "Prediction error (mm)", colour = NULL, shape = NULL, title = "External signed-error plot") +
  guides(colour = "none", shape = guide_legend(nrow = 1, byrow = TRUE)) +
  theme(legend.position = "bottom", legend.margin = margin(0, 0, 0, 0))

fig3_c_data <- fig3_metrics |>
  mutate(
    cohort = factor(as.character(cohort), levels = c("Internal", "External")),
    model_label = factor(as.character(model_label), levels = rev(model_order))
  ) |>
  select(cohort, model_label, within_10mm_itd_rate, missing_ref_available_rate, gross_error_gt50_rate) |>
  pivot_longer(c(within_10mm_itd_rate, missing_ref_available_rate, gross_error_gt50_rate), names_to = "metric", values_to = "value") |>
  mutate(
    metric = recode(
      metric,
      within_10mm_itd_rate = "Within +/-10 mm",
      missing_ref_available_rate = "Missing when ref available",
      gross_error_gt50_rate = ">50 mm error"
    ),
    metric = factor(metric, levels = c("Within +/-10 mm", "Missing when ref available", ">50 mm error"))
  )

fig3_c <- fig3_c_data |>
  ggplot(aes(x = value, y = model_label, colour = cohort)) +
  geom_point(size = 1.8, position = position_dodge(width = 0.45)) +
  facet_wrap(~ metric, nrow = 1, scales = "free_x") +
  scale_x_continuous(labels = percent, breaks = scales::breaks_pretty(n = 3)) +
  scale_colour_manual(values = cohort_colors) +
  labs(x = NULL, y = NULL, colour = NULL, title = "Clinically interpretable length metrics") +
  guides(colour = guide_legend(nrow = 1, byrow = TRUE)) +
  theme(legend.position = "bottom", legend.key.width = grid::unit(4, "mm"), legend.margin = margin(0, 0, 0, 0))

fig3_band_levels <- c("Exact", "<=5 mm", "5-10 mm", "10-20 mm", "20-50 mm", ">50 mm", "Missing/invalid prediction")
fig3_band_cols <- c(
  "Exact" = "#D8D8D8",
  "<=5 mm" = "#B4C0E4",
  "5-10 mm" = "#7884B4",
  "10-20 mm" = pc("signal_teal"),
  "20-50 mm" = pc("accent_orange"),
  ">50 mm" = pc("accent_red"),
  "Missing/invalid prediction" = pc("neutral_dark")
)
fig3_d <- fig3_error_band |>
  filter(cohort == "External", error_band != "No reference length") |>
  mutate(
    model_label = factor(model_label, levels = rev(model_order)),
    error_band = factor(error_band, levels = fig3_band_levels)
  ) |>
  ggplot(aes(x = proportion, y = model_label, fill = error_band)) +
  geom_col(width = 0.7) +
  scale_x_continuous(labels = percent) +
  scale_fill_manual(values = fig3_band_cols, drop = FALSE) +
  labs(x = "Share of external cases with reference length", y = NULL, fill = NULL, title = "External error-band audit") +
  guides(fill = guide_legend(nrow = 2, byrow = TRUE)) +
  theme(legend.position = "bottom", legend.key.size = grid::unit(3, "mm"), legend.margin = margin(0, 0, 0, 0))

fig3 <- ((fig3_a + fig3_b + plot_layout(widths = c(1, 1.35))) / fig3_c / fig3_d +
  plot_layout(heights = c(1.1, 0.85, 0.95)) +
  plot_annotation(tag_levels = "a")) &
  theme(plot.tag = element_text(size = 8, face = "bold"))

save_pub_r(fig3, file.path(fig_dir, "Figure_3_tumor_length_agreement"), 183, 180)

message("Drawing Figure 4...")
fig4_methods <- c("reasoner_rule", "qwen3_rule", "reasoner_to_reasoner", "qwen3_direct")
fig4_a_data <- risk_error_summary |>
  filter(cohort == "External", method_key %in% fig4_methods) |>
  mutate(
    method_label = factor(method_label, levels = rev(c("DeepSeek-Reasoner + rule", "Qwen3-8B + rule", "DeepSeek-Reasoner -> DeepSeek-Reasoner", "Qwen3-8B direct"))),
    error_type = factor(error_type, levels = error_type_levels),
    error_label = recode(
      as.character(error_type),
      "Correct" = "Correct",
      "Feature extraction error" = "Feat",
      "Reference-rule discordance" = "Ref-rule",
      "Adjacent-risk misclassification" = "Adj",
      "High-risk undercalling" = "High",
      "Other non-adjacent error" = "Other",
      "Missing/invalid output" = "Invalid"
    )
  )
error_colors <- c(
  "Correct" = "#D8D8D8",
  "Feat" = pc("signal_blue"),
  "Ref-rule" = pc("signal_teal"),
  "Adj" = pc("accent_orange"),
  "High" = pc("accent_red"),
  "Other" = "#9A4D8E",
  "Invalid" = "#272727"
)
fig4_a <- fig4_a_data |>
  mutate(error_label = factor(error_label, levels = names(error_colors))) |>
  ggplot(aes(x = proportion, y = method_label, fill = error_label)) +
  geom_col(width = 0.7) +
  scale_x_continuous(labels = percent) +
  scale_fill_manual(values = error_colors, drop = FALSE) +
  labs(x = "Proportion of external cases", y = NULL, fill = NULL, title = "Error taxonomy") +
  guides(fill = guide_legend(nrow = 2, byrow = TRUE)) +
  theme(legend.position = "bottom", legend.key.size = grid::unit(3, "mm"))

fig4_b <- feature_error_contrib |>
  filter(method_key %in% selected_rule_methods) |>
  mutate(
    feature_label = factor(feature_label, levels = rev(feature_labels[categorical_features])),
    method_short = recode(method_label, "DeepSeek-Reasoner + rule" = "Reasoner+rule", "Qwen3-8B + rule" = "Qwen+rule")
  ) |>
  ggplot(aes(x = feature_error_rate, y = feature_label, colour = method_short)) +
  geom_point(size = 1.8, position = position_dodge(width = 0.45)) +
  scale_x_continuous(labels = percent, limits = c(0, 1)) +
  scale_colour_manual(values = c("Reasoner+rule" = pc("reasoner"), "Qwen+rule" = pc("qwen"))) +
  labs(x = "Share of risk errors with feature mismatch", y = NULL, colour = NULL, title = "Feature contributors to rule errors") +
  theme(legend.position = "top")

fig4_c <- risk_error_cases |>
  filter(cohort == "External", method_key %in% fig4_methods, error_type == "High-risk undercalling") |>
  count(method_label, name = "n") |>
  complete(method_label = c("DeepSeek-Reasoner + rule", "Qwen3-8B + rule", "DeepSeek-Reasoner -> DeepSeek-Reasoner", "Qwen3-8B direct"), fill = list(n = 0)) |>
  mutate(method_label = factor(method_label, levels = rev(c("DeepSeek-Reasoner + rule", "Qwen3-8B + rule", "DeepSeek-Reasoner -> DeepSeek-Reasoner", "Qwen3-8B direct")))) |>
  ggplot(aes(x = n, y = method_label)) +
  geom_col(width = 0.65, fill = pc("accent_red")) +
  geom_text(aes(label = n), hjust = -0.2, size = 2) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.2))) +
  labs(x = "Number of high-risk undercalls", y = NULL, title = "Clinically critical errors")

fig4_d <- risk_audit |>
  filter(cohort == "External", method_key %in% fig4_methods) |>
  select(method_label, n_missing_rows, n_extra_rows, n_invalid_labels) |>
  pivot_longer(-method_label, names_to = "audit_type", values_to = "n") |>
  mutate(
    audit_type = recode(audit_type, n_missing_rows = "Missing", n_extra_rows = "Extra", n_invalid_labels = "Invalid"),
    method_label = factor(method_label, levels = rev(c("DeepSeek-Reasoner + rule", "Qwen3-8B + rule", "DeepSeek-Reasoner -> DeepSeek-Reasoner", "Qwen3-8B direct")))
  ) |>
  ggplot(aes(x = n, y = method_label, fill = audit_type)) +
  geom_col(position = "dodge", width = 0.65) +
  scale_fill_manual(values = c("Missing" = pc("neutral_mid"), "Extra" = pc("signal_teal"), "Invalid" = pc("accent_red"))) +
  labs(x = "Count", y = NULL, fill = NULL, title = "Output audit") +
  theme(legend.position = "top")

fig4 <- (((fig4_a / fig4_b) | (fig4_c / fig4_d)) +
  plot_annotation(tag_levels = "a")) &
  theme(plot.tag = element_text(size = 8, face = "bold"))
save_pub_r(fig4, file.path(fig_dir, "Figure_4_error_analysis"), 183, 155)
write_csv_utf8(fig4_a_data, file.path(src_dir, "Figure_4_error_taxonomy_source_data.csv"))

message("Drawing Figure 5...")
fig5_a <- reader_internal |>
  filter(reader == "Senior reader", !is.na(time_seconds)) |>
  ggplot(aes(x = condition, y = time_seconds, fill = condition)) +
  geom_violin(width = 0.72, colour = NA, alpha = 0.25, trim = TRUE) +
  geom_boxplot(width = 0.22, outlier.shape = NA, fill = "white", linewidth = 0.35) +
  geom_point(aes(colour = condition), size = 0.65, alpha = 0.28, position = position_jitter(width = 0.08, height = 0)) +
  scale_colour_manual(values = c("Original report" = pc("neutral_mid"), "Structured report" = pc("signal_blue"))) +
  scale_fill_manual(values = c("Original report" = pc("neutral_mid"), "Structured report" = pc("signal_blue"))) +
  labs(x = NULL, y = "Assessment time (s)", colour = NULL, fill = NULL, title = "Senior reader time") +
  theme(legend.position = "none")

fig5_b <- reader_metrics_internal |>
  mutate(reader = factor(reader, levels = c("Senior reader", "Junior reader"))) |>
  ggplot(aes(x = accuracy, y = reader, colour = condition)) +
  geom_errorbarh(aes(xmin = accuracy_low, xmax = accuracy_high), height = 0.18, position = position_dodge(width = 0.5), linewidth = 0.35) +
  geom_point(size = 1.8, position = position_dodge(width = 0.5)) +
  scale_x_continuous(labels = percent, limits = c(0.85, 1.01), breaks = c(0.85, 0.90, 0.95, 1.00)) +
  scale_colour_manual(values = c("Original report" = pc("neutral_mid"), "Structured report" = pc("signal_blue"))) +
  labs(x = "Accuracy (95% bootstrap CI)", y = NULL, colour = NULL, title = "Internal reader accuracy") +
  theme(legend.position = "top")

fig5_c <- reader_metrics_internal |>
  mutate(reader = factor(reader, levels = c("Senior reader", "Junior reader"))) |>
  ggplot(aes(x = weighted_kappa, y = reader, colour = condition)) +
  geom_point(size = 1.9, position = position_dodge(width = 0.5)) +
  scale_x_continuous(limits = c(0.85, 1.01), breaks = c(0.85, 0.90, 0.95, 1.00)) +
  scale_colour_manual(values = c("Original report" = pc("neutral_mid"), "Structured report" = pc("signal_blue"))) +
  labs(x = "Quadratic weighted kappa", y = NULL, colour = NULL, title = "Internal reader agreement") +
  theme(legend.position = "none")

fig5_d <- reader_metrics_external |>
  mutate(reader = factor(reader, levels = rev(unique(reader)))) |>
  ggplot(aes(x = accuracy, y = reader)) +
  geom_errorbarh(aes(xmin = accuracy_low, xmax = accuracy_high), height = 0.18, linewidth = 0.35, colour = pc("signal_teal")) +
  geom_point(size = 1.8, colour = pc("signal_teal")) +
  geom_text(aes(label = paste0("k=", sprintf("%.2f", weighted_kappa))), hjust = -0.1, size = 1.8) +
  scale_x_continuous(labels = percent, limits = c(0.85, 1.08), breaks = c(0.85, 0.90, 0.95, 1.00)) +
  labs(x = "External reader accuracy", y = NULL, title = "External reader benchmark")

fig5 <- (((fig5_a | fig5_b) / (fig5_c | fig5_d)) +
  plot_annotation(tag_levels = "a")) &
  theme(plot.tag = element_text(size = 8, face = "bold"))
save_pub_r(fig5, file.path(fig_dir, "Figure_5_reader_study"), 183, 130)
write_csv_utf8(reader_metrics, file.path(src_dir, "Figure_5_reader_study_source_data.csv"))

message("Drawing supplementary figures...")
all_method_order <- risk_metrics_itd |>
  filter(cohort == "External") |>
  arrange(desc(macro_f1)) |>
  pull(method_label)
sup1_data <- risk_metrics_itd |>
  left_join(risk_ci, by = c("cohort", "method_key", "method_label", "method_family")) |>
  mutate(method_label = factor(method_label, levels = rev(all_method_order)))
sup1 <- sup1_data |>
  ggplot(aes(x = macro_f1, y = method_label, colour = method_family)) +
  geom_errorbarh(aes(xmin = macro_f1_low, xmax = macro_f1_high), height = 0.13, linewidth = 0.25) +
  geom_point(aes(size = failure_rate), alpha = 0.9) +
  facet_wrap(~ cohort, nrow = 1) +
  scale_x_continuous(labels = percent, limits = c(0, 1)) +
  scale_colour_manual(values = method_family_colors) +
  scale_size_continuous(labels = percent, range = c(0.8, 2.8)) +
  labs(x = "Macro-F1 (95% bootstrap CI)", y = NULL, colour = NULL, size = "Failure", title = "All ESMO risk-stratification methods") +
  theme(legend.position = "bottom")
save_pub_r(sup1, file.path(fig_dir, "SupFig_1_all_esmo_methods"), 183, 190)
write_csv_utf8(sup1_data, file.path(src_dir, "SupFig_1_all_esmo_methods_source_data.csv"))

sup2_data <- fe_confusion |>
  filter(cohort == "External") |>
  mutate(
    model_label = factor(as.character(model_label), levels = model_order),
    feature_label = factor(as.character(feature_label), levels = feature_labels[categorical_features])
  )
sup2 <- sup2_data |>
  ggplot(aes(x = pred_display, y = truth_display, fill = row_percent)) +
  geom_tile(colour = "white", linewidth = 0.25) +
  geom_text(aes(label = ifelse(row_percent >= 0.08, percent(row_percent, accuracy = 1), "")), size = 1.35) +
  facet_grid(model_label ~ feature_label, scales = "free", space = "free") +
  scale_fill_gradient(low = "#F7F7F7", high = pc("signal_blue"), labels = percent) +
  labs(x = "Predicted code", y = "Reference code", fill = "Row %", title = "External feature-level confusion matrices") +
  theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 4.5), axis.text.y = element_text(size = 4.5))
save_pub_r(sup2, file.path(fig_dir, "SupFig_2_feature_confusion_matrices"), 183, 215)
write_csv_utf8(sup2_data, file.path(src_dir, "SupFig_2_feature_confusion_matrices_source_data.csv"))

sup3_boot <- risk_bootstrap |>
  filter(cohort == "External", method_key %in% selected_methods_main) |>
  mutate(method_label = factor(method_label, levels = rev(method_order_main)))
pair_diff_boot <- risk_cases |>
  filter(cohort == "External", method_key %in% selected_methods_main) |>
  group_by(method_key) |>
  group_modify(~ {
    ref <- risk_cases |> filter(cohort == "External", method_key == reference_key) |> select(patient_id, truth, ref_pred = pred)
    cmp <- .x |> select(patient_id, truth, cmp_pred = pred, method_label)
    joined <- ref |> inner_join(cmp, by = c("patient_id", "truth"))
    vals <- replicate(B_BOOT, {
      idx <- sample.int(nrow(joined), nrow(joined), replace = TRUE)
      macro_f1_fast(joined$truth[idx], joined$cmp_pred[idx], risk_levels) -
        macro_f1_fast(joined$truth[idx], joined$ref_pred[idx], risk_levels)
    })
    tibble(boot_id = seq_along(vals), diff_vs_reasoner_rule = vals, method_label = joined$method_label[1])
  }) |>
  ungroup() |>
  filter(method_key != reference_key) |>
  mutate(method_label = factor(method_label, levels = rev(setdiff(method_order_main, "DeepSeek-Reasoner + rule"))))
sup3_a <- sup3_boot |>
  ggplot(aes(x = macro_f1, y = method_label, fill = method_family)) +
  geom_violin(width = 0.82, linewidth = 0.2) +
  scale_x_continuous(labels = percent, limits = c(0, 1)) +
  scale_fill_manual(values = method_family_colors) +
  labs(x = "Bootstrap macro-F1", y = NULL, fill = NULL, title = "Bootstrap distributions") +
  theme(legend.position = "none")
sup3_b <- pair_diff_boot |>
  ggplot(aes(x = diff_vs_reasoner_rule, y = method_label)) +
  geom_vline(xintercept = 0, linetype = "dashed", linewidth = 0.3, colour = pc("neutral_mid")) +
  geom_violin(fill = pc("neutral_light"), colour = pc("neutral_dark"), linewidth = 0.2) +
  scale_x_continuous(labels = percent) +
  labs(x = "Macro-F1 difference vs Reasoner+rule", y = NULL, title = "Paired bootstrap differences")
sup3 <- ((sup3_a | sup3_b) +
  plot_annotation(tag_levels = "a")) &
  theme(plot.tag = element_text(size = 8, face = "bold"))
save_pub_r(sup3, file.path(fig_dir, "SupFig_3_bootstrap_distributions"), 183, 135)
write_csv_utf8(sup3_boot, file.path(src_dir, "SupFig_3_bootstrap_macro_f1_source_data.csv"))
write_csv_utf8(pair_diff_boot, file.path(src_dir, "SupFig_3_paired_difference_source_data.csv"))

sup4_data <- bind_rows(risk_audit, fe_audit) |>
  mutate(method_family = ifelse(is.na(method_family), data_type, as.character(method_family))) |>
  select(cohort, data_type, method_label, method_family, n_missing_rows, n_extra_rows, n_invalid_labels) |>
  pivot_longer(c(n_missing_rows, n_extra_rows, n_invalid_labels), names_to = "audit_type", values_to = "n") |>
  mutate(
    audit_type = recode(audit_type, n_missing_rows = "Missing rows", n_extra_rows = "Extra rows", n_invalid_labels = "Invalid labels"),
    data_type = factor(data_type, levels = c("Feature extraction", "ESMO risk"))
  )
sup4 <- sup4_data |>
  ggplot(aes(x = n, y = method_label, fill = audit_type)) +
  geom_col(position = "dodge", width = 0.72) +
  facet_grid(data_type ~ cohort, scales = "free_y", space = "free_y") +
  scale_fill_manual(values = c("Missing rows" = pc("neutral_mid"), "Extra rows" = pc("signal_teal"), "Invalid labels" = pc("accent_red"))) +
  labs(x = "Count", y = NULL, fill = NULL, title = "Failure-mode audit") +
  theme(legend.position = "bottom")
save_pub_r(sup4, file.path(fig_dir, "SupFig_4_failure_mode_audit"), 183, 210)
write_csv_utf8(sup4_data, file.path(src_dir, "SupFig_4_failure_mode_audit_source_data.csv"))

sup5 <- reader_confusion |>
  mutate(
    truth_display = factor(truth_display, levels = rev(risk_level_labels)),
    pred_display = factor(pred_display, levels = c(risk_level_labels, "Invalid/missing"))
  ) |>
  ggplot(aes(x = pred_display, y = truth_display, fill = row_percent)) +
  geom_tile(colour = "white", linewidth = 0.3) +
  geom_text(aes(label = paste0(n, "\n", percent(row_percent, accuracy = 1))), size = 1.45, lineheight = 0.9) +
  facet_wrap(~ reader_label, ncol = 3) +
  scale_fill_gradient(low = "#F7F7F7", high = pc("signal_blue"), labels = percent) +
  labs(x = "Reader risk class", y = "Reference risk class", fill = "Row %", title = "Reader confusion matrices") +
  coord_equal() +
  theme(axis.text.x = element_text(angle = 35, hjust = 1, size = 5))
save_pub_r(sup5, file.path(fig_dir, "SupFig_5_reader_confusion_matrices"), 183, 150)
write_csv_utf8(reader_confusion, file.path(src_dir, "SupFig_5_reader_confusion_matrices_source_data.csv"))

message("Writing QA notes...")
sanity_checks <- tibble(
  check = c(
    "External DeepSeek-Reasoner + rule macro-F1",
    "External Qwen3-8B + rule macro-F1",
    "Internal DeepSeek-Reasoner + rule macro-F1"
  ),
  observed = c(
    risk_metrics_itd |> filter(cohort == "External", method_key == "reasoner_rule") |> pull(macro_f1),
    risk_metrics_itd |> filter(cohort == "External", method_key == "qwen3_rule") |> pull(macro_f1),
    risk_metrics_itd |> filter(cohort == "Internal", method_key == "reasoner_rule") |> pull(macro_f1)
  ),
  expected_approx = c(0.88, 0.71, 0.89),
  tolerance = c(0.03, 0.03, 0.03)
) |>
  mutate(pass = abs(observed - expected_approx) <= tolerance)
write_csv_utf8(sanity_checks, file.path(qa_dir, "sanity_checks.csv"))

figure_contracts <- tibble(
  figure = c(
    "Figure 1", "Figure 2", "Figure 3", "Figure 4", "Figure 5",
    "SupFig 1", "SupFig 2", "SupFig 3", "SupFig 4", "SupFig 5"
  ),
  core_conclusion = c(
    "LLMs differ substantially in feature extraction reliability, with DeepSeek-Reasoner preserving performance across internal and external cohorts.",
    "Feature extraction followed by deterministic ESMO rules provides the strongest externally validated risk stratification.",
    "Tumor length extraction is better evaluated by agreement and clinically interpretable error thresholds than by correlation alone.",
    "Most clinically relevant failures can be separated into invalid outputs, feature-driven rule errors, and high-risk undercalling.",
    "Structured reports improve or preserve reader risk assessment while reducing senior reader assessment time.",
    "All risk-stratification methods are transparently benchmarked across internal and external cohorts.",
    "Feature-level confusion matrices identify which structured variables are stable or fragile externally.",
    "Bootstrap distributions show uncertainty and paired differences versus the recommended rule-based method.",
    "Failure auditing documents missing rows, extra rows, and invalid labels for reproducibility.",
    "Reader confusion matrices provide case-level support for clinical-reader performance claims."
  ),
  archetype = "quantitative grid",
  backend = "R/ggplot2/patchwork",
  primary_analysis = c(
    "Intention-to-diagnose; missing or invalid model output counted as incorrect",
    "Intention-to-diagnose; missing or invalid model output counted as incorrect",
    "Continuous tumor-length agreement; missing or invalid output counted as failure for threshold metrics; locked external low-quality report exclusions applied",
    "Intention-to-diagnose; missing or invalid model output counted as incorrect",
    "Intention-to-diagnose; missing or invalid model output counted as incorrect",
    "Intention-to-diagnose; missing or invalid model output counted as incorrect",
    "Intention-to-diagnose; missing or invalid model output counted as incorrect",
    "Intention-to-diagnose; missing or invalid model output counted as incorrect",
    "Intention-to-diagnose; missing or invalid model output counted as incorrect",
    "Intention-to-diagnose; missing or invalid model output counted as incorrect"
  )
)
write_csv_utf8(figure_contracts, file.path(qa_dir, "figure_contracts.csv"))

qa_lines <- c(
  "# Revision Figure QA Notes",
  "",
  paste("Generated:", format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z")),
  "Backend: R/ggplot2/patchwork only for plotting, previewing, and export.",
  "Export formats: editable SVG, PDF, 600 dpi TIFF, and PNG preview for every figure.",
  "Primary analysis: intention-to-diagnose; missing/invalid outputs counted as incorrect.",
  "Complete-case metrics are exported as supplementary tables only.",
  "Reader-study note: junior reader files contain timestamps rather than per-case duration, so time analysis is restricted to the senior reader.",
  "Privacy note: exported source data omit original report text and retain only patient_id, labels, predictions, and derived metrics.",
  "",
  "## Data Count Checks",
  paste(capture.output(print(data_count_checks)), collapse = "\n"),
  "",
  "## Sanity Checks",
  paste(capture.output(print(sanity_checks)), collapse = "\n"),
  "",
  "## Session Info",
  paste(capture.output(sessionInfo()), collapse = "\n")
)
writeLines(qa_lines, file.path(qa_dir, "QA_notes.md"), useBytes = TRUE)
writeLines(capture.output(sessionInfo()), file.path(qa_dir, "R_sessionInfo.txt"), useBytes = TRUE)

message("Done. Outputs written to: ", out_dir)
