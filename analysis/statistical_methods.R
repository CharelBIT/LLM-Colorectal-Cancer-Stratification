# Dependency-free reference implementations for the revised manuscript.

DEFAULT_SEED <- 20260621L
DEFAULT_BOOTSTRAPS <- 2000L
RISK_LEVELS <- c("low", "intermediate", "high")

as_itd_prediction <- function(prediction) {
  value <- as.character(prediction)
  value[is.na(value) | trimws(value) == ""] <- "__invalid__"
  value
}

class_metrics_itd <- function(truth, prediction, levels) {
  truth <- as.character(truth)
  prediction <- as_itd_prediction(prediction)
  keep <- !is.na(truth) & truth %in% levels
  truth <- truth[keep]
  prediction <- prediction[keep]

  rows <- lapply(levels, function(level) {
    support <- sum(truth == level)
    tp <- sum(truth == level & prediction == level)
    fp <- sum(truth != level & prediction == level)
    fn <- sum(truth == level & prediction != level)
    precision <- if (tp + fp == 0) 0 else tp / (tp + fp)
    recall <- if (tp + fn == 0) NA_real_ else tp / (tp + fn)
    f1 <- if (is.na(recall) || precision + recall == 0) {
      0
    } else {
      2 * precision * recall / (precision + recall)
    }
    data.frame(
      class = level,
      support = support,
      precision = precision,
      recall = recall,
      f1 = f1,
      stringsAsFactors = FALSE
    )
  })
  do.call(rbind, rows)
}

metrics_itd <- function(truth, prediction, levels = RISK_LEVELS) {
  truth <- as.character(truth)
  raw_prediction <- as.character(prediction)
  prediction <- as_itd_prediction(raw_prediction)
  keep <- !is.na(truth) & truth %in% levels
  truth <- truth[keep]
  prediction <- prediction[keep]
  raw_prediction <- raw_prediction[keep]
  if (length(truth) == 0L) stop("No valid reference labels")

  per_class <- class_metrics_itd(truth, prediction, levels)
  present <- per_class$support > 0L
  data.frame(
    n = length(truth),
    accuracy = mean(prediction == truth),
    macro_f1 = mean(per_class$f1[present]),
    weighted_f1 = weighted.mean(
      per_class$f1[present], per_class$support[present]
    ),
    failure_rate = mean(
      is.na(raw_prediction) | trimws(raw_prediction) == ""
    )
  )
}

bootstrap_metric <- function(
  truth,
  prediction,
  statistic = function(t, p) metrics_itd(t, p)$macro_f1,
  b = DEFAULT_BOOTSTRAPS,
  seed = DEFAULT_SEED
) {
  if (length(truth) != length(prediction)) stop("Vector lengths differ")
  if (length(truth) == 0L) stop("No observations")
  set.seed(seed)
  values <- replicate(b, {
    index <- sample.int(length(truth), length(truth), replace = TRUE)
    statistic(truth[index], prediction[index])
  })
  c(
    estimate = statistic(truth, prediction),
    lower = unname(stats::quantile(values, 0.025, na.rm = TRUE)),
    upper = unname(stats::quantile(values, 0.975, na.rm = TRUE))
  )
}

paired_bootstrap_difference <- function(
  truth,
  reference,
  comparator,
  statistic = function(t, p) metrics_itd(t, p)$macro_f1,
  b = DEFAULT_BOOTSTRAPS,
  seed = DEFAULT_SEED
) {
  if (length(unique(c(length(truth), length(reference), length(comparator)))) != 1L) {
    stop("Vector lengths differ")
  }
  set.seed(seed)
  differences <- replicate(b, {
    index <- sample.int(length(truth), length(truth), replace = TRUE)
    statistic(truth[index], comparator[index]) -
      statistic(truth[index], reference[index])
  })
  observed <- statistic(truth, comparator) - statistic(truth, reference)
  c(
    difference = observed,
    lower = unname(stats::quantile(differences, 0.025, na.rm = TRUE)),
    upper = unname(stats::quantile(differences, 0.975, na.rm = TRUE)),
    p_two_sided = min(
      1,
      2 * min(mean(differences <= 0, na.rm = TRUE),
              mean(differences >= 0, na.rm = TRUE))
    )
  )
}

exact_mcnemar <- function(truth, reference, comparator) {
  truth <- as.character(truth)
  reference_correct <- as_itd_prediction(reference) == truth
  comparator_correct <- as_itd_prediction(comparator) == truth
  b <- sum(reference_correct & !comparator_correct, na.rm = TRUE)
  c_value <- sum(!reference_correct & comparator_correct, na.rm = TRUE)
  p_value <- if (b + c_value == 0L) {
    1
  } else {
    min(1, 2 * stats::pbinom(min(b, c_value), b + c_value, 0.5))
  }
  c(reference_only_correct = b, comparator_only_correct = c_value, p = p_value)
}

holm_adjust <- function(p_values) stats::p.adjust(p_values, method = "holm")

quadratic_weighted_kappa <- function(
  truth,
  prediction,
  levels = RISK_LEVELS,
  invalid_as_maximum_disagreement = FALSE
) {
  truth <- as.character(truth)
  prediction <- as.character(prediction)
  keep <- !is.na(truth) & truth %in% levels
  truth <- truth[keep]
  prediction <- prediction[keep]
  invalid <- is.na(prediction) | !prediction %in% levels

  truth_index <- match(truth, levels)
  prediction_index <- match(prediction, levels)
  if (invalid_as_maximum_disagreement) {
    prediction_index[invalid] <- ifelse(
      truth_index[invalid] <= ceiling(length(levels) / 2),
      length(levels),
      1L
    )
  } else {
    valid <- !invalid
    truth_index <- truth_index[valid]
    prediction_index <- prediction_index[valid]
  }
  if (length(truth_index) == 0L) return(NA_real_)

  observed <- table(
    factor(truth_index, levels = seq_along(levels)),
    factor(prediction_index, levels = seq_along(levels))
  )
  n <- sum(observed)
  expected <- outer(rowSums(observed), colSums(observed)) / n
  weights <- outer(
    seq_along(levels), seq_along(levels),
    function(i, j) ((i - j) ^ 2) / ((length(levels) - 1) ^ 2)
  )
  observed_disagreement <- sum(weights * observed) / n
  expected_disagreement <- sum(weights * expected) / n
  if (expected_disagreement == 0) return(NA_real_)
  1 - observed_disagreement / expected_disagreement
}

ordinal_error_severity <- function(truth, prediction, levels = RISK_LEVELS) {
  truth_index <- match(as.character(truth), levels)
  prediction_index <- match(as.character(prediction), levels)
  invalid <- is.na(prediction_index)
  distance <- abs(prediction_index - truth_index)
  result <- ifelse(
    invalid,
    "invalid_or_missing",
    ifelse(distance == 0, "correct", ifelse(distance == 1, "one_level", "two_level"))
  )
  factor(
    result,
    levels = c("correct", "one_level", "two_level", "invalid_or_missing")
  )
}

repeatability_summary <- function(first, second) {
  if (!identical(dim(first), dim(second))) stop("Run dimensions differ")
  exact <- first == second
  exact[is.na(first) & is.na(second)] <- TRUE
  exact[is.na(exact)] <- FALSE
  data.frame(
    n_cases = nrow(exact),
    n_fields = ncol(exact),
    feature_level_agreement = mean(exact),
    complete_case_agreement = mean(rowSums(exact) == ncol(exact))
  )
}

continuous_agreement <- function(truth, prediction) {
  truth <- suppressWarnings(as.numeric(truth))
  prediction <- suppressWarnings(as.numeric(prediction))
  complete <- !is.na(truth) & !is.na(prediction)
  x <- truth[complete]
  y <- prediction[complete]
  if (length(x) < 2L) stop("At least two complete pairs are required")
  error <- y - x
  variance_x <- stats::var(x)
  variance_y <- stats::var(y)
  ccc <- (2 * stats::cov(x, y)) /
    (variance_x + variance_y + (mean(x) - mean(y)) ^ 2)
  data.frame(
    n_total = length(truth),
    n_complete = length(x),
    missing_rate = mean(is.na(prediction)),
    mae = mean(abs(error)),
    median_absolute_error = stats::median(abs(error)),
    rmse = sqrt(mean(error ^ 2)),
    ccc = ccc,
    bland_altman_bias = mean(error),
    bland_altman_lower = mean(error) - 1.96 * stats::sd(error),
    bland_altman_upper = mean(error) + 1.96 * stats::sd(error)
  )
}
