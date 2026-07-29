#!/usr/bin/env Rscript

source(file.path("analysis", "statistical_methods.R"))

truth <- c("low", "intermediate", "high", "low")
reference <- c("low", "intermediate", "high", "low")
comparator <- c("low", NA, "intermediate", "low")

metrics <- metrics_itd(truth, comparator)
stopifnot(metrics$n == 4L)
stopifnot(abs(metrics$accuracy - 0.5) < 1e-12)
stopifnot(abs(metrics$failure_rate - 0.25) < 1e-12)

mcnemar <- exact_mcnemar(truth, reference, comparator)
stopifnot(mcnemar[["reference_only_correct"]] == 2L)
stopifnot(mcnemar[["comparator_only_correct"]] == 0L)

bootstrap <- bootstrap_metric(truth, comparator, b = 50L)
stopifnot(all(c("estimate", "lower", "upper") %in% names(bootstrap)))

severity <- ordinal_error_severity(truth, comparator)
stopifnot(as.character(severity[2]) == "invalid_or_missing")
stopifnot(as.character(severity[3]) == "one_level")

first <- data.frame(a = c("x", "y"), b = c(NA, "z"))
second <- data.frame(a = c("x", "n"), b = c(NA, "z"))
repeatability <- repeatability_summary(first, second)
stopifnot(abs(repeatability$feature_level_agreement - 0.75) < 1e-12)
stopifnot(abs(repeatability$complete_case_agreement - 0.5) < 1e-12)

agreement <- continuous_agreement(c(10, 20, 30), c(11, 19, 30))
stopifnot(agreement$n_complete == 3L)
stopifnot(abs(agreement$mae - 2 / 3) < 1e-12)

cat("statistical method checks passed\n")
