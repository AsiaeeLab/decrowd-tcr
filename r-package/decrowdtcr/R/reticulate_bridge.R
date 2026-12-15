score_repertoire_py <- function(input, assay = c("gdna", "rna"), unit = "subfamily",
                                split = "pooled", k_core = 1000L, top_k_cand = 1500L,
                                python = NULL, ...) {
  assay <- match.arg(assay)
  if (!requireNamespace("reticulate", quietly = TRUE))
    stop("Install the R package 'reticulate' for Python scoring.")
  if (!is.null(python)) reticulate::use_python(python, required = TRUE)
  dc <- tryCatch(reticulate::import("decrowdtcr", convert = FALSE), error = function(e)
    stop("Install the Python decrowdtcr package in the interpreter used by reticulate. ",
         conditionMessage(e), call. = FALSE))
  result <- dc$score_repertoire(input, assay = assay, unit = unit, split = split,
                                k_core = as.integer(positive_integer(k_core, "k_core")),
                                top_k_cand = as.integer(positive_integer(top_k_cand, "top_k_cand")), ...)
  mode <- reticulate::py_to_r(result$attrs$get("calibration_mode"))
  out <- reticulate::py_to_r(result)
  attr(out, "assay") <- assay
  attr(out, "calibration_mode") <- mode
  out
}
