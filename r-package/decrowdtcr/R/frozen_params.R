units <- c("subfamily", "omer", "exact")

load_frozen_model <- function(unit = "subfamily", split = "pooled") {
  if (!unit %in% units) stop("Unknown V unit: ", unit)
  path <- system.file("checkpoints", paste0("prop1_checkpoints_", unit, ".json"),
                      package = "decrowdtcr", mustWork = TRUE)
  models <- jsonlite::fromJSON(path)
  if (!split %in% names(models)) stop("Available splits: ", paste(names(models), collapse = ", "))
  models[[split]]
}

positive_integer <- function(x, name) {
  if (!is.numeric(x) || length(x) != 1L || !is.finite(x) || x < 1 || x != trunc(x))
    stop(name, " must be a positive integer")
  x
}
