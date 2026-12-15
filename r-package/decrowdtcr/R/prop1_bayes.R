feature_names <- c("z_core", "syn_excess", "nbr_excess", "healthy_chronic_hits",
                   "log_naive_share", "noncanonical_outlier")

# Match NumPy's binary64 reduction order. R's extended-precision sum can
# shift a very steep tail or its conditional LOO rate by more than 1e-12.
sum_block <- function(x) {
  n <- length(x)
  if (n > 128L) {
    split <- (n %/% 16L) * 8L
    return(sum_block(x[seq_len(split)]) + sum_block(x[(split + 1L):n]))
  }
  total <- 0
  whole <- n - n %% 8L
  if (whole) {
    lanes <- x[1:8]
    if (whole >= 16L) {
      for (i in seq(8L, whole - 8L, by = 8L)) lanes <- lanes + x[i + 1:8]
    }
    pairs <- lanes[c(1, 3, 5, 7)] + lanes[c(2, 4, 6, 8)]
    total <- (pairs[1] + pairs[2]) + (pairs[3] + pairs[4])
  }
  if (whole < n) for (i in (whole + 1L):n) total <- total + x[i]
  total
}

tail_rate <- function(excess, loo) {
  total <- 0
  if (length(excess)) {
    for (i in seq(1L, length(excess), by = 8192L)) {
      total <- total + sum_block(excess[i:min(i + 8191L, length(excess))])
    }
  }
  if (loo) return((length(excess) - 1) / pmax(total - excess, 1e-6))
  if (length(excess)) length(excess) / max(total, 1e-6) else NaN
}

estimate_alpha <- function(z_core, k = 1500L, loo = FALSE) {
  k <- positive_integer(k, "k")
  if (!is.numeric(z_core) || !is.null(dim(z_core)) || any(!is.finite(z_core)))
    stop("z_core must be a finite numeric vector")
  if (!length(z_core)) return(if (loo) numeric() else NaN)
  z_core <- as.double(z_core)
  if (length(z_core) > k) z_core <- utils::head(sort(z_core, decreasing = TRUE), k)
  tail_rate(z_core - min(z_core), loo)
}

score_repertoire <- function(df, assay = c("gdna", "rna"), model = NULL,
                             unit = "subfamily", split = "pooled", k_core = 1000L,
                             top_k_cand = 1500L, override_alpha = NULL, loo = FALSE,
                             use_python = c("auto", "never", "always")) {
  assay <- match.arg(assay)
  use_python <- match.arg(use_python)
  k_core <- positive_integer(k_core, "k_core")
  k <- positive_integer(top_k_cand, "top_k_cand")
  if (use_python == "never" && is.character(df) && length(df) == 1L) df <- read_repertoire(df)
  features <- is.data.frame(df) && all(feature_names %in% names(df))
  if (use_python == "always" || !features) {
    if (use_python == "never") stop("Raw clone scoring requires Python. Supply a feature table or use use_python = 'auto'.")
    return(score_repertoire_py(df, assay, unit, split, k_core, k, model = model,
                               override_alpha = override_alpha, loo = loo))
  }

  df <- as.data.frame(df)
  if (!all(vapply(df[feature_names], function(x) (is.numeric(x) || is.logical(x)) &&
                  all(is.finite(x)), logical(1)))) stop("Scoring features must be finite numeric values")
  if (is.null(model)) model <- load_frozen_model(unit, split)
  idx <- shortlist(df, k)
  sub <- df[idx, , drop = FALSE]
  z <- as.double(sub$z_core)
  excess <- if (length(z)) z - min(z) else numeric()
  alpha <- tail_rate(excess, FALSE)
  used <- if (loo) tail_rate(excess, TRUE) else if (is.null(override_alpha)) alpha else override_alpha

  quad <- -0.5 * ((z - model$mu) / model$sigma)^2
  fixed <- quad + model$med_alpha * excess
  syn <- pmax(sub$syn_excess, 0)
  nbr <- pmax(sub$nbr_excess, 0)
  marks <- cbind(syn > 0, syn, nbr > 0, nbr, syn > 0 & nbr > 0,
                 sub$healthy_chronic_hits, sub$log_naive_share, sub$noncanonical_outlier > 0.5)
  std <- scale(marks, center = model$m_mu, scale = model$m_sd)
  mark_lr <- as.vector(cbind(rep(1, length(idx)), std) %*% model$beta)
  components <- list(A_const = fixed, B_donor = quad + alpha * excess,
                     C_const = fixed + mark_lr, D_full = quad + used * excess + mark_lr)
  for (name in names(components)) {
    full <- -1e6 + 0.01 * df$z_core
    full[idx] <- components[[name]]
    df[[name]] <- full
  }
  df$decrowdtcr_score <- df$D_full
  df$alpha_R <- rep(alpha, nrow(df))
  freq <- if ("f_core" %in% names(df)) df$f_core else numeric(nrow(df))
  df <- df[order(-df$D_full, -freq, seq_len(nrow(df)), method = "radix"), , drop = FALSE]
  df$rank <- seq_len(nrow(df))
  mode <- attr(df, "calibration_mode", exact = TRUE)
  if ("calibration_mode" %in% names(df) && nrow(df)) {
    mode <- unique(df$calibration_mode)
    if (length(mode) != 1L) stop("Expected one calibration_mode per repertoire")
  }
  if (is.null(mode)) mode <- "precomputed"
  df$assay <- rep(assay, nrow(df))
  df$calibration_mode <- rep(mode, nrow(df))
  attr(df, "calibration_mode") <- mode
  attr(df, "assay") <- assay
  df
}
