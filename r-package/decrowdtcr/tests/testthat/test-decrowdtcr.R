raw_table <- function() {
  data.frame(
    junction = c("TGTGCCGCC", "TGTGCCGCC", "TGCGCAGCT", "TGTAAAGCC",
                 "", "", "TGCGCCGCC", "AAAGCTGCT", "ACT"),
    junction_aa = c(rep("CASSAAAAAAF", 3), "CASSAAATAAF", "CASSGGGGGAF",
                    "CASSGGGGGAF", "CASS*AAAAAF", "CASTTTTTTTF", "short"),
    v_call = c("TRBV6-2*01", "TRBV6-3*02", rep("TRBV6-3*02", 7)),
    j_call = "TRBJ2-1*01", duplicate_count = c(9,1,5,3,1,1,100,200,300),
    productive = c(rep(TRUE, 7), FALSE, TRUE))
}

features <- function() {
  data.frame(id = letters[1:10], z_core = c(2, 3, 1, 4, -0.5, 2, 2, 2, 2, 2),
             f_core = (1:10) / 100, syn_excess = seq(-0.5, 0.4, by = 0.1),
             nbr_excess = rep(c(0, 0.5), 5), healthy_chronic_hits = 0,
             log_naive_share = log1p(1:10), noncanonical_outlier = rep(c(0.5, 0.8), 5))
}

expect_close <- function(actual, expected, tol = 1e-12) {
  expect_equal(length(actual), length(expected))
  expect_lt(max(abs(as.numeric(actual) - as.numeric(expected))), tol)
}

python_package <- function() {
  skip_if_not_installed("reticulate")
  skip_if_not(reticulate::py_module_available("decrowdtcr"), "Python decrowdtcr unavailable")
  reticulate::import("decrowdtcr")
}

test_that("all packaged units and training splits have frozen parameters", {
  model <- load_frozen_model()
  expect_close(c(model$mu, model$sigma, model$med_alpha),
               c(-3.225985012187523, 2.8104171743924193, 0.9997026319992213))
  expect_identical(model$top_k_cand, 1500L)
  expect_close(model$beta, c(-1.3147893620973086, 0, .14702985147986386, 0,
                             .1351424941174159, 0, -.24815839280186652, 0, -.08520752374775001))
  for (unit in c("subfamily", "omer", "exact")) {
    for (split in c("pooled", "from_dew", "from_pog", "P", "Q", "S", sprintf("Subject%02d", 1:9))) {
      expect_length(load_frozen_model(unit, split)$m_sd, 8L)
    }
  }
  expect_error(load_frozen_model("other"), "V unit")
  expect_error(load_frozen_model(split = "other"), "splits")
})

test_that("omega pools rearrangements before removing singletons", {
  counts <- c(10, 5, 3, 2)
  expected <- compute_omega(counts, 2)
  expect_close(expected$omega_ceiling, log10((10/15)^2 + (5/15)^2))
  expect_identical(compute_omega(c(counts, rep(1, 100)), 2), expected)
  expect_identical(compute_omega(raw_table(), 2), expected)
  expect_true(is.nan(compute_omega(c(0,1))$omega_ceiling))
  expect_equal(compute_omega(raw_table(), unit = "exact")$core_denom, 19)
  file <- tempfile(fileext = ".tsv")
  utils::write.table(raw_table(), file, sep = "\t", quote = FALSE, row.names = FALSE)
  expect_identical(compute_omega(file, 2), expected)
})

test_that("compute_omega warns when non-singleton clonotypes are fewer than k_core", {
  expect_warning(
    res <- compute_omega(c(20, 10, 5, 3, 2, 1, 1), k_core = 10L),
    "only 5 non-singleton clonotypes.*k_core=10.*saturates toward 0"
  )
  expect_identical(
    names(res),
    c("n_nonsingleton_clones", "n_nonsingleton_molecules", "core_denom",
      "omega_ceiling", "n_core", "apex25_share", "apex10_share", "pareto_alpha_top250")
  )
  expect_identical(res$n_nonsingleton_clones, 5L)
  expect_identical(res$n_core, 5L)

  expect_warning(
    res_empty <- compute_omega(c(1, 1), k_core = 10L),
    "only 0 non-singleton clonotypes.*k_core=10.*saturates toward 0"
  )
  expect_true(is.nan(res_empty$omega_ceiling))

  expect_no_warning(compute_omega(rep(2, 10), k_core = 10L))
})

test_that("Pareto MLE keeps the cutoff fixed for each leave-one-out rate", {
  z <- c(4, 2, 3, -5)
  expect_equal(estimate_alpha(z, 3), 1)
  expect_close(estimate_alpha(z, 3, TRUE), c(2, 1, 2/3))
  expect_close(estimate_alpha(c(2, 4, 3), loo = TRUE), c(2/3, 2, 1))
  expect_equal(estimate_alpha(1), 1e6)
  expect_equal(estimate_alpha(1, loo = TRUE), 0)
  expect_true(is.nan(estimate_alpha(numeric())))
})

test_that("native scoring returns the four ablations and stable ranks", {
  df <- features()
  df$eligible_4 <- df$id %in% c("a", "c", "d", "e")
  out <- score_repertoire(df, use_python = "never", top_k_cand = 4L)
  expect_equal(out$rank, seq_len(nrow(df)))
  expect_equal(out$D_full, out$decrowdtcr_score)
  expect_true(all(diff(out$D_full) <= 0))
  expect_equal(attr(out, "calibration_mode"), "precomputed")
  chosen <- out$eligible_4
  expect_close(out$B_donor[!chosen], -1e6 + 0.01*out$z_core[!chosen])
  m <- load_frozen_model()
  z <- out$z_core[chosen]
  expect_close(out$A_const[chosen], -0.5*((z-m$mu)/m$sigma)^2 + m$med_alpha*(z-min(z)))
  tied <- df[rep(1, 3), ]
  tied$id <- c("first", "second", "third")
  tied$f_core <- c(0.1, 0.2, 0.2)
  expect_identical(score_repertoire(tied)$id, c("second", "third", "first"))
  expect_equal(nrow(score_repertoire(df[FALSE, ])), 0)
  expect_error(score_repertoire(raw_table(), use_python = "never"), "Raw clone scoring")
})

test_that("native core metrics, tail rates and components match Python", {
  py <- python_package()
  metrics <- function(df, unit) {
    native <- compute_omega(df, k_core = 27, unit = unit)
    python <- py$compute_omega(df, k_core = 27L, unit = unit)
    expect_identical(names(native), names(python))
    expect_close(unlist(native), unlist(python))
  }
  metrics(c(500, 20:1, 52:1), "exact")
  raw <- raw_table()
  for (schema in list(c("cdr3_nt", "cdr3_aa", "v_gene", "j_gene", "count"),
                      c("junction", "junction_aa", "v_call", "j_call", "duplicate_count"),
                      c("nucleotide", "aminoAcid", "vMaxResolved", "jMaxResolved", "count (templates/reads)"),
                      c("cdr3nt", "cdr3aa", "v", "j", "molecule_count"),
                      c("nSeqCDR3", "aaSeqCDR3", "bestVGene", "bestJGene", "cloneCount"))) {
    names(raw)[1:5] <- schema
    for (unit in c("subfamily", "omer", "exact")) metrics(raw, unit)
  }

  # Near-flat abundance makes one ULP of summation error visible in the MLE.
  set.seed(156)
  for (n in c(65L, 1650L, 8500L)) {
    z <- stats::rnorm(n) * 1e-5
    expect_close(estimate_alpha(z, n, TRUE), py$estimate_alpha(z, n, TRUE))
  }
  df <- features()
  for (k in c(4L, 100L)) {
    for (loo in c(TRUE, FALSE)) {
      expect_close(estimate_alpha(df$z_core, k, loo), py$estimate_alpha(df$z_core, k, loo))
      native <- score_repertoire(df, unit = "omer", split = "from_pog", loo = loo,
                                 override_alpha = 0.7, top_k_cand = k, use_python = "never")
      python <- py$score_repertoire(df, unit = "omer", split = "from_pog", loo = loo,
                                    override_alpha = 0.7, top_k_cand = k)
      expect_identical(native$id, python$id)
      for (col in c("decrowdtcr_score", "A_const", "B_donor", "C_const", "D_full", "alpha_R", "rank"))
        expect_close(native[[col]], python[[col]])
    }
  }
  df$eligible_4 <- rep(c(FALSE, TRUE), 5)
  native <- score_repertoire(df, top_k_cand = 4L)
  python <- py$score_repertoire(df, top_k_cand = 4L)
  expect_identical(native$id, python$id)
  expect_close(native$D_full, python$D_full)
})

test_that("raw bridge agrees with direct Python scoring from both file and table", {
  py <- python_package()
  raw <- raw_table()
  file <- tempfile(fileext = ".tsv")
  utils::write.table(raw, file, sep = "\t", row.names = FALSE, quote = FALSE)
  expected <- py$score_repertoire(file, assay = "rna", k_core = 3L, top_k_cand = 3L)
  for (actual in list(score_repertoire_py(file, "rna", k_core = 3L, top_k_cand = 3L),
                      score_repertoire(raw, "rna", k_core = 3L, top_k_cand = 3L))) {
    expect_identical(actual$canon_key, expected$canon_key)
    expect_identical(attr(actual, "calibration_mode"), "self_calibrated")
    expect_identical(attr(actual, "assay"), "rna")
    for (col in c("z_core", "syn_excess", "nbr_excess", "A_const", "B_donor", "C_const", "D_full", "alpha_R"))
      expect_close(actual[[col]], expected[[col]], 1e-10)
  }
})
