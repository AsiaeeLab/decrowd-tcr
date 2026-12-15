scored_profile <- function() {
  data.frame(f_core = c(.05, .2, .1, .3, .01), z_core = c(2, 4, 3, 5, 1),
             decrowdtcr_score = c(6, 4, 4, -1e5, 0), B_donor = c(2, 0, 3, -1e6, -1),
             syn_excess = c(1, 0, 0, 0, 0), nbr_excess = c(0, 0, .5, 0, 0),
             alpha_R = .85, omega_ceiling = c(NA, rep(-1.7, 4)))
}

test_that("a scored repertoire prints and saves in raster and vector formats", {
  skip_if_not_installed("ggplot2")
  skip_if_not(requireNamespace("patchwork", quietly = TRUE) || requireNamespace("gridExtra", quietly = TRUE))
  df <- scored_profile()
  for (ext in c("png", "pdf")) {
    path <- tempfile(fileext = paste0(".", ext))
    plot <- plot_decrowd(df, 2L, out_path = path, title = "One repertoire")
    expect_true(inherits(plot, "patchwork") || inherits(plot, "arrangelist"))
    signature <- if (ext == "png") as.raw(c(137, 80, 78, 71)) else charToRaw("%PDF")
    expect_identical(readBin(path, "raw", 4), signature)
  }
  expect_identical(df, scored_profile())
})

test_that("the displayed ranks, convergence marks and curve use only candidates", {
  skip_if_not_installed("ggplot2")
  skip_if_not_installed("patchwork")
  p <- plot_decrowd(scored_profile(), 2L)
  a <- p[[1]]
  ranked <- a$data[order(a$data$raw_rank), ]
  expect_equal(ranked$profile, log10(c(.2, .1, .05, .01)))
  expect_equal(as.character(ranked$selection),
               c("Both top-2", "Raw abundance top-2 only", "DecrowdTCR top-2 only", "Other shortlist"))
  expect_match(deparse(a$labels$subtitle), "-1.7", fixed = TRUE)
  b <- ggplot2::ggplot_build(p[[2]])$data
  expect_equal(b[[1]]$x[b[[1]]$colour == "#0F766E"], c(2, 3))
  expect_equal(b[[2]]$x, c(2, 4))
  expect_equal(b[[3]]$x, 1:4)
  expect_equal(b[[3]]$y, c(-1, 2, 3, 0))
})

test_that("missing frequency, one clone and an all-sentinel table are supported", {
  skip_if_not_installed("ggplot2")
  skip_if_not_installed("patchwork")
  df <- scored_profile()[1, ]
  df$f_core <- NULL
  p <- plot_decrowd(df, omega = -2.25)
  expect_equal(p[[1]]$data$profile, df$z_core)
  expect_equal(p[[1]]$labels$x, "Standardized abundance rank")
  expect_match(deparse(p[[1]]$labels$subtitle), "-2.25", fixed = TRUE)
  expect_true(p[[1]]$data$picked)
  df$decrowdtcr_score <- -1e6
  df$count <- 10
  df$alpha_R <- NULL
  p <- plot_decrowd(df)
  expect_false(p[[1]]$data$picked)
  expect_equal(p[[1]]$labels$x, "Abundance rank")
  expect_null(p[[1]]$labels$subtitle)
  expect_equal(ggplot2::ggplot_build(p[[2]])$data[[1]]$label, "No scored candidates")
})

test_that("gridExtra can print and save the one-page diagnostic", {
  skip_if_not_installed("ggplot2")
  skip_if_not_installed("gridExtra")
  # Exercise the fallback even on systems with both layout packages installed.
  fallback <- plot_decrowd
  environment(fallback) <- list2env(list(requireNamespace = function(package, ...) {
    package != "patchwork" && base::requireNamespace(package, ...)
  }), parent = environment(plot_decrowd))
  path <- tempfile(fileext = ".pdf")
  p <- fallback(scored_profile(), out_path = path)
  expect_s3_class(p, "arrangelist")
  expect_length(p, 1)
  expect_identical(readBin(path, "raw", 4), charToRaw("%PDF"))
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off(), add = TRUE)
  expect_no_error(print(p))
})

test_that("invalid budgets and malformed scored tables give informative errors", {
  df <- scored_profile()
  for (bad in list(0, -1L, 1.5, TRUE, "2", NA_integer_))
    expect_error(plot_decrowd(df, bad), "top_n")
  expect_error(plot_decrowd(df[FALSE, ]), "empty")
  expect_error(plot_decrowd(df[names(df) != "B_donor"]), "B_donor")
  expect_error(plot_decrowd(transform(df, f_core = 0)), "positive")
  expect_error(plot_decrowd(transform(df, z_core = Inf)), "finite")
})
