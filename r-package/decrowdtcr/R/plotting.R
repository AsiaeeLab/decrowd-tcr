# ggplot2 supplies this pronoun when it evaluates aesthetics.
utils::globalVariables(".data")

donor_subtitle <- function(df, omega) {
  first_finite <- function(x) {
    x <- x[is.finite(x)]
    if (length(x)) signif(x[1L], 3L)
  }
  alpha <- first_finite(df[["alpha_R"]])
  if (is.null(omega)) omega <- df[["omega_ceiling"]]
  omega <- first_finite(omega)
  if (!is.null(alpha) && !is.null(omega))
    return(bquote(paste(alpha[R], " = ", .(alpha), "     ", Omega, "(R) = ", .(omega))))
  if (!is.null(alpha)) return(bquote(paste(alpha[R], " = ", .(alpha))))
  if (!is.null(omega)) return(bquote(paste(Omega, "(R) = ", .(omega))))
  NULL
}

plot_decrowd <- function(scored_df, top_n = 25L, omega = NULL, out_path = NULL, title = NULL) {
  top_n <- positive_integer(top_n, "top_n")
  required <- c("z_core", "decrowdtcr_score", "B_donor", "syn_excess", "nbr_excess")
  if (!is.data.frame(scored_df)) stop("scored_df must be a data frame for one repertoire")
  missing <- setdiff(required, names(scored_df))
  if (length(missing)) stop("Missing scored columns: ", paste(missing, collapse = ", "))
  if (!nrow(scored_df)) stop("Cannot plot an empty repertoire")
  if (!is.null(omega) && (!is.numeric(omega) || length(omega) != 1L))
    stop("omega must be a numeric scalar")
  if (!is.numeric(scored_df$decrowdtcr_score) || any(!is.finite(scored_df$decrowdtcr_score)))
    stop("decrowdtcr_score must be finite")
  eligible <- scored_df$decrowdtcr_score > -1e5
  d <- as.data.frame(scored_df)
  if (any(eligible)) d <- d[eligible, , drop = FALSE]
  abundance <- intersect(c("f_core", "freq_raw", "count", "z_core"), names(d))[1L]
  finite <- function(x) (is.numeric(x) || is.logical(x)) && all(is.finite(x))
  if (!all(vapply(d[unique(c(required, abundance))], finite, logical(1))))
    stop("Shortlist scores, abundance and features must be finite")
  raw <- d[[abundance]]
  z_label <- expression("Standardized abundance, " * z[core])
  profile_label <- z_label
  d$profile <- d$z_core
  if (abundance == "f_core") {
    if (any(raw <= 0)) stop("f_core must be positive for log10 frequency")
    d$profile <- log10(raw)
    profile_label <- expression(paste("Core frequency, ", log[10], "(", f[core], ")"))
  }

  if (!requireNamespace("ggplot2", quietly = TRUE)) stop("Install ggplot2 to plot a repertoire")
  patchwork <- requireNamespace("patchwork", quietly = TRUE)
  if (!patchwork && !requireNamespace("gridExtra", quietly = TRUE))
    stop("Install patchwork or gridExtra to arrange the two panels")

  teal <- "#0F766E"
  slate <- "#64748B"
  light_slate <- "#94A3B8"
  gold <- "#B7791F"
  navy <- "#1E3A5F"
  d$raw_rank <- rank(-raw, ties.method = "first")
  raw_top <- d$raw_rank <= top_n
  picked <- rep(FALSE, nrow(d))
  if (any(eligible)) {
    tie_key <- if (abundance == "f_core") -raw else seq_len(nrow(d))
    ord <- order(-d$decrowdtcr_score, tie_key, method = "radix")
    picked[utils::head(ord, min(top_n, nrow(d)))] <- TRUE
  }
  d$picked <- picked
  raw_label <- if (abundance == "z_core") "Standardized" else "Raw abundance"
  groups <- c(sprintf("DecrowdTCR top-%s only", top_n), sprintf("Both top-%s", top_n),
              sprintf("%s top-%s only", raw_label, top_n),
              if (any(eligible)) "Other shortlist" else "Other clones")
  d$selection <- factor(ifelse(picked, ifelse(raw_top, 2L, 1L), ifelse(raw_top, 3L, 4L)),
                        levels = 1:4, labels = groups)
  style <- ggplot2::theme_minimal(base_size = 10, base_family = "sans") +
    ggplot2::theme(
      plot.title = ggplot2::element_text(size = 12, face = "bold"),
      plot.subtitle = ggplot2::element_text(size = 9, colour = slate),
      plot.title.position = "plot", panel.grid.minor = ggplot2::element_blank(),
      panel.grid.major.x = ggplot2::element_blank(),
      panel.grid.major.y = ggplot2::element_line(colour = "#E2E8F0", linewidth = 0.3),
      axis.line = ggplot2::element_line(colour = light_slate, linewidth = 0.3),
      axis.text = ggplot2::element_text(colour = slate),
      legend.position = "bottom", legend.title = ggplot2::element_blank(),
      legend.text = ggplot2::element_text(size = 8),
      legend.key.width = grid::unit(1.4, "lines"),
      plot.background = ggplot2::element_rect(fill = "white", colour = NA)
    )
  # Draw the unselected clones first so that a dense tail cannot hide the picks.
  a <- ggplot2::ggplot(d[order(picked, raw_top), ],
                       ggplot2::aes(.data$raw_rank, .data$profile)) +
    ggplot2::geom_point(ggplot2::aes(shape = .data$selection, fill = .data$selection,
                                    colour = .data$selection, size = .data$selection),
                        stroke = 0.35, show.legend = TRUE) +
    ggplot2::scale_shape_manual(values = c(21, 23, 24, 21), drop = FALSE) +
    ggplot2::scale_fill_manual(values = c(teal, teal, gold, light_slate), drop = FALSE) +
    ggplot2::scale_colour_manual(values = c(teal, navy, gold, light_slate), drop = FALSE) +
    ggplot2::scale_size_manual(values = c(2.3, 2.5, 2.6, 0.95), drop = FALSE) +
    ggplot2::scale_x_log10(breaks = if (nrow(d) < 10L) seq_len(nrow(d)) else 10^(0:floor(log10(nrow(d))))) +
    ggplot2::labs(title = "A.  Rank-Abundance Profile", subtitle = donor_subtitle(scored_df, omega),
                  x = if (abundance == "z_core") "Standardized abundance rank" else "Abundance rank",
                  y = profile_label) + style
  # Apply one guide specification to the four aesthetics of the same selection.
  guide <- ggplot2::guide_legend(ncol = 2)
  a <- a + ggplot2::guides(shape = guide, fill = guide, colour = guide, size = guide)

  b <- ggplot2::ggplot(d, ggplot2::aes(.data$z_core, .data$decrowdtcr_score)) +
    ggplot2::labs(title = "B.  Crowding-Adjusted Score", x = z_label, y = "DecrowdTCR score") + style
  if (any(eligible)) {
    keys <- c("Solitary", "Excess convergence", sprintf("DecrowdTCR top-%s", top_n),
              "Donor abundance curve")
    marked <- d$syn_excess > 0 | d$nbr_excess > 0
    d$mark <- keys[1L + marked]
    b <- b +
      ggplot2::geom_point(data = d[order(marked), ], ggplot2::aes(colour = .data$mark),
                          size = 1.5, alpha = 0.72, show.legend = TRUE) +
      ggplot2::geom_point(data = d[picked, ], ggplot2::aes(colour = keys[3L]),
                          shape = 1, size = 2.8, stroke = 0.7, show.legend = FALSE)
    if (nrow(d) > 1L) {
      # geom_line orders by x within the group before connecting the observed values.
      b <- b + ggplot2::geom_line(ggplot2::aes(y = .data$B_donor, colour = keys[4L], group = 1),
                                  linetype = "dashed", linewidth = 0.55, show.legend = TRUE)
    } else {
      b <- b + ggplot2::geom_point(ggplot2::aes(y = .data$B_donor), colour = navy, shape = 95)
    }
    b <- b + ggplot2::scale_colour_manual(name = NULL, limits = keys,
      values = c(light_slate, teal, navy, navy),
      guide = ggplot2::guide_legend(ncol = 2, override.aes = list(
        shape = c(16, 16, 1, if (nrow(d) == 1L) 95 else NA),
        linetype = c(0, 0, 0, 2), size = c(1.5, 1.5, 2.8, 2), alpha = 1)))
  } else {
    b <- ggplot2::ggplot() +
      ggplot2::annotate("text", x = 0, y = 0, label = "No scored candidates", colour = slate) +
      ggplot2::labs(title = "B.  Crowding-Adjusted Score", x = z_label, y = "DecrowdTCR score") +
      ggplot2::scale_x_continuous(breaks = NULL) + ggplot2::scale_y_continuous(breaks = NULL) + style
  }

  if (patchwork) {
    plot <- patchwork::wrap_plots(a, b, nrow = 1) + patchwork::plot_annotation(title = title)
  } else {
    # gridExtra measures the panels immediately and needs a graphics device.
    if (grDevices::dev.cur() == 1L) {
      grDevices::pdf(NULL)
      on.exit(grDevices::dev.off(), add = TRUE)
    }
    plot <- gridExtra::marrangeGrob(list(a, b), nrow = 1, ncol = 2, top = title)
  }
  if (!is.null(out_path))
    ggplot2::ggsave(out_path, plot = plot, width = 9, height = 4.3, dpi = 200, bg = "white")
  plot
}
