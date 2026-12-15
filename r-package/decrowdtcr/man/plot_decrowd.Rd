\name{plot_decrowd}
\alias{plot_decrowd}
\title{Plot a Single Scored Repertoire}
\description{Compare abundance ranks with DecrowdTCR picks and inspect how the donor abundance curve and excess convergence relate to each score.}
\usage{
plot_decrowd(scored_df, top_n = 25L, omega = NULL, out_path = NULL, title = NULL)
}
\arguments{
  \item{scored_df}{One data frame returned by \code{\link{score_repertoire}}, including \code{z_core}, \code{decrowdtcr_score}, \code{B_donor}, \code{syn_excess} and \code{nbr_excess}.}
  \item{top_n}{Positive integer giving the number of picks to highlight within the shortlist.}
  \item{omega}{Optional donor concentration. Defaults to the first finite \code{omega_ceiling} in the table.}
  \item{out_path}{Optional output filename for \code{ggplot2::ggsave}, such as a PNG or PDF.}
  \item{title}{Optional overall figure title.}
}
\details{
Candidates have \code{decrowdtcr_score > -1e5}. Panel A ranks candidates by decreasing
\code{f_core} and plots its base-10 logarithm. Without \code{f_core}, it plots
\code{z_core} and ranks by \code{freq_raw}, \code{count} or \code{z_core}, in that order.
Score ties use decreasing \code{f_core} when available. Remaining ties in either ranking use
input row order. The subtitle reports finite donor summaries. Panel B overlays
\code{B_donor} and rings the highest full scores. A clone has excess convergence
if either excess mark is positive. If every score is outside the shortlist, Panel A
shows the full abundance profile and Panel B indicates the empty shortlist.
}
\value{A printable patchwork plot, or a single-page gridExtra arrangelist when
patchwork is unavailable. Plotting requires ggplot2 and either layout package.}
\examples{
if (requireNamespace("ggplot2", quietly = TRUE) &&
    (requireNamespace("patchwork", quietly = TRUE) || requireNamespace("gridExtra", quietly = TRUE))) {
  features <- data.frame(z_core = c(1, 2, 3), syn_excess = c(0, 1, 0),
    nbr_excess = 0, healthy_chronic_hits = 0, log_naive_share = 0, noncanonical_outlier = 0)
  plot_decrowd(score_repertoire(features), top_n = 1L)
}
}
