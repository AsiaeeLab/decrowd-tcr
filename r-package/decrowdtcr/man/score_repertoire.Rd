\name{score_repertoire}
\alias{score_repertoire}
\title{Rank Clones with the Frozen Proposition 1 Model}
\description{Score one repertoire in native R from a feature table, or extract and score raw clone sequences through the companion Python package.}
\usage{
score_repertoire(df, assay = c("gdna", "rna"), model = NULL,
  unit = "subfamily", split = "pooled", k_core = 1000L,
  top_k_cand = 1500L, override_alpha = NULL, loo = FALSE,
  use_python = c("auto", "never", "always"))
}
\arguments{
  \item{df}{Feature data frame, raw sequence data frame, or path to one CSV or TSV (optionally gzip). Feature columns are \code{z_core}, \code{syn_excess}, \code{nbr_excess}, \code{healthy_chronic_hits}, \code{log_naive_share}, and \code{noncanonical_outlier}.}
  \item{assay}{Assay label for the output. Choose \code{"gdna"} or \code{"rna"}.}
  \item{model}{Optional model list with the fields returned by \code{\link{load_frozen_model}}.}
  \item{unit}{V-gene grouping for raw sequences and checkpoint selection.}
  \item{split}{Checkpoint training split. See \code{\link{load_frozen_model}}.}
  \item{k_core}{Maximum number of non-singletons for frequency normalization of raw data.}
  \item{top_k_cand}{Candidate budget. A supplied logical or 0/1 \code{eligible_K} column selects the shortlist for budget K. Otherwise use the largest standardized abundances.}
  \item{override_alpha}{Optional scalar donor tail rate for the full score.}
  \item{loo}{Use conditional leave-one-out rates for the full score. Takes precedence over \code{override_alpha}.}
  \item{use_python}{\code{"auto"} scores feature data frames natively and delegates paths and raw tables to Python. \code{"never"} accepts feature data frames or feature files for native scoring. \code{"always"} invokes the Python package.}
}
\details{The abundance component is a quadratic burst term plus the tail rate times the excess above the shortlist minimum. The mark term standardizes eight clone characteristics using the frozen training means and standard deviations and applies the fitted intercept and slopes. Off-shortlist rows receive \code{-1e6 + 0.01 * z_core} in each component.}
\value{A data frame with input features, constant-tail abundance \code{A_const}, donor-tail abundance \code{B_donor}, constant-tail score with marks \code{C_const}, full score with marks \code{D_full} (also \code{decrowdtcr_score}), ordinary donor estimate \code{alpha_R}, and one-based \code{rank}. Rows are ordered by descending full score, descending \code{f_core} when present, then input position. Assay and calibration mode are returned in columns and attributes. Supplied feature tables default to \code{"precomputed"}.}
\examples{
features <- data.frame(z_core = c(1, 3), syn_excess = c(0, 0.5),
  nbr_excess = 0, healthy_chronic_hits = 0, log_naive_share = 0,
  noncanonical_outlier = 0)
score_repertoire(features)[, c("rank", "z_core", "D_full")]
}
