\name{score_repertoire_py}
\alias{score_repertoire_py}
\title{Score a Repertoire Through the Python Package}
\description{Call the installed Python \code{decrowdtcr.score_repertoire} through \pkg{reticulate}.}
\usage{
score_repertoire_py(input, assay = c("gdna", "rna"), unit = "subfamily",
  split = "pooled", k_core = 1000L, top_k_cand = 1500L, python = NULL, ...)
}
\arguments{
  \item{input}{Single-snapshot clone data frame or path to a plain or gzipped CSV or TSV. Supported sequence schemas are AIRR, ImmunoSEQ, MIGEC, MiXCR, and canonical. A precomputed feature table is also accepted.}
  \item{assay}{Assay label, either \code{"gdna"} or \code{"rna"}.}
  \item{unit}{V grouping, either \code{"subfamily"}, \code{"omer"}, or \code{"exact"}.}
  \item{split}{Bundled training split passed to \code{\link{load_frozen_model}}.}
  \item{k_core}{Maximum number of non-singletons used for core normalization.}
  \item{top_k_cand}{Maximum number of upper-tail candidates to score, unless an eligibility mask is supplied.}
  \item{python}{Optional path to the Python interpreter containing \code{decrowdtcr}. Select it before reticulate initializes Python.}
  \item{...}{Additional named Python scorer arguments, including \code{model}, \code{override_alpha}, \code{loo}, \code{ref_cal}, or \code{healthy_idx}.}
}
\details{Install the companion Python package into the selected interpreter. Raw scoring uses within-repertoire abundance and wave calibration by default. A matching reference calibration from the Python core switches this to reference calibration. Missing healthy sharing records contribute zero.}
\value{The ranked data frame described in \code{\link{score_repertoire}}, including extracted features for raw inputs.}
\examples{
\dontrun{
ranked <- score_repertoire_py("snapshot.tsv", assay = "rna")
head(ranked[, c("canon_key", "rank", "D_full")])
}
}
