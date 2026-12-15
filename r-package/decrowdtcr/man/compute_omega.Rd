\name{compute_omega}
\alias{compute_omega}
\title{Compute Dominant-Clone Concentration}
\description{Compute core concentration and associated summary statistics for one repertoire in native R.}
\usage{compute_omega(df, k_core = 1000L, ..., unit = "subfamily")}
\arguments{
  \item{df}{A numeric count vector, a data frame, or the path to a CSV or TSV file (plain or gzip). Raw tables may use canonical, AIRR, ImmunoSEQ, MIGEC, or MiXCR column names. Count-only input represents aggregated clonotypes.}
  \item{k_core}{Positive integer giving the maximum number of non-singleton clones in the core.}
  \item{...}{Reserved for future arguments.}
  \item{unit}{One of \code{"subfamily"}, \code{"omer"}, or \code{"exact"}, selecting the V-gene grouping for sequence data.}
}
\details{Filter productive sequences, strip gene alleles and collapse equal nucleotide, amino-acid, V-unit and J-gene combinations. An empty nucleotide field uses the amino-acid sequence as the clone identifier. Discard aggregated counts below two. For the largest \code{k_core} remaining counts, compute their shares of the core and take the base-10 logarithm of the sum of squared shares (floor \eqn{10^{-6}}).}
\value{A named list with \code{n_nonsingleton_clones}, \code{n_nonsingleton_molecules}, \code{core_denom}, \code{omega_ceiling}, \code{n_core}, \code{apex25_share}, \code{apex10_share}, and \code{pareto_alpha_top250}. An empty core has \code{NaN} concentration. The top-250 Hill statistic defaults to 2.5 for fewer than 20 non-singletons.}
\examples{
compute_omega(c(20, 8, 3, 1, 1), k_core = 2L)
}
