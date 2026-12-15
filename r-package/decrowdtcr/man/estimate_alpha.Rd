\name{estimate_alpha}
\alias{estimate_alpha}
\title{Estimate the Donor Upper-Tail Rate}
\description{Fit the exponential rate of standardized abundance exceedances above the shortlist minimum.}
\usage{estimate_alpha(z_core, k = 1500L, loo = FALSE)}
\arguments{
  \item{z_core}{Finite numeric vector of standardized log core frequencies.}
  \item{k}{Positive integer giving the maximum number of upper-tail candidates.}
  \item{loo}{Logical. Estimate the rate with each candidate removed in turn, holding the original cutoff fixed.}
}
\details{The ordinary estimate is the shortlist size divided by the sum of excesses over the smallest shortlisted value. Each leave-one-out estimate removes one count from the numerator and its excess from the denominator. Both denominators have a floor of \eqn{10^{-6}}.}
\value{A numeric scalar, or a vector of shortlist size for leave-one-out estimation. The vector follows input order when all values fit, and descending abundance when truncated. Empty input returns \code{NaN} or an empty vector, respectively.}
\examples{
estimate_alpha(c(1, 4, 3))
estimate_alpha(c(1, 4, 3), loo = TRUE)
}
