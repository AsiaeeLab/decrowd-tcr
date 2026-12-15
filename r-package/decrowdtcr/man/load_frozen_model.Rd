\name{load_frozen_model}
\alias{load_frozen_model}
\title{Load a Frozen Yellow-Fever Model}
\description{Read a Proposition 1 generative Bayes checkpoint bundled with the package. Each checkpoint was fitted on yellow-fever vaccination data.}
\usage{load_frozen_model(unit = "subfamily", split = "pooled")}
\arguments{
  \item{unit}{V-gene grouping used to fit the model. Choose \code{"subfamily"}, \code{"omer"} (indistinguishable gene pairs), or \code{"exact"}.}
  \item{split}{Training split. Choices are \code{"pooled"}, \code{"from_dew"}, \code{"from_pog"}, the held-out families \code{"P"}, \code{"Q"}, \code{"S"}, and \code{"Subject01"} through \code{"Subject09"}.}
}
\value{A named list with burst mean \code{mu}, scale \code{sigma}, training median tail rate \code{med_alpha}, mark intercept and slopes \code{beta}, training mark means and standard deviations \code{m_mu} and \code{m_sd}, candidate budget \code{top_k_cand}, and optimizer convergence information.}
\examples{
load_frozen_model()$mu
}
