# Nucleotide, amino acid, V gene, J gene, followed by candidate count headers.
schemas <- list(
  c("cdr3_nt", "cdr3_aa", "v_gene", "j_gene", "count"),
  c("junction", "junction_aa", "v_call", "j_call", "duplicate_count"),
  c("nucleotide", "aminoAcid", "vMaxResolved", "jMaxResolved", "count (templates/reads)", "templates"),
  c("cdr3nt", "cdr3aa", "v", "j", "molecule_count"),
  c("nSeqCDR3", "aaSeqCDR3", "bestVGene", "bestJGene", "cloneCount")
)

clean_gene <- function(x) {
  gene <- sub("[,;/[:space:]*].*$", "", trimws(as.character(x)))
  gene[is.na(gene) | gene == ""] <- "UNK"
  gene
}

v_unit <- function(gene, unit) {
  if (unit == "subfamily") return(sub("-.*", "", gene))
  adaptive <- grepl("^TCRBV[0-9]+(-[0-9]+)?$", gene)
  gene[adaptive] <- sub("^TCRBV0*([0-9]+)", "TRBV\\1", gene[adaptive])
  gene[adaptive] <- sub("-0*([0-9]+)$", "-\\1", gene[adaptive])
  if (unit == "omer") {
    pairs <- list(c("6-2", "6-3"), c("12-3", "12-4"), c("3-1", "3-2"), c("6-5", "6-6"))
    for (pair in pairs) {
      gene[gene %in% paste0("TRBV", pair)] <- paste0("TRBV", paste(pair, collapse = "/"))
    }
  }
  gene
}

read_repertoire <- function(path) {
  sep <- if (grepl("\\.csv(\\.gz)?$", path, ignore.case = TRUE)) "," else "\t"
  utils::read.delim(path, sep = sep, check.names = FALSE, stringsAsFactors = FALSE,
                    comment.char = "", numerals = "allow.loss")
}

as_counts <- function(x) {
  if (is.factor(x)) x <- as.character(x)
  counts <- trunc(suppressWarnings(as.numeric(x)))
  counts[is.na(counts)] <- 0
  if (any(!is.finite(counts))) stop("Counts must be finite")
  counts
}

canonical_counts <- function(df, unit) {
  if (!is.data.frame(df)) {
    if (!is.numeric(df) || !is.null(dim(df))) stop("Expected a count vector or a clone table")
    return(as_counts(df))
  }
  canon <- c("canon_key", "cdr3_nt", "cdr3_aa", "vfam", "j_clean", "aa_len", "count")
  if (all(canon %in% names(df))) return(as_counts(df$count))
  for (s in schemas) {
    if (!s[2] %in% names(df)) next
    count <- intersect(s[-(1:4)], names(df))
    if (!length(count) || !all(s[3:4] %in% names(df)))
      stop("Expected V, J and count columns with ", s[2])
    if ("productive" %in% names(df)) {
      p <- df[["productive"]]
      keep <- if (is.logical(p)) !is.na(p) & p else as.character(p) %in% c("True", "true", "T", "1")
      df <- df[keep, , drop = FALSE]
    }
    aa <- toupper(trimws(as.character(df[[s[2]]])))
    nt <- if (s[1] %in% names(df)) toupper(trimws(as.character(df[[s[1]]]))) else rep("", nrow(df))
    nt[is.na(nt)] <- ""
    counts <- as_counts(df[[count[1]]])
    keep <- counts > 0 & !is.na(aa) & nchar(aa) >= 6 & !grepl("[*_X]", aa) &
      nchar(nt) %% 3 == 0 & !grepl("[^ACGT]", nt)
    if (!any(keep)) return(numeric())
    # Include both sequence fields as in the Python core's aggregation keys.
    # Length prefixes keep missing NT and unusual gene names unambiguous.
    fields <- list(nt[keep], aa[keep], v_unit(clean_gene(df[[s[3]]][keep]), unit),
                   clean_gene(df[[s[4]]][keep]))
    key <- do.call(paste0, lapply(fields, function(x) paste0(nchar(x), ":", x)))
    return(as.numeric(rowsum(counts[keep], key, reorder = FALSE)))
  }
  if (!any(vapply(schemas, function(s) s[1] %in% names(df), logical(1)))) {
    headers <- unlist(lapply(schemas, function(s) s[-(1:4)]), use.names = FALSE)
    count <- intersect(headers, names(df))
    if (length(count)) return(as_counts(df[[count[1]]]))
  }
  stop("Expected canonical, AIRR, ImmunoSEQ, MIGEC or MiXCR clone columns")
}

compute_omega <- function(df, k_core = 1000L, ..., unit = "subfamily") {
  if (length(list(...))) stop("Unknown argument to compute_omega")
  if (!unit %in% units) stop("Unknown V unit: ", unit)
  k_core <- positive_integer(k_core, "k_core")
  if (is.character(df) && length(df) == 1L) df <- read_repertoire(df)
  counts <- canonical_counts(df, unit)
  ns <- sort(counts[counts >= 2], decreasing = TRUE)
  if (length(ns) < k_core) {
    warning(
      sprintf(
        paste0(
          "Repertoire has only %d non-singleton clonotypes (c >= 2), fewer than k_core=%d; ",
          "Omega(R) saturates toward 0 in ultra-shallow or small-panel repertoires ",
          "(e.g., sorted subsets or TCRdb entries with few clonotypes)."
        ),
        length(ns), k_core
      ),
      call. = FALSE
    )
  }
  core <- utils::head(ns, k_core)
  f <- core / sum(core)
  hill <- utils::head(ns, 250L)
  alpha <- 2.5
  if (length(hill) >= 20L) {
    logs <- log(hill / hill[length(hill)])
    alpha <- 1 / max(mean(logs[-length(hill)]), 0.15)
  }
  list(n_nonsingleton_clones = length(ns), n_nonsingleton_molecules = sum(ns),
       core_denom = sum(core), omega_ceiling = if (length(f)) log10(max(sum(f^2), 1e-6)) else NaN,
       n_core = length(f), apex25_share = sum(utils::head(f, 25L)),
       apex10_share = sum(utils::head(f, 10L)), pareto_alpha_top250 = alpha)
}
