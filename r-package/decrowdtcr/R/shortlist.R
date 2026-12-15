# At a tied shortlist boundary, choosing different rows changes which marks
# receive a score. Match the index permutation of NumPy 1.x's introselect on
# finite doubles. Preserve the permutation for subsequent floating-point sums.
# Algorithm adapted from numpy/core/src/npysort/selection.cpp (see COPYRIGHTS).
partition_indices <- function(z, idx, k) {
  n <- length(idx)
  if (k <= 3L) {
    for (i in seq_len(k)) {
      j <- i - 1L + which.max(z[idx[i:n]])
      idx[c(i, j)] <- idx[c(j, i)]
    }
    return(idx)
  }
  if (k == n) {
    j <- utils::tail(which(z[idx] == min(z[idx])), 1L)
    idx[c(j, n)] <- idx[c(n, j)]
    return(idx)
  }
  low <- 1L
  high <- n
  depth <- 2L * floor(log2(n))
  while (low + 1L < high) {
    left <- low + 1L
    right <- high
    if (depth > 0L || right - left < 5L) {
      mid <- (low + high) %/% 2L
      if (z[idx[high]] > z[idx[mid]]) idx[c(high, mid)] <- idx[c(mid, high)]
      if (z[idx[high]] > z[idx[low]]) idx[c(high, low)] <- idx[c(low, high)]
      if (z[idx[low]] > z[idx[mid]]) idx[c(low, mid)] <- idx[c(mid, low)]
      idx[c(mid, left)] <- idx[c(left, mid)]
    } else {
      # Move the median of each complete block of five to the front, then
      # recursively select their median to bound the remaining partition.
      groups <- (right - left) %/% 5L
      medians <- seq.int(left, length.out = groups)
      for (g in seq_len(groups)) {
        start <- left + 5L * (g - 1L)
        block <- idx[start + 0:4]
        for (pair in list(c(2, 1), c(5, 4), c(4, 1), c(5, 2), c(3, 2))) {
          if (z[block[pair[1]]] > z[block[pair[2]]]) block[pair] <- rev(block[pair])
        }
        pos <- if (z[block[4]] <= z[block[3]]) 3L else if (z[block[4]] > z[block[2]]) 2L else 4L
        idx[start + 0:4] <- block
        swap <- c(start + pos - 1L, medians[g])
        idx[swap] <- rev(idx[swap])
      }
      middle <- groups %/% 2L + 1L
      if (groups > 2L) idx[medians] <- partition_indices(z, idx[medians], middle)
      swap <- c(low, medians[middle])
      idx[swap] <- rev(idx[swap])
      left <- left - 1L
      right <- right + 1L
    }
    depth <- depth - 1L
    pivot <- z[idx[low]]
    repeat {
      left <- left + 1L
      right <- right - 1L
      while (z[idx[left]] > pivot) left <- left + 1L
      while (z[idx[right]] < pivot) right <- right - 1L
      if (right < left) break
      idx[c(left, right)] <- idx[c(right, left)]
    }
    idx[c(low, right)] <- idx[c(right, low)]
    if (right >= k) high <- right - 1L
    if (right <= k) low <- left
  }
  if (high == low + 1L && z[idx[high]] > z[idx[low]]) idx[c(high, low)] <- idx[c(low, high)]
  idx
}

shortlist <- function(df, k) {
  mask <- paste0("eligible_", k)
  if (mask %in% names(df)) {
    eligible <- df[[mask]]
    if (is.character(eligible) || is.factor(eligible)) {
      eligible <- tolower(as.character(eligible))
      if (!all(eligible %in% c("true", "false", "1", "0"))) stop(mask, " contains invalid flags")
      eligible <- eligible %in% c("true", "1")
    }
    if (!all(eligible %in% c(0, 1))) stop(mask, " must contain boolean or 0/1 values")
    return(which(as.logical(eligible)))
  }
  z <- df$z_core
  k <- min(k, length(z))
  if (!k) return(integer())
  partition_indices(z, seq_along(z), k)[seq_len(k)]
}
