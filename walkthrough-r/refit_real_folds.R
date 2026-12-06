# Independently fit each clone unit on its real pooled and outer training shortlists.
verify_unit <- function(unit,hits_sub) {
tmp <- tempfile(fileext = ".csv")
status <- system2("python3", c("../scripts/prop1_bayes/export_r_inputs.py", shQuote(tmp), "--unit", unit))
stopifnot(status == 0L)
rows <- fread(tmp)
unlink(tmp)
query <- rows[outer == "query"]

make_marks <- function(d) {
  cbind(as.numeric(d$syn_excess > 0), d$syn_excess, as.numeric(d$nbr_excess > 0),
        d$nbr_excess, as.numeric(d$syn_excess > 0 & d$nbr_excess > 0),
        d$healthy_chronic_hits, d$log_naive_share, d$noncanonical_outlier)
}
refit <- function(train) {
  train <- copy(train)
  train[, cutoff := min(z_core), by=donor]
  train[, alpha := donor_tail_alpha_r(z_core), by=donor]
  med <- median(unique(train[, .(donor,alpha)])$alpha)
  pos <- train[is_positive==1L]
  pos[, w := 1/.N, by=donor]
  tn <- fit_truncnorm_map_r(pos$z_core,pos$cutoff,pos$w)
  train[, offset := -.5*((z_core-tn$mu)/tn$sigma)^2+alpha*(z_core-cutoff)]
  train[, offset := offset-median(offset), by=donor]
  lab <- train[!is.na(label)][, if (.N >= 20L && sum(label) >= 1) .SD, by=donor]
  lab[, w := 1/.N, by=donor]
  mk <- fit_prop1_mark_logit_r(make_marks(lab),lab$label,lab$offset,lab$w,10,
                                c(rep(0,5),rep(-Inf,3)),c(rep(Inf,5),rep(0,3)))
  stopifnot(tn$convergence==0L,mk$convergence==0L)
  list(tn=tn,mk=mk,median_alpha=med)
}
checks <- 0L
for (held in c("external",unique(query[family!="external",family]))) {
  if (held=="external") {
    training <- query[family!="external"]
  } else {
    different_assay <- if (startsWith(held,"Subject")) {
      query[family!="external" & !startsWith(family,"Subject")]
    } else query[startsWith(family,"Subject")]
    training <- rbindlist(list(rows[outer==held],different_assay))
  }
  model <- refit(training)
  for (id in query[family==held,unique(donor)]) {
    d <- query[donor==id]
    z <- d$z_core
    q <- -.5*((z-model$tn$mu)/model$tn$sigma)^2
    fixed <- q+model$median_alpha*(z-min(z))
    donor_term <- q+donor_tail_alpha_r(z)*(z-min(z))
    marks <- as.vector(scale(make_marks(d),center=model$mk$mu,scale=model$mk$sd) %*% model$mk$beta)
    for (method in c("A_const","B_donor","C_const","D_prop1")) {
      score <- switch(method,A_const=fixed,B_donor=donor_term,C_const=fixed+marks,D_prop1=donor_term+marks)
      ord <- order(-score,-d$f_core,d$canon_key)
      for (k in c(25L,50L)) {
        n <- sum(d$is_positive[head(ord,k)])
        expected <- hits_sub[donor==id][[paste0(method,"@",k)]]
        if (n!=expected) stop(sprintf("%s %s %s @%d: R %d / Python %d",held,id,method,k,n,expected))
        checks <- checks+1L
      }
    }
  }
}
cat(unit, checks,"donor/model/budget hit totals agree with Python.\n")
checks
}
checks <- sum(verify_unit("subfamily", hits_sub),verify_unit("omer",hits_omer),verify_unit("exact",hits_exact))

# Independently audit the paired inference, including fractional per-donor shuffled controls.
verify_paired <- function(unit, hits) {
  tests <- fread(file.path(RESULTS_DIR, "prop1_bayes", paste0("prop1_ablation_paired_tests_",unit,".csv")))
  for (i in seq_len(nrow(tests))) {
    t <- tests[i]
    tab <- hits[grepl(t$set, sets, fixed=TRUE)]
    a <- tab[[paste0(t$model_a, "@", t$budget)]]
    b <- tab[[paste0(t$model_b, "@", t$budget)]]
    dif <- as.numeric(tapply(a-b, tab$cluster, sum))
    stopifnot(isTRUE(all.equal(sum(a), t$hits_a)), isTRUE(all.equal(sum(b), t$hits_b)),
              sum(dif>0) == t$wins, sum(dif<0) == t$losses, sum(dif==0) == t$ties)
    nz <- dif[dif!=0]
    if (!length(nz)) {
      p2 <- 1
      p1 <- 1
    } else if (t$set == "yf15") {
      weights <- rank(abs(nz))
      sums <- 0
      for (r in weights) sums <- c(sums, sums+r)
      observed <- sum(weights[nz>0])
      p1 <- mean(sums>=observed)
      p2 <- min(1,2*min(p1, mean(sums<=observed)))
    } else {
      p2 <- wilcox.test(nz, exact=FALSE, correct=FALSE)$p.value
      p1 <- wilcox.test(nz, alternative="greater", exact=FALSE, correct=FALSE)$p.value
    }
    stopifnot(abs(p2-t$p_two_sided)<1e-11, abs(p1-t$p_one_sided_greater)<1e-11)
  }
  cat(unit, nrow(tests), "paired contrast rows agree with Python.\n")
}
verify_paired("subfamily",hits_sub)
verify_paired("omer",hits_omer)
verify_paired("exact",hits_exact)
