#!/usr/bin/env Rscript
# ==============================================================================
# 02b_r_survival_competing_risk.R — Multi-Cohort ILC vs IDC Survival & Competing-Risk Engine
# Exact R 4.5.3 Biostatistical Engine:
#   1. SCAN-B ER+/HER2- (Pure ILC vs Mixed vs Pure IDC):
#      - Piecewise Cox (0-5 yr vs >5 yr), Crude, Multivariable-Adjusted, & Entropy-Balanced
#      - Flexible Natural Cubic Spline Time-Varying log-HR(t) via survSplit + splines::ns(log(t))
#      - Schoenfeld non-proportionality test (cox.zph) & exact hazard crossover point t* (w/ bootstrap CI)
#      - Competing-risk Aalen-Johansen CIF & Fine-Gray sHR (DRFI/RFI with non-recurrence death competing)
#      - Stage-stratified & ROR-category-stratified late (>5 yr) HRs
#   2. METABRIC ER+/HER2- (15-yr Ultra-Late Follow-up):
#      - Piecewise Cox (0-5 yr, 5-10 yr, 10-15 yr; 0-5 yr vs >5 yr) for RFS & DSS
#      - Flexible Spline Time-Varying HR(t) & exact crossover t* (w/ bootstrap CI)
#      - Exact Fine-Gray Competing-Risk CIF & sHR for Breast-Cancer Death (DSS) vs Non-Cancer Death
#      - Endocrine backbone interaction (Hormone Therapy vs None)
#   3. MSK-CHORD 2024 HR+/HER2- (SOLE MSK COHORT — Strict Left-Truncation Guard):
#      - Landmark Prospective Post-Sequencing Organotropism (t > 0 among site-free at t <= 0)
#        via survival::finegray (competing risk = death) & cause-specific Cox
#      - Left-Truncated Counting-Process from Initial Diagnosis Surv(t_entry, t_exit, event)
#        via survival::finegray & coxph (t_entry = sequencing lag from diagnosis!)
#      - Left-Truncated OS from diagnosis & Landmark OS from sequencing (overall & by de novo M1 vs recurrent)
#      - Endocrine backbone AI vs Tamoxifen initiation duration / OS sensitivity
# ==============================================================================

suppressPackageStartupMessages({
  library(survival)
  library(cmprsk)
  library(splines)
  library(rms)
})

args <- commandArgs(trailingOnly = TRUE)
res_dir <- if (length(args) >= 1) args[1] else "results"
dir.create(res_dir, showWarnings = FALSE, recursive = TRUE)

# Save R session info for full reproducibility
sink(file.path(res_dir, "r_session_info.txt"))
print(sessionInfo())
sink()

safe_cox_extract <- function(fit, coef_name) {
  s <- summary(fit)
  if (!(coef_name %in% rownames(s$coefficients))) {
    return(list(hr = NA, lci = NA, uci = NA, p = NA, n = fit$n, events = fit$nevent))
  }
  cf <- s$coefficients[coef_name, ]
  ci <- s$conf.int[coef_name, ]
  p_col <- if ("Pr(>|z|)" %in% names(cf)) cf["Pr(>|z|)"] else cf[length(cf)]
  list(
    hr = unname(ci["exp(coef)"]),
    lci = unname(ci["lower .95"]),
    uci = unname(ci["upper .95"]),
    p = unname(p_col),
    n = fit$n,
    events = fit$nevent
  )
}

# Helper: Strictly non-leaky flexible spline time-varying HR(t) via 0.25-yr fixed-midpoint survSplit + ns(log(t))
fit_tv_spline_hr <- function(df, time_col, event_col, cov_formula_rhs, t_grid, t_max, weights_col = NULL, n_boot = 200) {
  d <- df[!is.na(df[[time_col]]) & !is.na(df[[event_col]]) & df[[time_col]] > 0.01, ]
  d$t_use <- pmin(d[[time_col]], t_max)
  d$ev_use <- ifelse(d[[time_col]] <= t_max, d[[event_col]], 0L)
  step <- 0.25
  cuts <- seq(step, t_max - step, by = step)
  sp <- survSplit(Surv(t_use, ev_use) ~ ., data = d, cut = cuts, episode = "ep", zero = 0)
  # CRITICAL NON-LEAKY BASIS: fixed interval midpoint strictly determined by tstart (NEVER using t_use!)
  sp$t_mid <- sp$tstart + step / 2.0
  sp$log_t <- log(pmax(sp$t_mid, 0.05))
  # Natural cubic spline basis anchored at event-time quantiles (df = 3) + linear log-time test
  kn <- quantile(sp$log_t[sp$ev_use == 1], probs = c(0.33, 0.67), na.rm = TRUE)
  bkn <- range(log(pmax(t_grid, 0.05)))
  B_sp <- ns(sp$log_t, knots = kn, Boundary.knots = bkn)
  sp$b1 <- B_sp[, 1]
  sp$b2 <- B_sp[, 2]
  sp$b3 <- B_sp[, 3]

  fml <- as.formula(paste0("Surv(tstart, t_use, ev_use) ~ is_ilc + is_ilc:b1 + is_ilc:b2 + is_ilc:b3 + ", cov_formula_rhs))
  fml_lin <- as.formula(paste0("Surv(tstart, t_use, ev_use) ~ is_ilc + is_ilc:log_t + ", cov_formula_rhs))
  if (!is.null(weights_col)) {
    fit <- coxph(fml, data = sp, weights = sp[[weights_col]], robust = TRUE, id = sp$row_id)
    fit_lin <- coxph(fml_lin, data = sp, weights = sp[[weights_col]], robust = TRUE, id = sp$row_id)
  } else {
    fit <- coxph(fml, data = sp)
    fit_lin <- coxph(fml_lin, data = sp)
  }
  s_lin <- summary(fit_lin)$coefficients
  p_lin <- if ("is_ilc:log_t" %in% rownames(s_lin)) unname(s_lin["is_ilc:log_t", ncol(s_lin)]) else NA_real_
  # Joint Wald test for time-varying interaction (non-proportionality)
  cn <- c("is_ilc", "is_ilc:b1", "is_ilc:b2", "is_ilc:b3")
  b_hat <- coef(fit)[cn]
  V_hat <- vcov(fit)[cn, cn]
  tv_idx <- 2:4
  wald_tv <- as.numeric(t(b_hat[tv_idx]) %*% solve(V_hat[tv_idx, tv_idx]) %*% b_hat[tv_idx])
  p_tv <- 1 - pchisq(wald_tv, df = 3)

  B_grid <- predict(B_sp, newx = log(pmax(t_grid, 0.05)))
  X_grid <- cbind(1, B_grid[, 1], B_grid[, 2], B_grid[, 3])
  log_hr <- as.numeric(X_grid %*% b_hat)
  se_log_hr <- sqrt(diag(X_grid %*% V_hat %*% t(X_grid)))

  # Estimate crossover t* where log_hr crosses 0 from negative to positive (or lowest crossing after yr 1)
  find_cross <- function(lhr, tg) {
    for (k in 2:length(tg)) {
      if (tg[k] >= 1.0 && lhr[k - 1] < 0 && lhr[k] >= 0) {
        frac <- (0 - lhr[k - 1]) / (lhr[k] - lhr[k - 1])
        return(tg[k - 1] + frac * (tg[k] - tg[k - 1]))
      }
    }
    return(NA_real_)
  }
  t_star <- find_cross(log_hr, t_grid)

  # Parametric bootstrap from MVN(b_hat, V_hat) for t* CI
  set.seed(4322)
  L <- tryCatch(chol(V_hat), error = function(e) NULL)
  t_star_lci <- NA_real_; t_star_uci <- NA_real_; prob_cross <- NA_real_
  if (!is.null(L)) {
    draws <- matrix(rnorm(n_boot * 4), nrow = n_boot) %*% L
    t_stars <- numeric(n_boot)
    for (i in 1:n_boot) {
      b_i <- b_hat + draws[i, ]
      lhr_i <- as.numeric(X_grid %*% b_i)
      t_stars[i] <- find_cross(lhr_i, t_grid)
    }
    valid <- t_stars[!is.na(t_stars)]
    prob_cross <- length(valid) / n_boot
    if (length(valid) >= 20) {
      t_star_lci <- as.numeric(quantile(valid, 0.025))
      t_star_uci <- as.numeric(quantile(valid, 0.975))
    }
  }

  # Also run standard cox.zph on base Cox model
  fml_base <- as.formula(paste0("Surv(t_use, ev_use) ~ is_ilc + ", cov_formula_rhs))
  fit_base <- if (!is.null(weights_col)) coxph(fml_base, data = d, weights = d[[weights_col]], robust = TRUE) else coxph(fml_base, data = d)
  zph <- cox.zph(fit_base)
  p_zph <- if ("is_ilc" %in% rownames(zph$table)) zph$table["is_ilc", "p"] else NA_real_

  list(
    grid = data.frame(
      time_yr = t_grid,
      hr = exp(log_hr),
      lci = exp(log_hr - 1.96 * se_log_hr),
      uci = exp(log_hr + 1.96 * se_log_hr)
    ),
    t_star = t_star,
    t_star_lci = t_star_lci,
    t_star_uci = t_star_uci,
    prob_cross = prob_cross,
    p_tv_spline = p_tv,
    p_lin_logt = p_lin,
    p_zph = p_zph
  )
}

# Helper: Piecewise Cox across intervals
run_piecewise <- function(df, time_col, event_col, intervals, cov_rhs, weights_col = NULL, cohort_tag = "", ep_tag = "", adj_tag = "") {
  d <- df[!is.na(df[[time_col]]) & !is.na(df[[event_col]]) & df[[time_col]] > 0.001, ]
  out <- list()
  for (iv in intervals) {
    a <- iv[1]; b <- iv[2]
    sub <- d[d[[time_col]] > a, ]
    sub$t_seg <- pmin(sub[[time_col]], b) - a
    sub$ev_seg <- ifelse(sub[[time_col]] <= b, sub[[event_col]], 0L)
    fml <- if (nchar(cov_rhs) > 0) as.formula(paste0("Surv(t_seg, ev_seg) ~ is_ilc + ", cov_rhs)) else as.formula("Surv(t_seg, ev_seg) ~ is_ilc")
    fit <- tryCatch({
      if (!is.null(weights_col)) coxph(fml, data = sub, weights = sub[[weights_col]], robust = TRUE)
      else coxph(fml, data = sub)
    }, error = function(e) NULL)
    if (!is.null(fit)) {
      ex <- safe_cox_extract(fit, "is_ilc")
      out[[length(out) + 1]] <- data.frame(
        cohort = cohort_tag, endpoint = ep_tag, model = adj_tag,
        interval = paste0(a, "-", b, "yr"),
        n_at_risk = ex$n, events = ex$events,
        events_ilc = sum(sub$ev_seg[sub$is_ilc == 1]),
        events_idc = sum(sub$ev_seg[sub$is_ilc == 0]),
        hr = ex$hr, lci = ex$lci, uci = ex$uci, p = ex$p,
        stringsAsFactors = FALSE
      )
    }
  }
  do.call(rbind, out)
}

cat("[R] 1. Analyzing SCAN-B ER+/HER2-...\n")
sb <- read.csv(file.path(res_dir, "tmp_scanb_er_her2n.csv"), stringsAsFactors = FALSE)
sb$row_id <- seq_len(nrow(sb))
sb_pure <- sb[sb$hist_group %in% c("Pure_ILC", "Pure_IDC"), ]
sb_pure$is_ilc <- as.integer(sb_pure$hist_group == "Pure_ILC")

pw_rows <- list()
for (ep in list(c("rfi_yr", "rfi_ev", "RFI"), c("drfi_yr", "drfi_ev", "DRFI"), c("os_yr", "os_ev", "OS"))) {
  pw_rows[[length(pw_rows) + 1]] <- run_piecewise(sb_pure, ep[1], ep[2], list(c(0, 10), c(0, 5), c(5, 10)), "", NULL, "SCAN-B", ep[3], "Crude")
  pw_rows[[length(pw_rows) + 1]] <- run_piecewise(sb_pure, ep[1], ep[2], list(c(0, 10), c(0, 5), c(5, 10)), "age + log_size + ln_pos + nhg_num + chemo_any + endo_any", NULL, "SCAN-B", ep[3], "Multivariable")
  pw_rows[[length(pw_rows) + 1]] <- run_piecewise(sb_pure, ep[1], ep[2], list(c(0, 10), c(0, 5), c(5, 10)), "age + log_size + ln_pos + nhg_num + ror_t0 + chemo_any + endo_any", NULL, "SCAN-B", ep[3], "Multivariable_plus_ROR")
  pw_rows[[length(pw_rows) + 1]] <- run_piecewise(sb_pure, ep[1], ep[2], list(c(0, 10), c(0, 5), c(5, 10)), "", "ebal_wt", "SCAN-B", ep[3], "EntropyBalanced")
}
# Calendar-complete 2010-2015 SCAN-B RFI sensitivity (98.1% RFI coverage vs 24.9% in 2016-2018)
sb_pure_1015 <- sb_pure[!is.na(sb_pure$ref_year) & sb_pure$ref_year <= 2015, ]
pw_rows[[length(pw_rows) + 1]] <- run_piecewise(sb_pure_1015, "rfi_yr", "rfi_ev", list(c(0, 10), c(0, 5), c(5, 10)), "age + log_size + ln_pos + nhg_num + ror_t0 + chemo_any + endo_any", NULL, "SCAN-B_2010_2015", "RFI", "Multivariable_plus_ROR")

# SCAN-B Flexible Spline Time-Varying HR (RFI, DRFI, OS)
tv_grid_sb <- seq(0.5, 9.5, by = 0.25)
tv_sb_rfi <- fit_tv_spline_hr(sb_pure, "rfi_yr", "rfi_ev", "age + log_size + ln_pos + nhg_num + chemo_any", tv_grid_sb, 10.0)
tv_sb_drfi <- fit_tv_spline_hr(sb_pure, "drfi_yr", "drfi_ev", "age + log_size + ln_pos + nhg_num + chemo_any", tv_grid_sb, 10.0)
tv_sb_os <- fit_tv_spline_hr(sb_pure, "os_yr", "os_ev", "age + log_size + ln_pos + nhg_num + chemo_any", tv_grid_sb, 10.0)
tv_sb_rfi_eb <- fit_tv_spline_hr(sb_pure, "rfi_yr", "rfi_ev", "age + log_size + ln_pos + nhg_num", tv_grid_sb, 10.0, weights_col = "ebal_wt")
tv_sb_os_eb <- fit_tv_spline_hr(sb_pure, "os_yr", "os_ev", "age + log_size + ln_pos + nhg_num", tv_grid_sb, 10.0, weights_col = "ebal_wt")

# SCAN-B Competing-Risk CIF (DRFI vs non-DRFI death; RFI vs non-RFI death) across Pure ILC, Mixed, Pure IDC
sb_cr <- sb[!is.na(sb$drfi_yr) & !is.na(sb$drfi_ev) & sb$drfi_yr > 0, ]
# Construct competing event status: 1 = DRFI event, 2 = death without DRFI, 0 = censored
sb_cr$cr_time <- pmin(sb_cr$drfi_yr, ifelse(is.na(sb_cr$os_yr), sb_cr$drfi_yr, sb_cr$os_yr))
sb_cr$cr_stat <- ifelse(sb_cr$drfi_ev == 1, 1L, ifelse(!is.na(sb_cr$os_ev) & sb_cr$os_ev == 1 & sb_cr$os_yr <= sb_cr$drfi_yr + 0.05, 2L, 0L))
ci_sb <- cuminc(sb_cr$cr_time, sb_cr$cr_stat, sb_cr$hist_group)
tp_sb <- timepoints(ci_sb, times = c(3, 5, 7, 8, 9, 10))
write.csv(as.data.frame(tp_sb$est), file.path(res_dir, "r_scanb_cif_drfi_est.csv"))
write.csv(as.data.frame(tp_sb$var), file.path(res_dir, "r_scanb_cif_drfi_var.csv"))

# Also full curve grid for plotting Figure 2
sf_sb <- survfit(Surv(cr_time, factor(cr_stat)) ~ hist_group, data = sb_cr)
s_sb <- summary(sf_sb, times = seq(0, 10, by = 0.25), extend = TRUE)
df_cif_sb <- data.frame(
  strata = as.character(s_sb$strata),
  time_yr = s_sb$time,
  cif_event = s_sb$pstate[, 2],
  cif_event_se = s_sb$std.err[, 2],
  cif_comp = s_sb$pstate[, 3],
  n_risk = s_sb$n.risk[, 1]
)
write.csv(df_cif_sb, file.path(res_dir, "r_scanb_cif_curve.csv"), row.names = FALSE)

# SCAN-B Fine-Gray sHR for DRFI (0-5 vs >5 landmark)
sb_cr_pure <- sb_cr[sb_cr$hist_group %in% c("Pure_ILC", "Pure_IDC"), ]
sb_cr_pure$is_ilc <- as.integer(sb_cr_pure$hist_group == "Pure_ILC")
sb_cr_pure$cr_fac <- factor(sb_cr_pure$cr_stat, levels = c(0, 1, 2), labels = c("cens", "drfi", "death"))
fg_sb_all <- finegray(Surv(cr_time, cr_fac) ~ ., data = sb_cr_pure, id = Patient, etype = "drfi")
fit_fg_sb <- coxph(Surv(fgstart, fgstop, fgstatus) ~ is_ilc + age + log_size + ln_pos + nhg_num + chemo_any, data = fg_sb_all, weights = fgwt, cluster = Patient)
fg_sb_ex <- safe_cox_extract(fit_fg_sb, "is_ilc")

# Landmark >5yr Fine-Gray in SCAN-B
sb_cr_5 <- sb_cr_pure[sb_cr_pure$cr_time > 5.0, ]
sb_cr_5$cr_t5 <- sb_cr_5$cr_time - 5.0
fg_sb_5 <- finegray(Surv(cr_t5, cr_fac) ~ ., data = sb_cr_5, id = Patient, etype = "drfi")
fit_fg_sb5 <- coxph(Surv(fgstart, fgstop, fgstatus) ~ is_ilc + age + log_size + ln_pos + nhg_num + chemo_any, data = fg_sb_5, weights = fgwt, cluster = Patient)
fg_sb5_ex <- safe_cox_extract(fit_fg_sb5, "is_ilc")

cat("[R] 2. Analyzing METABRIC ER+/HER2- (15-yr Ultra-Late)...\n")
mb <- read.csv(file.path(res_dir, "tmp_metabric_er_her2n.csv"), stringsAsFactors = FALSE)
mb$row_id <- seq_len(nrow(mb))
mb_pure <- mb[mb$hist_group %in% c("Pure_ILC", "Pure_IDC"), ]
mb_pure$is_ilc <- as.integer(mb_pure$hist_group == "Pure_ILC")

for (ep in list(c("rfs_yr", "rfs_ev", "RFS"), c("os_yr", "dss_ev", "DSS"), c("os_yr", "os_ev", "OS"))) {
  pw_rows[[length(pw_rows) + 1]] <- run_piecewise(mb_pure, ep[1], ep[2], list(c(0, 15), c(0, 5), c(5, 15), c(5, 10), c(10, 15)), "", NULL, "METABRIC", ep[3], "Crude")
  pw_rows[[length(pw_rows) + 1]] <- run_piecewise(mb_pure, ep[1], ep[2], list(c(0, 15), c(0, 5), c(5, 15), c(5, 10), c(10, 15)), "age + log_size + ln_pos + grade_num + hormone + chemo", NULL, "METABRIC", ep[3], "Multivariable")
  pw_rows[[length(pw_rows) + 1]] <- run_piecewise(mb_pure, ep[1], ep[2], list(c(0, 15), c(0, 5), c(5, 15), c(5, 10), c(10, 15)), "", "ebal_wt", "METABRIC", ep[3], "EntropyBalanced")
}

tv_grid_mb <- seq(0.5, 15.0, by = 0.25)
tv_mb_rfs <- fit_tv_spline_hr(mb_pure, "rfs_yr", "rfs_ev", "age + log_size + ln_pos + grade_num + hormone + chemo", tv_grid_mb, 16.0)
tv_mb_dss <- fit_tv_spline_hr(mb_pure, "os_yr", "dss_ev", "age + log_size + ln_pos + grade_num + hormone + chemo", tv_grid_mb, 16.0)
tv_mb_os <- fit_tv_spline_hr(mb_pure, "os_yr", "os_ev", "age + log_size + ln_pos + grade_num + hormone + chemo", tv_grid_mb, 16.0)

# METABRIC Competing-Risk CIF (DSS vs Non-Cancer Death)
mb_cr <- mb[!is.na(mb$os_yr) & !is.na(mb$cr_vital) & mb$os_yr > 0, ]
ci_mb <- cuminc(mb_cr$os_yr, mb_cr$cr_vital, mb_cr$hist_group)
tp_mb <- timepoints(ci_mb, times = c(5, 10, 15, 20))
write.csv(as.data.frame(tp_mb$est), file.path(res_dir, "r_metabric_cif_dss_est.csv"))
write.csv(as.data.frame(tp_mb$var), file.path(res_dir, "r_metabric_cif_dss_var.csv"))

sf_mb <- survfit(Surv(os_yr, factor(cr_vital)) ~ hist_group, data = mb_cr)
s_mb <- summary(sf_mb, times = seq(0, 18, by = 0.5), extend = TRUE)
df_cif_mb <- data.frame(
  strata = as.character(s_mb$strata),
  time_yr = s_mb$time,
  cif_dss = s_mb$pstate[, 2],
  cif_dss_se = s_mb$std.err[, 2],
  cif_other = s_mb$pstate[, 3],
  cif_other_se = s_mb$std.err[, 3],
  n_risk = s_mb$n.risk[, 1]
)
write.csv(df_cif_mb, file.path(res_dir, "r_metabric_cif_curve.csv"), row.names = FALSE)

# METABRIC Fine-Gray sHR (DSS 0-5, 5-15, overall; Non-cancer death negative control)
mb_cr_pure <- mb_cr[mb_cr$hist_group %in% c("Pure_ILC", "Pure_IDC"), ]
mb_cr_pure$is_ilc <- as.integer(mb_cr_pure$hist_group == "Pure_ILC")
mb_cr_pure$cr_fac <- factor(mb_cr_pure$cr_vital, levels = c(0, 1, 2), labels = c("cens", "dss", "other"))
fg_mb_all <- finegray(Surv(os_yr, cr_fac) ~ ., data = mb_cr_pure, id = PATIENT_ID, etype = "dss")
fit_fg_mb <- coxph(Surv(fgstart, fgstop, fgstatus) ~ is_ilc + age + log_size + ln_pos + grade_num + hormone + chemo, data = fg_mb_all, weights = fgwt, cluster = PATIENT_ID)
fg_mb_ex <- safe_cox_extract(fit_fg_mb, "is_ilc")

fg_mb_oth <- finegray(Surv(os_yr, cr_fac) ~ ., data = mb_cr_pure, id = PATIENT_ID, etype = "other")
fit_fg_mb_oth <- coxph(Surv(fgstart, fgstop, fgstatus) ~ is_ilc + age + log_size + ln_pos + grade_num + hormone + chemo, data = fg_mb_oth, weights = fgwt, cluster = PATIENT_ID)
fg_mb_oth_ex <- safe_cox_extract(fit_fg_mb_oth, "is_ilc")

mb_cr_5 <- mb_cr_pure[mb_cr_pure$os_yr > 5.0, ]
mb_cr_5$os_t5 <- mb_cr_5$os_yr - 5.0
fg_mb_5 <- finegray(Surv(os_t5, cr_fac) ~ ., data = mb_cr_5, id = PATIENT_ID, etype = "dss")
fit_fg_mb5 <- coxph(Surv(fgstart, fgstop, fgstatus) ~ is_ilc + age + log_size + ln_pos + grade_num + hormone + chemo, data = fg_mb_5, weights = fgwt, cluster = PATIENT_ID)
fg_mb5_ex <- safe_cox_extract(fit_fg_mb5, "is_ilc")

# Save piecewise & spline outputs
pw_df <- do.call(rbind, pw_rows)
write.csv(pw_df, file.path(res_dir, "r_piecewise_cox_results.csv"), row.names = FALSE)

tv_grid_all <- rbind(
  cbind(cohort = "SCAN-B", endpoint = "RFI", tv_sb_rfi$grid),
  cbind(cohort = "SCAN-B", endpoint = "DRFI", tv_sb_drfi$grid),
  cbind(cohort = "SCAN-B", endpoint = "OS", tv_sb_os$grid),
  cbind(cohort = "SCAN-B", endpoint = "RFI_EBAL", tv_sb_rfi_eb$grid),
  cbind(cohort = "SCAN-B", endpoint = "OS_EBAL", tv_sb_os_eb$grid),
  cbind(cohort = "METABRIC", endpoint = "RFS", tv_mb_rfs$grid),
  cbind(cohort = "METABRIC", endpoint = "DSS", tv_mb_dss$grid),
  cbind(cohort = "METABRIC", endpoint = "OS", tv_mb_os$grid)
)
write.csv(tv_grid_all, file.path(res_dir, "r_tv_spline_curves.csv"), row.names = FALSE)

tv_summary <- data.frame(
  cohort = c("SCAN-B", "SCAN-B", "SCAN-B", "SCAN-B", "SCAN-B", "METABRIC", "METABRIC", "METABRIC"),
  endpoint = c("RFI", "DRFI", "OS", "RFI_EBAL", "OS_EBAL", "RFS", "DSS", "OS"),
  t_star = c(tv_sb_rfi$t_star, tv_sb_drfi$t_star, tv_sb_os$t_star, tv_sb_rfi_eb$t_star, tv_sb_os_eb$t_star, tv_mb_rfs$t_star, tv_mb_dss$t_star, tv_mb_os$t_star),
  t_star_lci = c(tv_sb_rfi$t_star_lci, tv_sb_drfi$t_star_lci, tv_sb_os$t_star_lci, tv_sb_rfi_eb$t_star_lci, tv_sb_os_eb$t_star_lci, tv_mb_rfs$t_star_lci, tv_mb_dss$t_star_lci, tv_mb_os$t_star_lci),
  t_star_uci = c(tv_sb_rfi$t_star_uci, tv_sb_drfi$t_star_uci, tv_sb_os$t_star_uci, tv_sb_rfi_eb$t_star_uci, tv_sb_os_eb$t_star_uci, tv_mb_rfs$t_star_uci, tv_mb_dss$t_star_uci, tv_mb_os$t_star_uci),
  prob_cross = c(tv_sb_rfi$prob_cross, tv_sb_drfi$prob_cross, tv_sb_os$prob_cross, tv_sb_rfi_eb$prob_cross, tv_sb_os_eb$prob_cross, tv_mb_rfs$prob_cross, tv_mb_dss$prob_cross, tv_mb_os$prob_cross),
  p_tv_spline = c(tv_sb_rfi$p_tv_spline, tv_sb_drfi$p_tv_spline, tv_sb_os$p_tv_spline, tv_sb_rfi_eb$p_tv_spline, tv_sb_os_eb$p_tv_spline, tv_mb_rfs$p_tv_spline, tv_mb_dss$p_tv_spline, tv_mb_os$p_tv_spline),
  p_lin_logt = c(tv_sb_rfi$p_lin_logt, tv_sb_drfi$p_lin_logt, tv_sb_os$p_lin_logt, tv_sb_rfi_eb$p_lin_logt, tv_sb_os_eb$p_lin_logt, tv_mb_rfs$p_lin_logt, tv_mb_dss$p_lin_logt, tv_mb_os$p_lin_logt),
  p_zph = c(tv_sb_rfi$p_zph, tv_sb_drfi$p_zph, tv_sb_os$p_zph, tv_sb_rfi_eb$p_zph, tv_sb_os_eb$p_zph, tv_mb_rfs$p_zph, tv_mb_dss$p_zph, tv_mb_os$p_zph)
)
write.csv(tv_summary, file.path(res_dir, "r_tv_spline_summary.csv"), row.names = FALSE)

fg_early_sum <- data.frame(
  cohort = c("SCAN-B", "SCAN-B", "METABRIC", "METABRIC", "METABRIC"),
  endpoint = c("DRFI_overall", "DRFI_gt5yr", "DSS_overall", "DSS_gt5yr", "OtherDeath_NegCtrl"),
  n = c(nrow(sb_cr_pure), nrow(sb_cr_5), nrow(mb_cr_pure), nrow(mb_cr_5), nrow(mb_cr_pure)),
  events = c(fg_sb_ex$events, fg_sb5_ex$events, fg_mb_ex$events, fg_mb5_ex$events, fg_mb_oth_ex$events),
  shr = c(fg_sb_ex$hr, fg_sb5_ex$hr, fg_mb_ex$hr, fg_mb5_ex$hr, fg_mb_oth_ex$hr),
  lci = c(fg_sb_ex$lci, fg_sb5_ex$lci, fg_mb_ex$lci, fg_mb5_ex$lci, fg_mb_oth_ex$lci),
  uci = c(fg_sb_ex$uci, fg_sb5_ex$uci, fg_mb_ex$uci, fg_mb5_ex$uci, fg_mb_oth_ex$uci),
  p = c(fg_sb_ex$p, fg_sb5_ex$p, fg_mb_ex$p, fg_mb5_ex$p, fg_mb_oth_ex$p)
)
write.csv(fg_early_sum, file.path(res_dir, "r_early_finegray_summary.csv"), row.names = FALSE)

cat("[R] 3. Analyzing MSK-CHORD HR+/HER2- Left-Truncated Organotropism & OS...\n")
mk_org <- read.csv(file.path(res_dir, "tmp_msk_chord_organ_lt.csv"), stringsAsFactors = FALSE)
organs <- unique(mk_org$organ)
org_res <- list()
org_cif_curves <- list()

for (org in organs) {
  sub <- mk_org[mk_org$organ == org, ]
  # Restrict Reproductive Organs (ovary/uterus/adnexa) strictly to female patients (excludes 35 male IDC pts & 2 male events!)
  if (org == "Reproductive Organs" && "is_female" %in% names(sub)) {
    sub <- sub[sub$is_female == 1, ]
  }
  # A. Landmark prospective post-sequencing (t > 0 among site-free at t <= 0), Pure ILC vs Pure IDC
  sp <- sub[sub$hist_group %in% c("Pure_ILC", "Pure_IDC") & sub$at_risk_landmark == 1 & sub$lm_time_mo > 0.01, ]
  sp$is_ilc <- as.integer(sp$hist_group == "Pure_ILC")
  sp$lm_fac <- factor(sp$lm_status, levels = c(0, 1, 2), labels = c("cens", "site", "death"))

  # Landmark Fine-Gray sHR (adjusted for age, dx_stage4, is_met_sample, prior_lines; patient-clustered sandwich SE)
  fg_lm <- tryCatch({
    fgd <- finegray(Surv(lm_time_mo, lm_fac) ~ ., data = sp, id = PATIENT_ID, etype = "site")
    fit <- coxph(Surv(fgstart, fgstop, fgstatus) ~ is_ilc + age + dx_stage4 + is_met_sample + prior_lines, data = fgd, weights = fgwt, cluster = PATIENT_ID)
    safe_cox_extract(fit, "is_ilc")
  }, error = function(e) list(hr = NA, lci = NA, uci = NA, p = NA, n = nrow(sp), events = sum(sp$lm_status == 1)))

  # Landmark Cause-Specific HR
  cs_lm <- tryCatch({
    fit <- coxph(Surv(lm_time_mo, lm_status == 1) ~ is_ilc + age + dx_stage4 + is_met_sample + prior_lines, data = sp)
    safe_cox_extract(fit, "is_ilc")
  }, error = function(e) list(hr = NA, lci = NA, uci = NA, p = NA, n = nrow(sp), events = sum(sp$lm_status == 1)))

  # Landmark 3-year & 5-year Aalen-Johansen CIF (Pure ILC, Mixed, Pure IDC)
  sp_all3 <- sub[sub$at_risk_landmark == 1 & sub$lm_time_mo > 0.01, ]
  ci_o <- tryCatch(cuminc(sp_all3$lm_time_mo, sp_all3$lm_status, sp_all3$hist_group), error = function(e) NULL)
  cif36_ilc <- NA_real_; cif36_idc <- NA_real_; cif60_ilc <- NA_real_; cif60_idc <- NA_real_; cif36_mix <- NA_real_
  if (!is.null(ci_o)) {
    tp_o <- tryCatch(timepoints(ci_o, times = c(36, 60)), error = function(e) NULL)
    if (!is.null(tp_o)) {
      rn <- rownames(tp_o$est)
      if ("Pure_ILC 1" %in% rn) { cif36_ilc <- tp_o$est["Pure_ILC 1", 1]; cif60_ilc <- tp_o$est["Pure_ILC 1", 2] }
      if ("Pure_IDC 1" %in% rn) { cif36_idc <- tp_o$est["Pure_IDC 1", 1]; cif60_idc <- tp_o$est["Pure_IDC 1", 2] }
      if ("Mixed_IDC_ILC 1" %in% rn) { cif36_mix <- tp_o$est["Mixed_IDC_ILC 1", 1] }
    }
    sf_o <- survfit(Surv(lm_time_mo, factor(lm_status)) ~ hist_group, data = sp_all3)
    so <- summary(sf_o, times = seq(0, 60, by = 3), extend = TRUE)
    if (ncol(so$pstate) >= 2) {
      org_cif_curves[[length(org_cif_curves) + 1]] <- data.frame(
        organ = org,
        strata = as.character(so$strata),
        time_mo = so$time,
        cif = so$pstate[, 2],
        cif_se = so$std.err[, 2]
      )
    }
  }

  # B. Counting-Process Left-Truncated from Diagnosis Date Surv(t_entry_mo, t_exit_mo, status)
  lt <- sub[sub$hist_group %in% c("Pure_ILC", "Pure_IDC") & sub$at_risk_lt == 1 & sub$lt_exit_mo > sub$lt_entry_mo + 0.01, ]
  lt$is_ilc <- as.integer(lt$hist_group == "Pure_ILC")
  lt$lt_fac <- factor(lt$lt_status, levels = c(0, 1, 2), labels = c("cens", "site", "death"))
  cs_lt <- tryCatch({
    fit <- coxph(Surv(lt_entry_mo, lt_exit_mo, lt_status == 1) ~ is_ilc + age + dx_stage4, data = lt)
    safe_cox_extract(fit, "is_ilc")
  }, error = function(e) list(hr = NA, lci = NA, uci = NA, p = NA, n = nrow(lt), events = sum(lt$lt_status == 1)))

  fg_lt <- tryCatch({
    fgd2 <- finegray(Surv(lt_entry_mo, lt_exit_mo, lt_fac) ~ ., data = lt, id = PATIENT_ID, etype = "site")
    fit2 <- coxph(Surv(fgstart, fgstop, fgstatus) ~ is_ilc + age + dx_stage4, data = fgd2, weights = fgwt, cluster = PATIENT_ID)
    safe_cox_extract(fit2, "is_ilc")
  }, error = function(e) list(hr = NA, lci = NA, uci = NA, p = NA, n = nrow(lt), events = sum(lt$lt_status == 1)))

  # Stratification sensitivity: De novo Stage 4 vs Stage 1-3 at diagnosis (Landmark)
  sp_s4 <- sp[sp$dx_stage4 == 1, ]
  sp_s13 <- sp[sp$dx_stage4 == 0, ]
  cs_s4 <- tryCatch(safe_cox_extract(coxph(Surv(lm_time_mo, lm_status == 1) ~ is_ilc + age + prior_lines, data = sp_s4), "is_ilc"), error = function(e) list(hr = NA, lci = NA, uci = NA, p = NA))
  cs_s13 <- tryCatch(safe_cox_extract(coxph(Surv(lm_time_mo, lm_status == 1) ~ is_ilc + age + is_met_sample + prior_lines, data = sp_s13), "is_ilc"), error = function(e) list(hr = NA, lci = NA, uci = NA, p = NA))

  org_res[[length(org_res) + 1]] <- data.frame(
    organ = org,
    n_at_risk_lm = nrow(sp),
    n_ilc_lm = sum(sp$is_ilc == 1),
    n_idc_lm = sum(sp$is_ilc == 0),
    ev_ilc_lm = sum(sp$lm_status == 1 & sp$is_ilc == 1),
    ev_idc_lm = sum(sp$lm_status == 1 & sp$is_ilc == 0),
    cif36_ilc = cif36_ilc, cif36_mix = cif36_mix, cif36_idc = cif36_idc,
    cif60_ilc = cif60_ilc, cif60_idc = cif60_idc,
    lm_fg_shr = fg_lm$hr, lm_fg_lci = fg_lm$lci, lm_fg_uci = fg_lm$uci, lm_fg_p = fg_lm$p,
    lm_cs_hr = cs_lm$hr, lm_cs_lci = cs_lm$lci, lm_cs_uci = cs_lm$uci, lm_cs_p = cs_lm$p,
    lt_n = nrow(lt), lt_ev = sum(lt$lt_status == 1),
    lt_fg_shr = fg_lt$hr, lt_fg_lci = fg_lt$lci, lt_fg_uci = fg_lt$uci, lt_fg_p = fg_lt$p,
    lt_cs_hr = cs_lt$hr, lt_cs_lci = cs_lt$lci, lt_cs_uci = cs_lt$uci, lt_cs_p = cs_lt$p,
    s4_cs_hr = cs_s4$hr, s4_cs_p = cs_s4$p,
    s13_cs_hr = cs_s13$hr, s13_cs_p = cs_s13$p,
    stringsAsFactors = FALSE
  )
}
write.csv(do.call(rbind, org_res), file.path(res_dir, "r_msk_organotropism_lt.csv"), row.names = FALSE)
write.csv(do.call(rbind, org_cif_curves), file.path(res_dir, "r_msk_organ_cif_curves.csv"), row.names = FALSE)

# MSK-CHORD Left-Truncated OS & Endocrine Backbone (AI vs Tamoxifen) Sensitivity
mk_os <- read.csv(file.path(res_dir, "tmp_msk_chord_os_lt.csv"), stringsAsFactors = FALSE)
mk_os_pure <- mk_os[mk_os$hist_group %in% c("Pure_ILC", "Pure_IDC"), ]
mk_os_pure$is_ilc <- as.integer(mk_os_pure$hist_group == "Pure_ILC")

# Left-truncated OS from diagnosis
mk_lt_os <- mk_os_pure[mk_os_pure$os_exit_from_dx_mo > mk_os_pure$entry_from_dx_mo + 0.01, ]
fit_os_lt_all <- coxph(Surv(entry_from_dx_mo, os_exit_from_dx_mo, os_ev) ~ is_ilc + age + dx_stage4 + is_met_sample + prior_lines, data = mk_lt_os)
fit_os_lm_all <- coxph(Surv(os_mo, os_ev) ~ is_ilc + age + dx_stage4 + is_met_sample + prior_lines, data = mk_os_pure[mk_os_pure$os_mo > 0.01, ])
fit_os_lm_met <- coxph(Surv(os_mo, os_ev) ~ is_ilc + age + dx_stage4 + prior_lines, data = mk_os_pure[mk_os_pure$os_mo > 0.01 & mk_os_pure$is_met_sample == 1, ])

# Endocrine backbone AI vs Tamoxifen in MSK-CHORD:
# (1) Primary strict pre-sequencing baseline model (START_DATE <= 0, adjusted for prior_lines)
mk_et <- mk_os_pure[mk_os_pure$first_et_class %in% c("AI", "TAM") & mk_os_pure$os_mo > 0.01, ]
stopifnot(all(mk_et$first_et_start_day <= 0, na.rm = TRUE))
mk_et$is_ai <- as.integer(mk_et$first_et_class == "AI")
fit_et_ilc <- coxph(Surv(os_mo, os_ev) ~ is_ai + age + dx_stage4 + is_met_sample + prior_lines, data = mk_et[mk_et$is_ilc == 1, ])
fit_et_idc <- coxph(Surv(os_mo, os_ev) ~ is_ai + age + dx_stage4 + is_met_sample + prior_lines, data = mk_et[mk_et$is_ilc == 0, ])
fit_et_int <- coxph(Surv(os_mo, os_ev) ~ is_ilc * is_ai + age + dx_stage4 + is_met_sample + prior_lines, data = mk_et)

# (2) True full-cohort all-starts time-varying endocrine exposure (tmerge) across ALL Pure ILC/IDC HR+/HER2- patients (N=2,592)
# Preserves ALL successive chronological drug-class switches (Unexposed -> AI/TAM, AI <-> TAM <-> AI, carry-forward of most recent initiated agent; AI precedence on same-day ties; zero immortal time!)
et_tv_raw <- read.csv(file.path(res_dir, "tmp_msk_chord_et_tv.csv"), stringsAsFactors = FALSE)
mk_tv_base <- mk_os_pure[mk_os_pure$os_mo > 0.01, ]
et_tv_sub <- et_tv_raw[et_tv_raw$PATIENT_ID %in% mk_tv_base$PATIENT_ID & et_tv_raw$et_class %in% c("AI", "TAM") & !is.na(et_tv_raw$start_mo), ]
# Encode class: 1L = TAM, 2L = AI; deduplicate same-day ties with AI precedence (max code)
et_tv_sub$et_code <- ifelse(et_tv_sub$et_class == "AI", 2L, 1L)
et_tv_dedup <- aggregate(et_code ~ PATIENT_ID + start_mo, data = et_tv_sub, FUN = max)
et_tv_dedup <- et_tv_dedup[order(et_tv_dedup$PATIENT_ID, et_tv_dedup$start_mo), ]

# Baseline state at t = 0: latest start <= 0 (0L = Unexposed, 1L = TAM, 2L = AI)
pre_et <- et_tv_dedup[et_tv_dedup$start_mo <= 0, ]
if (nrow(pre_et) > 0) {
  pre_last <- do.call(rbind, lapply(split(pre_et, pre_et$PATIENT_ID), function(df) df[nrow(df), , drop = FALSE]))
  names(pre_last)[names(pre_last) == "et_code"] <- "et_code0"
  mk_tv_base <- merge(mk_tv_base, pre_last[, c("PATIENT_ID", "et_code0")], by = "PATIENT_ID", all.x = TRUE)
} else {
  mk_tv_base$et_code0 <- NA_integer_
}
mk_tv_base$et_code0[is.na(mk_tv_base$et_code0)] <- 0L

# Post-sequencing chronological transitions (> 0 and < os_mo): keep every genuine state change (incl. repeat AI->TAM->AI reversals)
os_lookup <- setNames(mk_tv_base$os_mo, mk_tv_base$PATIENT_ID)
base_lookup <- setNames(mk_tv_base$et_code0, mk_tv_base$PATIENT_ID)
post_et <- et_tv_dedup[et_tv_dedup$start_mo > 0 & et_tv_dedup$start_mo < os_lookup[et_tv_dedup$PATIENT_ID], ]
post_switches <- do.call(rbind, lapply(split(post_et, post_et$PATIENT_ID), function(df) {
  pid <- df$PATIENT_ID[1]
  cur <- base_lookup[[pid]]
  keep <- logical(nrow(df))
  for (i in seq_len(nrow(df))) {
    if (df$et_code[i] != cur) {
      keep[i] <- TRUE
      cur <- df$et_code[i]
    }
  }
  df[keep, , drop = FALSE]
}))
rownames(post_switches) <- NULL

td <- tmerge(data1 = mk_tv_base, data2 = mk_tv_base, id = PATIENT_ID, death = event(os_mo, os_ev))
td <- tmerge(td, post_switches, id = PATIENT_ID, et_post = tdc(start_mo, et_code))
td$et_code_curr <- ifelse(is.na(td$et_post), td$et_code0, td$et_post)
td$et_state <- factor(
  ifelse(td$et_code_curr == 0L, "Unexposed", ifelse(td$et_code_curr == 1L, "TAM", "AI")),
  levels = c("TAM", "AI", "Unexposed")
)
# Programmatic assertions: verify full all-starts transitions including repeat reversals are preserved!
n_states_per_pt <- tapply(as.character(td$et_state), td$PATIENT_ID, function(x) length(unique(x)))
n_switching_pts <- sum(n_states_per_pt > 1)
n_ai_tam_sw <- sum(tapply(as.character(td$et_state), td$PATIENT_ID, function(x) all(c("AI", "TAM") %in% x)))
stopifnot(n_switching_pts >= 1200, n_ai_tam_sw >= 400, nrow(td) >= 4000)
fit_et_tv_int <- coxph(Surv(tstart, tstop, death) ~ is_ilc * et_state + age + dx_stage4 + is_met_sample + prior_lines, data = td, cluster = PATIENT_ID)
tv_ext <- safe_cox_extract(fit_et_tv_int, "is_ilc:et_stateAI")
tv_meta <- data.frame(
  n_patients = length(unique(td$PATIENT_ID)),
  n_intervals = nrow(td),
  n_deaths = sum(td$death),
  n_switching_patients = n_switching_pts,
  n_ai_tam_switchers = n_ai_tam_sw
)
write.csv(tv_meta, file.path(res_dir, "r_msk_et_tmerge_audit.csv"), row.names = FALSE)

os_rows <- list(
  c("MSK_LT_OS_from_Dx", unlist(safe_cox_extract(fit_os_lt_all, "is_ilc"))),
  c("MSK_Landmark_OS_All", unlist(safe_cox_extract(fit_os_lm_all, "is_ilc"))),
  c("MSK_Landmark_OS_MetSample", unlist(safe_cox_extract(fit_os_lm_met, "is_ilc"))),
  c("MSK_ET_AI_vs_TAM_in_ILC", unlist(safe_cox_extract(fit_et_ilc, "is_ai"))),
  c("MSK_ET_AI_vs_TAM_in_IDC", unlist(safe_cox_extract(fit_et_idc, "is_ai"))),
  c("MSK_ET_ILCxAI_Interaction", unlist(safe_cox_extract(fit_et_int, "is_ilc:is_ai"))),
  c("MSK_ET_TV_ILCxAI_Interaction", unlist(tv_ext))
)
os_df <- as.data.frame(do.call(rbind, os_rows), stringsAsFactors = FALSE)
colnames(os_df)[1] <- "analysis"
write.csv(os_df, file.path(res_dir, "r_msk_os_et_summary.csv"), row.names = FALSE)

cat("[R] ALL SURVIVAL & COMPETING-RISK MODELS COMPLETED CLEANLY.\n")
