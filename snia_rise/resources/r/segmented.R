# Minimal bridge used by snia_rise.segmented.  The fitting itself is done by
# the original CRAN `segmented` package; this file only packages its outputs
# into a predictable named list for rpy2.

snia_fit_segmented_models <- function(
    x,
    y,
    weights = NULL,
    psi = NULL,
    ci_level = 0.95,
    ci_method = "score",
    seed = 0L,
    davies_k = 10L,
    davies_alternative = "two.sided",
    rds_path = NULL
) {
    warnings <- character(0)
    add_warning <- function(w) {
        warnings <<- c(warnings, conditionMessage(w))
        invokeRestart("muffleWarning")
    }

    result <- withCallingHandlers(
        tryCatch(
            {
                n <- length(x)
                if (is.null(weights)) {
                    lin <- stats::lm(y ~ x)
                } else {
                    lin <- stats::lm(y ~ x, weights = weights)
                }

                set.seed(seed)
                control <- segmented::seg.control(
                    n.boot = 10L,
                    display = FALSE,
                    seed = seed
                )
                if (is.null(psi)) {
                    seg <- segmented::segmented(
                        lin, seg.Z = ~x, control = control
                    )
                } else {
                    seg <- segmented::segmented(
                        lin, seg.Z = ~x, psi = psi, control = control
                    )
                }
                if (is.null(seg$psi) || nrow(seg$psi) != 1L) {
                    stop("segmented did not return a single breakpoint")
                }

                davies <- segmented::davies.test(
                    lin,
                    seg.Z = ~x,
                    k = as.integer(davies_k),
                    alternative = davies_alternative
                )

                # The score interval of Muggeo (2017) is preferred.  Keep the
                # delta interval as a fallback for fits where it cannot be
                # computed, and record that reduction in the result.
                psi_ci <- tryCatch(
                    stats::confint(
                        seg,
                        parm = "x",
                        level = ci_level,
                        method = ci_method
                    ),
                    error = function(e) {
                        if (identical(ci_method, "delta")) {
                            stop(e)
                        }
                        warning(
                            "Breakpoint confidence interval method '",
                            ci_method,
                            "' failed; using 'delta': ",
                            conditionMessage(e),
                            call. = FALSE
                        )
                        stats::confint(
                            seg,
                            parm = "x",
                            level = ci_level,
                            method = "delta"
                        )
                    }
                )
                used_ci_method <- if (identical(ci_method, "delta")) {
                    "delta"
                } else {
                    # If the fallback ran, the last warning records it.
                    if (any(grepl(
                        "using 'delta'", warnings, fixed = TRUE
                    ))) "delta" else ci_method
                }

                linear_coef <- stats::coef(lin)
                linear_vcov <- stats::vcov(lin)
                linear_summary <- summary(lin)

                # For segmented.lm, coef() includes a placeholder psi entry.
                # The estimated breakpoint is the value in seg$psi, while
                # vcov() uses the order (intercept, x, U1.x, psi1.x).
                linear_terms <- stats::coef(seg)[seq_len(3L)]
                segmented_vcov <- stats::vcov(seg)
                psi_est <- as.numeric(seg$psi[1L, "Est."])
                psi_se <- as.numeric(seg$psi[1L, "St.Err"])

                if (!is.null(rds_path)) {
                    saveRDS(
                        list(linear = lin, broken = seg, davies = davies),
                        file = rds_path
                    )
                }

                list(
                    ok = TRUE,
                    linear = list(
                        coef = unname(linear_coef),
                        vcov = unname(linear_vcov),
                        sigma = unname(linear_summary$sigma),
                        df_residual = as.integer(lin$df.residual),
                        n = as.integer(n),
                        loglik = as.numeric(stats::logLik(lin)),
                        bic = as.numeric(stats::BIC(lin)),
                        aic = as.numeric(stats::AIC(lin))
                    ),
                    broken = list(
                        coef = unname(linear_terms),
                        vcov = unname(segmented_vcov),
                        psi = psi_est,
                        psi_se = psi_se,
                        psi_ci_low = as.numeric(psi_ci[1L, 2L]),
                        psi_ci_high = as.numeric(psi_ci[1L, 3L]),
                        used_ci_method = used_ci_method,
                        sigma = unname(summary(seg)$sigma),
                        df_residual = as.integer(seg$df.residual),
                        n = as.integer(n),
                        loglik = as.numeric(stats::logLik(seg)),
                        bic = as.numeric(stats::BIC(seg)),
                        aic = as.numeric(stats::AIC(seg))
                    ),
                    davies = list(
                        statistic = as.numeric(davies$statistic),
                        parameter = as.integer(davies$parameter),
                        p_value = as.numeric(davies$p.value),
                        alternative = davies_alternative
                    )
                )
            },
            error = function(e) {
                list(ok = FALSE, error = conditionMessage(e))
            }
        ),
        warning = add_warning
    )

    result$warnings <- as.character(warnings)
    result
}

snia_segmented_versions <- function() {
    list(
        r = paste(R.version$major, R.version$minor, sep = "."),
        segmented = as.character(utils::packageVersion("segmented"))
    )
}
