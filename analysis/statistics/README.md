# Statistics helpers

`stats_helpers.py` is shared by the scripts in `analysis/tables/` and `analysis/figures/`.

- Unit of analysis: the training seed (five seeds: 9456, 1887, 5578, 5987, 516). A seed's score for a partner and
  seat is the mean sparse team return over its 40 evaluation episodes; "both seats" is the mean of the two seat means.
- Paired contrasts: per-seed differences on matched seeds; exact two-sided sign-flip p-value of the mean difference
  (2^5 = 32 sign patterns); Holm adjustment within a family; t-based 95% and 90% confidence intervals.
- Decision rules: *observed* if all five differences share the sign and the 95% CI excludes 0; *equivalent* if the
  90% CI lies within +/-20 reward points; otherwise *inconclusive*.
- Rounding: `r1` rounds half up (used for the mean +/- SD tables); `r1_contrast` reproduces the published contrast
  table (round to 2 dp, then 1 dp in binary floating point, so some exact halves round down). CSV outputs keep full
  precision.
