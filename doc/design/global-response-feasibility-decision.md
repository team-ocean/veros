# Bounded global adjustment and chaotic-response decision

Defer further unchanged global root, annual-orbit, and chaotic-response runs at
the existing experiment budgets. The selected physical configuration has no
accepted global root or annual cycle, its saved sampling windows fail the drift
screens, and its turbulence-energy interpretation requires reformulation.
No global implicit or chaotic sensitivity is supported. The native reverse
execution workaround also needs its own composition validation. These are
separate gates; clearing one does not clear the others.

The [prepared-state linear verification](../../benchmarks/results/optimization-continuation/prepared-linear-verification.json)
already independently reconstructs residuals `0.117523` and `0.152919` for the
native and polynomial trials, above Newton admission `0.1`. The state residual
`0.418631` remains above the archived root threshold below `1e-12`. Retain those
criteria and the original product checks. Neither an accepted root nor its
absence follows from these bounded failures. Another unchanged linear solve
does not distinguish an inadequate preconditioner from an inappropriate
attracting-root assumption.

The [monthly sampling run](../../benchmarks/results/optimization-continuation/global-seasonal-monthly-deterministic-gpu/result.json)
integrates 10,800 daily steps through years 21–50, taking 262.1 guarded seconds
at 1689 MiB peak process memory. It retains bitwise endpoint parity. The new
[independent reconstruction](../../benchmarks/results/optimization-continuation/global-sampling-reconstruction.json)
recomputes all annual means and calendar-matched split changes from the 360
monthly observations. In the report's diagnostic units, the changes between
the first and last fifteen-year means are:

| Observable | Split mean change | Range across matched calendar months |
| --- | ---: | ---: |
| Northern heat | 10.7121 | 10.5995 to 10.8611 |
| ACC | -7.64391 | -7.78356 to -7.52283 |
| AMOC | 0.266881 | 0.233914 to 0.295985 |

Calendar matching preserves the sign in every month, so a different sampled
season is not the explanation for these split changes. Linear trends describe
97.9–99.8% of the annual-mean variation in these windows. This descriptive fit
does not distinguish ongoing adjustment from low-frequency variability or prove
absence of an eventual stationary regime. Treating the detrended remainder as
stationary would introduce an unvalidated response definition. The existing
correlation-time and effective-sample-size summaries remain conditional
descriptors, not validated sampling precision for a stationary ocean. The new
reconstruction costs 0.13 wall seconds at 39 MiB RSS and no ocean steps.

The [TKE decision](neutral-tke-formulation-decision.md) additionally excludes
physical adoption of the tested signed-energy policies at their saved ten-year
states. A new global preparation first needs an explicit energy interpretation,
work source or consuming-flux limit, and short physical/numerical validation.
For the chosen replacement, specify whether the question requires a steady
root, a periodic orbit, or a stationary fluctuating distribution. Then select a
bounded solver or sampling experiment whose result can distinguish slow
adjustment, product error, conditioning, and failure of the selected attractor
assumption. Retain the multistep state, inventories, pressure gauge and forcing
phase. A longer unchanged preparation is not admitted solely because the
previous run stopped short of a desired response.

Chaotic-ocean estimator comparison remains deferred until stationary sampling
and a forward finite-response signal have credible precision. The expanding-map
and NILSS/NILSAS reference successes retain their narrower scope. No additional
reference-map run can close the missing ocean gate. Stable periodic basin
support remains available for its independently verified compositions.
