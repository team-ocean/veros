# Full-response expanding-map feasibility

The [recorded benchmark](../../benchmarks/results/optimization-continuation/chaotic-full-response/result.json)
resolves nonzero invariant responses omitted by bounded least-squares shadowing.
Its forty checks pass, alongside ten analytic and regression tests. This is a
one-dimensional reference experiment, not an ocean NILSS/NILSAS implementation
or selection of an ocean estimator.

For the circle map

\[
F_a(x)=2x+a_h\frac{\sin(2\pi h x)}{2\pi}\pmod 1,
\]

the density at zero parameters is uniform. The unperturbed transfer operator is
\(L f(y)=[f(y/2)+f((y+1)/2)]/2\). Writing the forcing as \(b_h\), differentiating
the density equation gives

\[
(I-L)\rho'_h=-\tfrac12 Lb'_h,\qquad \int\rho'_h=0.
\]

This specializes the transfer-operator approach described in
[Baladi, *Linear response, or else*](https://www.imj-prg.fr/wp-content/uploads/2020/prix/baladi2014.pdf).
The two inverse branches cancel the frequency-one forcing's density response.
Frequency two gives \(\rho'_2=-\cos(2\pi x)\); frequency four gives
\(\rho'_4=-2\cos(2\pi x)-2\cos(4\pi x)\). These independently derived formulas
provide nonzero analytic controls for the density tangent and adjoint solves.

For the observable \(\cos(2\pi x)\), the measured comparisons are:

| Forcing frequency | Exact full response | Bounded shadowing, 65,536 steps | Independent forward difference, step 0.03 |
| --- | --- | --- | --- |
| 2 | −0.5 | 0.00012 | −0.4988 ± 0.0057 standard error |
| 4 | −1 | 0.00169 | −1.0058 ± 0.0056 standard error |

Density grids with 64, 128 and 256 points reproduce the analytic response matrix,
including three observables and three forcing directions. The largest recorded
density-equation residual is below `1e-12`. Tangent and adjoint density solves
agree. Bounded shadowing also passes its own transpose and segment-continuity
checks while omitting these nonzero responses.

Ordinary forward ensembles use two parameter steps, changed initial samples,
longer burn-in and sampling windows, and two population budgets. Nonlinear
inverse-branch density references quantify finite-step bias separately from
sampling uncertainty. For frequency four, the first observable's central
difference is −1.04675 at step 0.1 and −1.00386 at step 0.03. Neither value is
the exact infinitesimal response. All independent forward comparisons pass
against their finite-step references; at step 0.03 the exact response lies
within three standard errors for every observable at both sampling budgets.
The [independent evidence audit](../../benchmarks/results/optimization-continuation/chaotic-full-response-verification.json)
reconstructs these uncertainty checks and verifies the saved densities against
their analytic formulas.

The main worker takes 8.6 guarded seconds and no ocean steps. Dense density
grids are useful references here, but their resolution grows exponentially
with state dimension. The next ocean gates remain forward stationarity,
unstable-dimension measurement, and validation of a scalable full-response
estimator that includes the contribution omitted by bounded shadowing.

## Independent nonintrusive tangent and adjoint comparison

The [segmented comparison](../../benchmarks/results/optimization-continuation/nonintrusive-shadowing-comparison/result.json)
adds independent NILSS and NILSAS research prototypes for discrete maps without
neutral directions. It follows the unstable-subspace construction in
[Ni and Wang](https://arxiv.org/html/1611.00880v5) and the discrete backward
recurrence in [Ni and Talnikar, Appendix B](https://arxiv.org/html/1801.08674#A2).
A two-dimensional invertible cat map has one unstable direction. Smooth
coordinate conjugacies give an independently derived full response of `-0.5`
for each matching cosine observable, with zero cross responses. Both methods
resolve these responses across two seeds, two window lengths and two segment
lengths. Independent invariant pushforward samples support the analytic values.
These samples use the known invariant measure, not a fitted ocean distribution.

All 54 comparison checks pass in 2.8 guarded seconds at 86 MiB. The
[independent verification](../../benchmarks/results/optimization-continuation/nonintrusive-shadowing-verification.json)
reconstructs all ten saved native forward/backward recurrences and finite-window
boundary identities. Fifty regressions include native JAX JVP/VJP callbacks,
dense full-state least squares, and rotating stable/unstable directions.
The finite-window tangent and adjoint estimates differ by their measured
boundary term; they are not asserted to be identical.

The separate expanding-map stress test still excludes bare shadowing as a full
invariant-response estimator. At 8192 steps, the frequency-two response of the
first observable is approximately `-0.00264` or `-0.0000092`, depending on seed,
against the full value `-0.5`. The independent backward method has the same
limitation. This map is noninvertible, so no diffeomorphism theorem is applied
to that comparison. The ocean prerequisites remain stationary sampling,
unstable-subspace cost, neutral/phase conventions, and validation of the missing
response contribution before estimator adoption.
