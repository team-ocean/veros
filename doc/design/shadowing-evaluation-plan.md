# Shadowing evaluation for Veros statistical responses

This candidate-method study supports conditional M4b in the
[implementation and research plan](optimization-implementation-plan.md).
The [support status](optimization-completion-gates.md) records the current ocean
prerequisites. Periodic invariant responses form M4a's separate basin baseline.
The target here is full sensitivity of long-time chaotic ocean statistics to
persistent controls. Finite-trajectory derivatives retain their own definition.

## Question and candidates

Determine whether shadowing-based estimators provide useful, affordable
statistical derivatives for the intended Veros configurations. Check whether
those configurations actually exhibit chaotic variability before selecting a
chaotic-response method. Stable equilibria and cycles retain their implicit
response methods.

The [reference-system comparisons](chaotic-response-feasibility.md) already
exercise the following methods within their declared scopes:

- [NILSS](https://doi.org/10.1016/j.jcp.2017.06.033), a tangent method that limits
  its least-squares calculation to an unstable subspace. Its control/objective
  scaling suits a small number of directions and several observables.
- [NILSAS](https://doi.org/10.1016/j.jcp.2019.06.035), an adjoint method suitable
  for a few scalar objectives and many controls.
- Full least-squares shadowing on small test systems as a numerical comparison,
  and ensemble finite differences as an independent statistical check and a
  candidate primary ocean estimator for small control sets.

Shadowing alone is not automatically the complete derivative of the physical
invariant statistics. [Ni, 2021](https://doi.org/10.1137/20M1388255) identifies an
unstable contribution omitted by nonintrusive shadowing algorithms. Evaluate
that bias explicitly. If it matters, investigate a full linear-response method
with the missing contribution, such as the
[fast adjoint response approach](https://doi.org/10.1137/22M1522383), and compare
its assumptions and implementation cost with ensemble alternatives.

## Evaluation sequence

1. Reuse the completed stable, density-response, and nonintrusive reference
   comparisons. Preserve the test exposing shadowing bias. New estimator
   variants need independent full-response references before ocean adoption.
2. Establish credible stationary ocean sampling with calendar-matched windows,
   changed starts, longer preparation, correlation times, and uncertainty.
   Measure an independent finite-response signal at multiple perturbation sizes.
   Stop or reformulate if adjustment or sampling noise prevents interpretation.
3. Budget tangent growth, leading Lyapunov exponents, near-neutral directions,
   unstable-subspace dimension, and full workflow cost. Compare forward ensemble
   response with a scalable full-response candidate before further implementation.
   Add ocean segmentation and QR only where this comparison justifies them.
4. Specify the differentiated state, including necessary multistep histories,
   and handle fixed inventories and gauges consistently. Account for periodic
   forcing phase and any neutral time direction according to the chosen method.
   Apply the formulation to the actual discrete numerical map.
5. Compare estimates across segment lengths, unstable-subspace sizes, total
   integration lengths, starting states, and forcing phases. Validate against
   long independent forward ensembles at multiple finite-difference scales,
   separating sampling error from systematic bias.
6. Extend the adjoint variant when its control/objective scaling is useful.
   Reuse the existing VJP and checkpoint infrastructure while adding the
   shadowing constraints. Measure orthogonalization, replay, and least-squares
   costs as well as numerical timestep costs.
7. Evaluate means first, then variance and smooth exceedance observables. Test
   the resulting gradient in a finite optimization update with independently
   evaluated statistical improvement.

## Decision gate

Adopt an estimator only where its derivative agrees with independently resolved
responses, its bias is acceptably bounded for the study, and its cost fits the
declared resource budget. A bounded tangent or adjoint and a small least-squares
residual alone are insufficient.

Report the validated configuration and attractor, sensitivity to numerical
parameters, sampling uncertainty, runtime, and peak memory. When transitions or
bifurcations invalidate a local response description, report that limitation.
A derivative within one attractor does not establish transition probabilities
or the response of an ensemble spanning multiple regimes.

The next ocean deliverable is a bounded comparative feasibility report with a
decision to continue, reformulate, or defer. It must account for full response,
sampling precision, and cost before committing to an ocean estimator. An
unresolved report leaves that capability open. Completed reference benchmarks
do not establish ocean support.
