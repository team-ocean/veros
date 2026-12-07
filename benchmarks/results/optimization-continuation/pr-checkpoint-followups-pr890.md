#### Relevant issue or PR

Follow-up for [#890](https://github.com/team-ocean/veros/pull/890).

#### Description of changes

Composing observation windows with `CheckpointedIntegrator.value_and_grad` can stall an MPI run if only some ranks supply a terminal cotangent. Each rank now raises a clear error before replay when the ranks disagree about whether a cotangent was supplied. Cotangent values can still differ across ranks.

An empty observation window evaluates the terminal objective and cotangent against its incoming state. Zero-step calls now skip timestep tracing and compilation, so a step that requires forcing or has no derivative rule can still supply a terminal-only response.

#### Testing done

On the previous PR head, the two-rank regression stalled with one rank in a host collective and the other inside the compiled forward step. The empty-window regression failed while tracing an unused callback. The combined follow-up passes five targeted pytest cases, including one-, two-, and four-rank CPU runs. These check rejection before replay, a direct-recurrence gradient for valid rank-local seeds, and analytic carry and parameter gradients for zero-step calls. Positive-length calls still reject unsupported step derivatives before replay.
