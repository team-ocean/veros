# Differentiable-ocean execution contract

## Replacement `/goal` prompt

```text
Advance the differentiable-ocean campaign in /home/dion/codes/veros using
doc/design/optimization-agent-loop.md. Keep the campaign open-ended and alternate
exploration with exploiting useful findings. Preserve the original scientific
plan, criteria, working changes and evidence. Make technical decisions
autonomously within that scope. At each substantial cycle boundary, explain the
objective, what changed, what was saved, and your next direction so the owner
can redirect the work. Do not require a new commission for every work block.
The overall goal remains incomplete until its required deliverables and
applicable gates are addressed with verified evidence.
```

## What progress means

The [implementation plan](optimization-implementation-plan.md) owns scope and
criteria; the [completion gates](optimization-completion-gates.md) own scientific
support; the [existing ledger](optimization-goal-ledger.md) owns commitments.
This contract supersedes the commissioning-only policy introduced on November
28. The owner wants autonomous, open-ended research with regular delivery and
opportunities to redirect it. It changes execution, not scientific acceptance.
The [campaign review](optimization-campaign-review.md) retains past decisions and
ENG-1's completed outcome; it is not a requirement to obtain approval for each
new block. Earlier scientific failures and experiment-specific stopping rules
remain binding. This policy does not commission the proposed revised grid study.

Progress means a usable Veros capability, a scientific answer that changes a
campaign decision, or independently useful engineering. Exploration can be
valuable before any of those is delivered. Its uncertainty must remain visible;
local checks are evidence, not automatic proof that further investment pays off.

## Alternate exploration and exploitation

Keep one scientific objective active, connected to a named campaign commitment,
and maintain a short stable checklist through a useful outcome. The full path
need not be solved before research begins. Distinguish that objective from the
current hypothesis and immediate experiment. Compare another available objective
when choosing where to invest; familiarity with a branch is not a priority reason.

**Explore:** Investigate an important uncertainty, test mechanisms, or try a
plausible approach. Before a block, state what could be learned, why that matters,
its experiment/resource limits, and what would cause a change of approach. Default
review horizon: about two hours of active effort. This bounds the current bet,
not the campaign or the total lifetime of a worthwhile research direction.

**Exploit:** Convert findings into something usable: implement a justified fix,
finish independent validation, save a coherent change, prepare a motivated PR,
or finish a scientific result. Do not enlarge the research question during this
block. Default review horizon: about one hour; finish earlier on delivery. Tests
and packaging must serve an actual result, not create activity for this phase.

After an exploration block, look first for an exploitation opportunity. Allow
one additional exploration block when its next test is genuinely discriminating
and preferable to consolidating or pursuing another objective. Do not run more
than two exploration blocks consecutively without a consolidation decision and
owner-facing report. If nothing useful can be exploited, say so; do not manufacture
commits or documents. Repeated cycles with no usable result require switching
approach or objective, not indefinitely renewing the same line of investigation.

At block boundaries, decide and continue autonomously: exploit a finding, change
hypothesis, switch objective, or continue a justified exploration. Report the next
direction so the owner can intervene; no routine approval or reply is required.
The owner may redirect priorities at any time. Seek a decision only when the
next step needs a material change of campaign scope, scientific criteria,
permissions or resources beyond existing authorization, or no worthwhile path
remains. Do not silently substitute a different scientific question.

Track cumulative effort and delivered outcomes for the scientific objective
across blocks and resumptions. Report active effort separately from compute and
acknowledge missing records; do not invent token telemetry. Review horizons do
not reset experiment caps, erase prior spending, or override stop-on-failure
rules. Reopening a deferred experiment needs a new discriminating hypothesis or
relevant evidence under the plan, not merely a new block name. Use execution
limits where available; prompt instructions do not enforce platform budgets.

## Keep the technical work rigorous and small

- Read applicable repository instructions, the active objective and block, relevant plan
  and ledger sections, primary reports, and code needed for the next decision.
  Do not routinely reload papers, histories or entire result directories.
- Before a test, identify competing explanations, the separating observation,
  and how either result changes the decision. If outcomes imply the same next
  action, drop or redesign it. After two uninformative tests, change approach or
  switch within the block limits; do not rename the investigation to reset costs.
- Reuse compatible evidence before new integrations. Verify sources, inputs,
  physics, references and runtime. Refresh affected dependencies only. Retain
  failures and exact lineage; do not audit an unchanged audit.
- Follow the plan's experiment specifications, acceptance criteria, independent
  validation and resource guards. New physics/scales/criteria require a separate
  specification within the campaign scope, not silent relaxation. A revised
  model cannot clear an original failed configuration.
- Verify the exact scientific response and horizon: physical validity, replay,
  derivatives, independent finite changes, useful update sizes, and any applicable
  solver/stability/reference gates. Component agreement does not establish an
  end-to-end capability. Independent checks need a separate calculation or oracle.
- Default to one investigator. Serialize numerical workers, verify actual process
  identity and available resources, and retain replay/memory accounting. An old
  running report is not a live worker. No unchanged failed or blind larger runs.

Retain frozen specifications, raw results and costs through existing machinery.
Update only affected canonical status, tests and paper claims when verified
meaning changes. Correct false claims promptly. Do not create recurring audit
reports, a second ledger, or copy result narratives into several documents.

## Save engineering that deserves review

Ask whether the change is useful to Veros users or maintainers, including if the
surrounding research is abandoned. If its value depends on an unproven model,
retain it as clearly scoped research; do not force it into a supported feature.
Save independent fixes without waiting for the whole investigation to finish.

Isolate the necessary patch, dependencies, tests and brief documentation on a
focused branch. Preserve unrelated uncommitted work and frozen evidence. Reuse
appropriate validation; do not sweep the campaign tree or large result archives
into a commit. Prefer updating a relevant existing PR to publishing fragments.

The PR must first explain the concrete problem, why fixing it matters, and what
users can now do. Then describe behavior, evidence and material limitations.
Internal experiment names and test inventories are not the motivation. Verify
saved commits and live PR state before claiming them. Follow established target
and publication authorization; never guess an upstream or merge automatically.
If network or validation blocks publication, preserve the local result and name
what is missing. A scientific investment decision and a PR readiness decision
are separate judgments.

## Report for the campaign owner

Give one substantive report per substantial explore/exploit cycle, typically
after two to four hours of active work, or earlier for a significant outcome,
a change of scientific objective, or a decision needing owner intervention.
Batch short blocks and minor test results; neither a ten-minute task nor each
activation needs a full report. Do not wait a calendar day to disclose a major
change in direction. This is a work-loop rule, not a scheduled task. Keep any
required operational updates brief.

A report should normally fit in 200–300 words and explain:

- Which campaign objective the work serves and the physical/practical reason.
- What materially changed, and where we are in the same short checklist of major
  achievements through a useful outcome, rather than the next experiment.
- Whether this cycle explored or exploited, what was learned versus delivered,
  and what has actually been saved or made reviewable.
- Cumulative effort on this objective, the strongest reason to stop or switch,
  and why the proposed next direction is preferable to the alternative.
- What the agent will do next unless redirected. Flag genuine owner decisions;
  otherwise continue without waiting for permission.

Write for a Veros researcher who has missed the investigation. Explain actual
physical/computational meaning, not local names. Use numbers only when their
comparison changes judgment; link evidence for detail. Do not manufacture benefit
claims to fill the format. Missing rationale warrants reassessing priority.
Keep only the latest objective, mode, comparison baseline and effort counter in
the current handoff; no report archive is needed. Writing the report must not trigger another
investigation. Reporting does not reset costs or relax experiment admission.

## Previous investigative handoff — reference only

The following block is retained verbatim to preserve the prior investigator's
state and evidence. Its proposed next experiment was parked by the campaign
review. It is not an automatic live queue: reassess its scientific rationale and
admission under the current explore/exploit policy before acting.

## Resume block — November 28, 2026

**Goal:** Active. Original criteria, 35 cases, 102 protected sources and failed runs retained.

**Milestone:** Decide whether the energy-balanced mixing response transfers to a withheld native state.

- [x] Verify physical budgets and mixing sensitivities in the original two-step rollout.
- [ ] **We are here:** Check the prespecified withheld state after its actual native opening.
- [ ] Compare signed mixing work with an independent derivative on that state.
- [ ] Decide the scope for transfer from the unchanged energy and response checks.

**Baseline:** The [original two-step embedded response](../../benchmarks/results/optimization-continuation/eos5-embedded-two-step-response-decision-v1.json) completes the short-rollout milestone in the selected coastal pair. Both original signs and scales pass the independent work checks. The nearest earlier withheld checkpoint has positive turbulence and stable stratification but fails the archived mixing-length admission.

**Effort:** 103s guarded for energy supply and final work direction, plus the saved-state screen. Active effort records are incomplete.

**Saved:** Paired advance and sensitivities in draft PR #919. The forcing and two-step derivative patch remain local.

**Next:** Measure the actual withheld prevertical opening once. Stop if the unchanged branch or energy admission fails.
