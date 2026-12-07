"""Reconcile the published CUDA reverse and finite-loss evidence with cell 32."""

from collections import Counter
import json
import math
from pathlib import Path
import re
import time

from published_geometry_support_reconciliation_v1 import ROOT, REPO, digest, reference, verified


PREFIX = "published-cuda-support-reconciliation-v1"
REPORTS = (
    "published-reverse-cache-v2", "published-reverse-tracer-seeds-v2",
    "published-anchor-pressure-v1", "published-anchor-pressure-window-v1", "published-anchor-pressure-crossing-v1",
    "published-inverse-switch-transfer-v1", "published-inverse-switch-counterfactual-v1",
    "published-inverse-recipient-intervention-v1",
)
GUARDS = (
    "published-reverse-cache-v1-seed", "published-reverse-cache-v2-seed", "published-reverse-cache-v2-warm",
    "published-reverse-tracer-seeds-v1", "published-reverse-tracer-seeds-v2",
    "published-anchor-pressure-v1-native", "published-anchor-pressure-v1-oracle",
    "published-anchor-pressure-window-v1", "published-anchor-pressure-crossing-v1",
    "published-inverse-switch-transfer-v1", "published-inverse-recipient-intervention-v1",
)
SCOPE = (
    "The published CUDA build verifies sampled one-step tracer and momentum reverse products. "
    "Three ten-day centered pressure comparisons and the original thirty-day two-radius geometry loss retain "
    "their failures. A one-day diagnostic excluding a single legacy TKE recipient conserves total allocated work "
    "and accounts for 97.5% of the two-radius loss discrepancy. Case 32 and all other original classifications "
    "retain their scope."
)
PAPER_ANCHOR = "#### 33. Equilibrium geometry: `geometry_equilibrium`"
PAPER_TEXT = """On the retained day-10 carry, the default CUDA reverse passes 162 independent
tracer-history comparisons and checks at 26 wet momentum-history entries. The
ten-day pressure check passes one of four centered pairs. The other three
switch the same legacy TKE recipient and lose its day-18 diffusivity increase.
Held-out momentum tests verify the resulting observation jump. In a separate
native replay, excluding that recipient for day 17 conserves total allocated
work and reproduces the predicted day-20 temperature and full thirty-day loss
changes within 0.4%. This reduces the two-radius difference gap by 97.5% for
the intervened endpoint. The original thirty-day ordinary loss still fails
its centered admission. Fitting and physical adoption remain open.
[Tracer reverse](../../benchmarks/results/optimization-continuation/published-reverse-tracer-seeds-v2-decision.json) ·
[One-step pressure](../../benchmarks/results/optimization-continuation/published-anchor-pressure-v1-decision.json) ·
[Ten-day pressure](../../benchmarks/results/optimization-continuation/published-anchor-pressure-window-v1-decision.json) ·
[Observation transfer](../../benchmarks/results/optimization-continuation/published-inverse-switch-transfer-v1-decision.json) ·
[Native intervention](../../benchmarks/results/optimization-continuation/published-inverse-recipient-intervention-v1-decision.json)

"""


def main():
    started = time.monotonic()
    destination = ROOT / f"{PREFIX}.json"
    archive = ROOT / f"{PREFIX}-archives"
    assert not destination.exists() and not archive.exists()
    parent = ROOT / "checkpoint-tke-grid-support-reconciliation-v1.json"
    previous = json.loads(parent.read_text())
    paper = REPO / "doc/paper/veros-experiments.md"
    index = REPO / "doc/paper/veros-experiment-evidence.json"
    documents = {paper: paper.read_text(), index: index.read_text()}
    historical = {item["current"]["path"]: item["current"]["sha256"] for item in previous["documents"]}
    assert digest(index) == historical[reference(index)["path"]]

    old = json.loads(documents[index])
    cases = old["cases"]
    assert len(cases) == len({row["case"] for row in cases}) == 35
    for field, counts in (("draft_classification", "draft_classification_counts"), ("inventory_outcome", "original_inventory_counts")):
        assert Counter(case[field] for case in cases) == old[counts] == previous[counts]
    for case in cases:
        report = case["selected_primary_report"]
        assert report["hash_matches_preserved_inventory"]
        verified(report["path"], report["sha256"])
    case = next(row for row in cases if row["case"] == "geometry_trajectory")
    assert case["draft_classification"] == "verification_unresolved"
    ledger = (REPO / "doc/design/optimization-goal-ledger.md").read_text()
    commitments = re.findall(r"^\| ([A-Z]+\d+[ab]?) \|", ledger, re.M)
    assert len(commitments) == len(set(commitments)) == previous["commitments_preserved"] == 44

    paths = [ROOT / f"{name}-decision.json" for name in REPORTS]
    decisions = [json.loads(path.read_text()) for path in paths]
    for decision in decisions:
        for name, value in decision.get("sources", {}).items():
            verified(name, value)
    cache, tracer, pressure, window, crossing, transfer, predicted, native = decisions
    assert cache["replay_fields"] == 137 and all(row["passed"] for row in cache["samples"])
    assert tracer["all_comparisons_pass"] and sum(row["passing"] for row in tracer["lanes"].values()) == 162
    assert pressure["all_comparisons_pass"] and sum(row["wet_levels"] for row in pressure["rows"].values()) == 26
    centered = [pair for row in window["rows"].values() for pair in row["centered"]]
    assert not window["numerical_gate_passes"] and len(centered) == 4
    assert sum(pair["error_over_tolerance"] <= 1 for pair in centered) == 1
    assert crossing["all_holdouts_pass"] and transfer["day20"]["passes"] and transfer["day30"]["passes"]
    assert predicted["counterfactual_intervals_intersect"] and native["accounts_for_original_discrepancy"]
    assert not predicted["original_gate_changed"] and not native["original_gate_changed"]
    unmodified = ROOT / "published-inverse-ordinary-v1-decision.json"
    assert json.loads(verified(unmodified, "40125c5a92f16facbcb8cd5b57fd6de3ff299d19442ff98334f9ea871bd7af56").read_text())[
        "status"
    ] == "two_radius_derivative_excluded"

    guards = []
    for name in GUARDS:
        path = ROOT / f"{name}-guard.json"
        guard = json.loads(path.read_text())
        guards.append(dict(report=reference(path), seconds=guard["resource_budget"]["seconds"],
                           returncode=guard.get("returncode", 0), stop_reason=guard.get("stop_reason")))
    total = math.fsum(item["seconds"] for item in guards)
    assert math.isclose(total, transfer["linked_cache_and_pressure_seconds"] + native["guarded_seconds"], abs_tol=1e-8)
    assert [item["returncode"] for item in guards].count(1) == 2

    appends = [*(reference(path) for path in paths), *(item["report"] for item in guards)]
    fresh_paths = {item["path"] for item in appends}
    assert len(fresh_paths) == len(appends)
    assert not fresh_paths.intersection(item["path"] for item in old["supporting_json_evidence"])
    updated = dict(old, scope=[*old["scope"], SCOPE], supporting_json_evidence=[*old["supporting_json_evidence"], *appends])
    assert documents[paper].count(PAPER_ANCHOR) == 1
    assert all((paper.parent / name).is_file() for name in re.findall(r"\]\((\.\.[^ )]+)\)", PAPER_TEXT))
    changes = {
        index: json.dumps(updated, indent=2) + "\n",
        paper: documents[paper].replace(PAPER_ANCHOR, PAPER_TEXT + PAPER_ANCHOR, 1),
    }
    assert all(path.read_text() == original for path, original in documents.items())
    archive.mkdir()
    for path, original in documents.items():
        with (archive / path.name).open("xb") as stream:
            stream.write(original.encode())
    for path, revised in changes.items():
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("x") as stream:
            stream.write(revised)
        temporary.replace(path)
        assert path.read_text() == revised
    assert json.loads(index.read_text())["cases"] == cases
    result = dict(
        status="verified_published_cuda_support_reconciliation", previous=reference(parent), scope=SCOPE,
        original_ordinary_failure=reference(unmodified),
        documents=[dict(before=reference(archive / path.name), current=reference(path)) for path in documents],
        reports=[reference(path) for path in paths], supporting_evidence_added=len(appends),
        selected_reports_verified=len(cases), commitments_preserved=len(commitments),
        draft_classification_counts=old["draft_classification_counts"], original_inventory_counts=old["original_inventory_counts"],
        guards=guards, guarded_seconds=total, new_ocean_steps=0, new_ocean_products=0,
        seconds=time.monotonic() - started, producer=reference(Path(__file__)),
    )
    with destination.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
