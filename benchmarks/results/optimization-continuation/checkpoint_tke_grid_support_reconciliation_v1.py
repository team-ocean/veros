"""Index the checkpoint, coupled TKE, and finite-grid findings and their limits."""

from collections import Counter
import json
import math
from pathlib import Path
import re

from published_geometry_support_reconciliation_v1 import ROOT, REPO, digest, reference, verified


PREFIX = "checkpoint-tke-grid-support-reconciliation-v1"


def load(item):
    return json.loads(verified(item["path"], item["sha256"]).read_text())


def check_findings(rows):
    exact, hdf5, split, tke, grid, grid_check = (rows[name] for name in ("exact", "hdf5", "split", "tke", "grid", "grid_check"))
    assert exact["original_field_hashes_matched"] == 137 and exact["days"] == [10, 20]
    for payload in (exact["payload"], hdf5["hdf5"]):
        assert verified(payload["path"], payload["sha256"]).stat().st_size == payload["bytes"]
    assert hdf5["failure_code"] == 0 and hdf5["hdf5_core_fields_matched_before_read"] == 27
    assert len(hdf5["anchor_mismatches_in_written_fields"] + hdf5["additional_unmarked_fields_differing_after_read"]) == 8
    assert split["matching_hybrids"] == ["restore_geometry"] and len(split["lanes"]["restore_geometry"]["day20_mismatches"]) == 0
    standard = split["lanes"]["standard_hdf5"]
    assert standard["day20_matches"] == 63 and standard["day10_matches"] == 79
    assert math.isclose(standard["normalized_observation_max_absolute"], 4.03e-12, rel_tol=0.001)
    payload = tke["payload"]
    assert verified(payload["path"], payload["sha256"]).stat().st_size == payload["bytes"]
    tke_spec = json.loads(verified("published-inverse-coupled-tke-v3-specification.json",
                                   tke["sources"]["published-inverse-coupled-tke-v3-specification.json"]).read_text())
    for name, sha256 in tke_spec["prior_attempt"].items():
        verified(name, sha256)
    assert tke["focal_suppressed"] and tke["new_ocean_steps"] == 10
    nonfocal = tke["daily"]["18"]["nonfocal"]
    assert (nonfocal["activation_losses"], nonfocal["activation_gains"], nonfocal["compared_interfaces"]) == (914, 0, 26166)
    focal = tke["daily"]["18"]["focal"]
    focal_change = abs(focal["standard_kappaH_m2_per_s"] - focal["optional_kappaH_m2_per_s"])
    assert math.isclose(nonfocal["max_absolute_kappaH_change_m2_per_s"] / focal_change, 1000, rel_tol=0.01)
    assert grid_check["verified_holdouts"] == 4 and not grid["original_fitting_admitted"]
    for key in ("audit", "candidate"):
        for holdout in grid[key]["holdouts"]:
            assert holdout["groups_excluding_any_tangent_rescaling"] == 4
            assert not holdout["quadratic"]["within_comparison_budgets"]
            assert holdout["quadratic"]["same_direction"] == (key == "candidate")
    q = grid["candidate"]["holdouts"][-1]["quadratic"]
    assert math.isclose(q["predicted_score_change"] / q["observed_score_change"], 6.2, rel_tol=0.005)


def main():
    specification = ROOT / f"{PREFIX}-specification.json"
    spec = json.loads(specification.read_text())
    assert spec["producer_sha256"] == digest(Path(__file__))
    output = ROOT / f"{PREFIX}.json"
    assert not output.exists()
    archive = ROOT / f"{PREFIX}-archives"
    assert not archive.exists()
    prior = load(spec["previous"])
    prior_documents = {item["current"]["path"]: item["current"]["sha256"] for item in prior["documents"]}
    originals = {}
    revisions = {}
    for item in spec["documents"]:
        path = verified(item["path"], item["sha256"])
        assert item["sha256"] == prior_documents[item["path"]]
        originals[path] = path.read_text()
        if "edits" in item:
            revised = originals[path]
            for old, new in item["edits"]:
                assert revised.count(old) == 1, (path, old)
                revised = revised.replace(old, new, 1)
                for link in re.findall(r"\]\((\.\.[^ )]+)\)", new):
                    assert (path.parent / link.split("#", 1)[0]).is_file(), link
            revisions[path] = revised
    index = REPO / "doc/paper/veros-experiment-evidence.json"
    original = json.loads(originals[index])
    cases = original["cases"]
    assert len(cases) == len({case["case"] for case in cases}) == 35
    for field, counts in (("draft_classification", "draft_classification_counts"), ("inventory_outcome", "original_inventory_counts")):
        assert Counter(case[field] for case in cases) == original[counts] == prior[counts]
    for case in cases:
        report = case["selected_primary_report"]
        assert report["hash_matches_preserved_inventory"]
        verified(report["path"], report["sha256"])
    ledger = (REPO / "doc/design/optimization-goal-ledger.md").read_text()
    commitments = re.findall(r"^\| ([A-Z]+\d+[ab]?) \|", ledger, re.M)
    assert len(commitments) == len(set(commitments)) == prior["commitments_preserved"] == 44

    reports = {}
    appends = []
    for item in spec["evidence"]:
        current = load(item)
        assert current["status"] == item["status"]
        for name, source in current["sources"].items():
            if isinstance(source, dict):
                verified(source["name"], source["digest"])
            else:
                verified(name, source)
        reports[item["role"]] = current
        appends.append(reference(REPO / item["path"]))
    check_findings(reports)

    guards = []
    for item in spec["guards"]:
        current = load(item)
        assert current.get("status", "guard_completed") == item["status"]
        assert current.get("returncode", 0) == item["returncode"]
        ref = reference(REPO / item["path"])
        guards.append(dict(report=ref, status=item["status"], seconds=current["resource_budget"]["seconds"]))
        appends.append(ref)
    fresh_paths = {item["path"] for item in appends}
    assert len(fresh_paths) == len(appends)
    assert not fresh_paths.intersection(item["path"] for item in original["supporting_json_evidence"])
    updated = dict(original, scope=[*original["scope"], spec["scope"]],
                   supporting_json_evidence=[*original["supporting_json_evidence"], *appends])
    revisions[index] = json.dumps(updated, indent=2) + "\n"
    assert all(path.read_text() == before for path, before in originals.items())

    archive.mkdir()
    for path in originals:
        with (archive / path.name).open("xb") as stream:
            stream.write(path.read_bytes())
    for path, revised in revisions.items():
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("x") as stream:
            stream.write(revised)
        temporary.replace(path)
        assert path.read_text() == revised
    assert json.loads(index.read_text())["cases"] == cases
    result = dict(
        status="verified_checkpoint_tke_grid_support_reconciliation", scope=spec["scope"],
        documents=[dict(before=reference(archive / path.name), current=reference(path)) for path in originals],
        supporting_evidence_added=len(appends), selected_reports_verified=len(cases), commitments_preserved=len(commitments),
        original_inventory_counts=updated["original_inventory_counts"], draft_classification_counts=updated["draft_classification_counts"],
        guards=guards, guarded_seconds=math.fsum(item["seconds"] for item in guards),
        new_ocean_steps=0, new_ocean_products=0, previous=spec["previous"],
        specification=reference(specification), producer=reference(Path(__file__)),
    )
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(result["status"], len(cases), len(appends), result["guarded_seconds"])


if __name__ == "__main__":
    main()
