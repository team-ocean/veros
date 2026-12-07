"""Reconcile the published geometry evidence without changing the historical cases."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
PREFIX = "published-geometry-support-reconciliation-v1"
ARCHIVE = ROOT / (PREFIX + "-archives")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reference(path):
    return dict(path=str(path.relative_to(REPO)), sha256=digest(path))


def verified(name, expected):
    path = REPO / name
    if not path.is_file() and not Path(name).is_absolute():
        path = ROOT / name
    assert digest(path) == expected, path
    return path


def validate_reports(spec):
    checked, appends = {}, []
    for item in spec["evidence"]:
        path = verified(item["path"], item["sha256"])
        report = json.loads(path.read_text())
        assert report["status"] == item["status"], path
        checked[path.stem] = report
        appends.append(reference(path))
        for name, value in report.get("sources", {}).items():
            verified(name, value)
        for name in ("parent", "source_frame"):
            if name in report:
                linked = report[name]
                verified(linked["path"], linked["sha256"])
    one_step, ordinary = (checked[name] for name in ("published-directional-v1-decision", "published-inverse-ordinary-v1-decision"))
    assert one_step["public_head"] == ordinary["public_head"] == spec["published_head"]
    assert one_step["bitwise_fields"] == 137 and all(row["passes"] for row in one_step["radius_comparisons"])
    assert ordinary["neutral_policy"] == "nonstable" and ordinary["native_product_calls"] == 0
    lo, hi = ordinary["conservative_derivative_interval"]
    assert lo > hi
    optional = checked["published-inverse-optional-column-v1-decision"]
    assert optional["all_optional_bounded_focal_below_activation"]
    assert all(row["bounded"]["optional_final_negative_levels"] == 7 for row in optional["paths"].values())
    return appends


def main(archive_only):
    specification = ROOT / (PREFIX + "-specification.json")
    spec = json.loads(specification.read_text())
    assert digest(Path(__file__)) == spec["producer_sha256"]
    destination = ROOT / (PREFIX + ".json")
    assert not destination.exists()
    if archive_only:
        originals = [verified(item["path"], item["sha256"]) for item in spec["documents"]]
        ARCHIVE.mkdir()
        for original in originals:
            with (ARCHIVE / original.name).open("xb") as copy:
                copy.write(original.read_bytes())
        return

    documents = {}
    for item in spec["documents"]:
        current = REPO / item["path"]
        snapshot = ARCHIVE / current.name
        assert digest(snapshot) == item["sha256"]
        documents[current.name] = (current, snapshot)
    index_path, historical_index = documents["veros-experiment-evidence.json"]
    assert index_path.read_bytes() == historical_index.read_bytes()
    old_index = json.loads(historical_index.read_text())
    cases = old_index["cases"]
    assert len(cases) == len({case["case"] for case in cases}) == 35
    assert Counter(case["draft_classification"] for case in cases) == old_index["draft_classification_counts"]
    selected = next(case for case in cases if case["case"] == "geometry_trajectory")
    assert selected["draft_classification"] == "verification_unresolved" and selected["inventory_outcome"] == "unverified_configuration"
    for case in cases:
        primary = case["selected_primary_report"]
        assert primary["hash_matches_preserved_inventory"]
        verified(primary["path"], primary["sha256"])
    ledger = (REPO / "doc/design/optimization-goal-ledger.md").read_text()
    commitments = re.findall(r"^\| ([A-Z]+\d+[ab]?) \|", ledger, re.M)
    assert len(commitments) == len(set(commitments)) == 44

    appends = validate_reports(spec)
    guards, seen = [], set()
    for item in spec["guards"]:
        path = verified(item["path"], item["sha256"])
        assert path not in seen
        seen.add(path)
        value = json.loads(path.read_text())
        status = value.get("status", "guard_completed")
        assert status == item["status"]
        if status == "resource_stop":
            assert value["stop_reason"] == "timeout"
        else:
            assert value.get("returncode", 0) == 0
        guards.append(dict(report=reference(path), status=status, seconds=value["resource_budget"]["seconds"]))
        appends.append(reference(path))
    for basename in ("veros-experiments.md", "MATRIX.md"):
        current, snapshot = documents[basename]
        added = spec["added_sections"][basename]
        rendered = current.read_text()
        assert rendered.count(added) == 1
        assert rendered.replace(added, "", 1) == snapshot.read_text()
        for link in re.findall(r"\]\((\.\.[^ )]+)\)", added):
            assert (current.parent / link.split("#", 1)[0]).is_file(), link
    old_ref = {item["path"] for item in old_index["supporting_json_evidence"]}
    assert not old_ref.intersection(item["path"] for item in appends)
    updated = dict(old_index, scope=[*old_index["scope"], spec["scope"]],
                   supporting_json_evidence=[*old_index["supporting_json_evidence"], *appends])
    assert updated["cases"] == old_index["cases"] and updated["snapshot_date"] == old_index["snapshot_date"]
    temp = index_path.with_suffix(".json.tmp")
    with temp.open("x") as stream:
        stream.write(json.dumps(updated, indent=2) + "\n")
    temp.replace(index_path)
    assert json.loads(index_path.read_text()) == updated
    result = dict(status="verified_published_geometry_support_reconciliation", scope=spec["scope"],
                  documents=[dict(before=reference(snapshot), current=reference(current)) for current, snapshot in documents.values()],
                  supporting_evidence_added=len(appends), selected_reports_verified=len(cases), commitments_preserved=len(commitments),
                  original_inventory_counts=updated["original_inventory_counts"],
                  draft_classification_counts=updated["draft_classification_counts"], guards=guards,
                  guarded_seconds=math.fsum(item["seconds"] for item in guards), new_ocean_steps=0, new_ocean_products=0,
                  specification=reference(specification), producer=reference(Path(__file__)))
    with destination.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(result["status"], len(cases), len(appends), result["guarded_seconds"])


if __name__ == "__main__":
    main(sys.argv[1:] == ["--archive"])
