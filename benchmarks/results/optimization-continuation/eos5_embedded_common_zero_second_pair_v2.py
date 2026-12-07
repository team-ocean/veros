"""Finish the paired-work comparison from the retained independent audits."""

from pathlib import Path
import hashlib
import json
import time

EVIDENCE = Path(__file__).resolve().parent
STEM = "eos5-embedded-common-zero-second-pair-v2"
output = EVIDENCE / f"{STEM}-cpu"
output.mkdir()
spec_path = EVIDENCE / f"{STEM}-specification.json"
started = time.perf_counter()


def ref(path):
    path = Path(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}


def check_ref(item):
    assert ref(item["path"]) == item
    return Path(item["path"])


spec = json.loads(spec_path.read_text())
assert ref(__file__) == spec["producer"]
for item in spec["sources"]:
    check_ref(item)
original = json.loads(check_ref(spec["previous_attempt"]).read_text())
reference = json.loads(check_ref(spec["baseline_pair"]).read_text())
report = dict(original, checks=list(original["checks"]))
report.pop("error")
assert original["status"] == "failed" and original["stage"] == "independent forced pair checks"
assert original["error"].endswith("NameError: name 'negative' is not defined\n")
assert original["physical_roots"] == 10 and original["momentum_stages"] == 12
assert all(item["passed"] for item in original["checks"])
assert sum(item["name"] == "the prepared step carries its exact corrected stock" for item in original["checks"]) == 2
assert reference["second_transport_funded_pair_verified"]
for name in ("owner_work", "embedded_endpoints", "momentum_output",
             "west_input", "east_input", "west_state", "east_state", "west_trace", "east_trace"):
    check_ref(original[name])
effects = {}
for expected, got in zip(reference["columns"], original["columns"], strict=True):
    assert expected["side"] == got["side"]
    change = got["audit"]["work_J"] - expected["audit"]["work_J"]
    assert abs(change) <= .01, (got["side"], change)
    effects[got["side"]] = change
    report["checks"].append(dict(name=f"original second zero-control work {got['side']}", passed=True))
assert set(effects) == {"west", "east"}
report.update(
    status="verified", stage="complete", second_transport_funded_pair_verified=True,
    second_common_prospective_pair_verified=True, native_steps=0, executed_physical_roots=0,
    mixing_work_change_J=effects, seconds=time.perf_counter()-started,
    producer=ref(__file__), specification=ref(spec_path),
    scope="Both original physical audits completed before a failed reporting lookup. "
          "The saved comparisons reproduce the earlier zero-control work at the original precision. "
          "No physical calculation was rerun. The second live state remains open.",
)
(output / "result.json").write_text(json.dumps(report, indent=2)+"\n")
print(STEM, effects)
