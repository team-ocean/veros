"""Verify the complete aligned statistical closure case without new ocean runs."""

from pathlib import Path
import copy
import hashlib
import json
import tempfile
import time

from benchmarks.ad_demos.statistical_case_evidence import verify_aligned_closure

root = Path(__file__).resolve().parent
output = root / "statistical-aligned-closure-verification.json"
assert not output.exists()
parent = root / "closure-statistics-aligned-case-current/result.json"
original = json.loads(parent.read_text())
started = time.perf_counter()
verified = verify_aligned_closure(root.parent, str(parent))
assert verified["valid"], verified.get("reason")
source = Path("benchmarks/ad_demos/statistical_case_evidence.py")
helper = root / "statistical-aligned-closure-verification-helper.py"
assert not helper.exists()
helper.write_bytes(source.read_bytes())
report = dict(
    status="running",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    helper=dict(path=str(helper.resolve()), sha256=hashlib.sha256(helper.read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    verification=verified,
    mutations=[],
    new_ocean_evaluations=0,
    scope="Complete original forty-one-check corrected statistical closure program. Recompute "
    "native/scientific gates and both derivative-confidence checks from the retained twenty coarse "
    "climates; preserve circulation-transfer failure. No new fit, spectrum or ocean integration.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    output.write_text(json.dumps(report, indent=2) + "\n")


save()
with tempfile.TemporaryDirectory(prefix="statistical-closure-proof-", dir=root) as temporary:
    scratch = Path(temporary)

    def reject(name, mutate):
        damaged = copy.deepcopy(original)
        mutate(damaged)
        path = scratch / (name + ".json")
        path.write_text(json.dumps(damaged))
        result = verify_aligned_closure(root.parent, str(path))
        assert not result["valid"], name
        report["mutations"].append(dict(name=name, rejected=True, reason=result.get("reason")))
        save()

    reject("incomplete", lambda d: d.update(completed_case=False))
    reject("missing_check", lambda d: d["checks"].pop())
    reject("changed_configuration", lambda d: d["config"].update(physics="default"))
    reject("changed_window", lambda d: d["metrics"].update(steps=1))
    reject("broken_fine_parent", lambda d: d["parent"].update(sha256="0" * 64))
    reject("unresolved_fit", lambda d: d["metrics"]["closure_optimizer"].update(converged=False))
    reject("loose_fit_tolerance", lambda d: d["metrics"]["closure_optimizer"].update(gradient_tolerance=1e-3))
    reject("wrong_fit_gradient", lambda d: d["metrics"]["closure_optimizer"].update(gradient_norm=1e-3))
    reject("missing_fine_reuse", lambda d: d["fine_reference_reuses"].clear())
    reject("changed_fine_threshold", lambda d: d["fine_reference_reuses"][0]["thresholds"].__setitem__(0, -100))
    reject("changed_circulation_target", lambda d: d["metrics"]["closure_rollout"]["reference"][0].__setitem__(0, -100))

    def false_transfer_pass(d):
        next(item for item in d["checks"] if item["name"] == "tendency-trained closure transfers to circulation")["passed"] = True
        d["status"] = "passed"

    reject("false_transfer_pass", false_transfer_pass)
    reject("changed_climate_observation", lambda d: d["forward_evaluations"][0]["statistics"][0].__setitem__(0, 10000))
    reject("missing_climate", lambda d: d["forward_evaluations"].pop())
    reject("unfinished_climate", lambda d: d["forward_evaluations"][0].update(status="running"))
    reject("changed_derivative_control", lambda d: d["forward_evaluations"][4]["controls"].__setitem__(0, 0))
    reject("changed_derivative_seed", lambda d: d["forward_evaluations"][4].update(seed=100))
    reject("short_burnin", lambda d: d["forward_evaluations"][4].update(burnin_steps=1))
    reject("short_windows", lambda d: d["forward_evaluations"][4].update(n_windows=4))
    reject("unresolved_fitted_branch", lambda d: d["metrics"]["adjusted_state_audits"][1].update(stability_residual=1e-3))
    reject("changed_product_tolerance", lambda d: d["checks"][13]["detail"].update(atol=1))

    def wrong_training_derivative(d):
        audit = d["metrics"]["gradient_audits"][0]
        for item in audit["samples"]:
            item.update(plus=audit["value"] + item["epsilon"], minus=audit["value"] - item["epsilon"])

    reject("wrong_tendency_derivative", wrong_training_derivative)

    def unresolved_taylor(d):
        audit = d["metrics"]["gradient_audits"][0]
        for item in audit["samples"]:
            epsilon = item["epsilon"]
            item.update(plus=audit["value"] + epsilon * audit["derivative"] + epsilon**1.1, minus=audit["value"] - epsilon * audit["derivative"] + epsilon**1.1)

    reject("unresolved_tendency_taylor", unresolved_taylor)

    def false_training_target(d):
        history = d["metrics"]["tendency_training_history"]
        history[-1] = d["metrics"]["gradient_audits"][0]["value"]
        next(item for item in d["checks"] if item["name"] == "reference-tendency fit reduced by 90%")["detail"] = history

    reject("false_training_target", false_training_target)

    def bad_budget(d):
        next(item for item in d["checks"] if item["name"] == "prescribed heat mean budget")["detail"]["actual"] = 1

    reject("failed_native_budget", bad_budget)
    reject("unresolved_saved_root", lambda d: next(iter(d["root_snapshots"].values()))["metadata"].update(residual=1))
    reject("broken_saved_root", lambda d: next(iter(d["root_snapshots"].values()))["snapshot"].update(sha256="0" * 64))
report["status"] = "passed"
save()
print(dict(status=report["status"], damaged_copies=len(report["mutations"]), seconds=report["seconds"]))
