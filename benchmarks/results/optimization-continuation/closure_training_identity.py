"""Compare retained closure training arrays before planning additional fits."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np

root = Path(__file__).parent
output = root / "closure-training-identity.json"
assert not output.exists()
started = time.perf_counter()
def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
reports = {}
arrays = {}
for name, relative in (
    ("trajectory", "closure-trajectory-aligned-refined/result.json"),
    ("seasonal", "closure-seasonal-aligned-current/result.json"),
    ("statistics_shifted", "statistics-closure/result.json"),
):
    path = root / relative
    case = json.loads(path.read_text())
    metadata = case["metrics"]["refined_reference"]
    dataset = Path(metadata["dataset"])
    assert reference(dataset)["sha256"] == metadata["sha256"]
    reports[name] = dict(case=reference(path), dataset=reference(dataset), config=case["config"])
    with np.load(dataset) as data:
        arrays[name] = {key: data[key] for key in data.files}
comparisons = {}
for name in ("seasonal", "statistics_shifted"):
    common = sorted(arrays["trajectory"].keys() & arrays[name].keys())
    comparisons[name] = dict(
        identical_key_set=arrays["trajectory"].keys() == arrays[name].keys(),
        arrays={key: dict(shape=list(arrays[name][key].shape), identical=bool(np.array_equal(arrays["trajectory"][key], arrays[name][key])), maximum_absolute_difference=float(np.max(abs(arrays["trajectory"][key] - arrays[name][key])))) for key in common},
    )
report = dict(status="measured", producer=reference(Path(__file__)), sources=reports, comparisons=comparisons,
    new_ocean_operator_calls=0, new_fits=0, seconds=time.perf_counter() - started,
    scope="Array identity on retained datasets only. Identical training arrays permit reuse of fit investigations, not response-specific circulation targets or current-source acceptance. The statistical dataset still has its recorded shifted physical-domain scope.")
output.write_text(json.dumps(report, indent=2) + "\n")
print({name: [key for key, row in comparison["arrays"].items() if not row["identical"]] for name, comparison in comparisons.items()})
