"""Verify ordinary history differences and the sole metadata-backend change."""

from pathlib import Path
import ast
import copy
import hashlib
import json
import time
import zipfile

import numpy as np

root = Path(__file__).resolve().parent
output = root / "geometry-history-probe-verification.json"
assert not output.exists()
started = time.perf_counter()
names = (
    "geometry-numpy-history-metadata-isolated-v2-probe/result.json",
    "geometry-numpy-history-metadata-isolated-v2-probe-guard.json",
    "geometry-numpy-history-probe-guard.json",
    "geometry-numpy-history-preparation-profile/result.json",
    "geometry-history-boundary-reconstruction.json",
    "geometry-native-step-backend-opt0-jvp-gpu/result.json",
)
cpu, guard, stopped, profile, boundary, native = [json.loads((root/name).read_text()) for name in names]


def ref(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(path=str(path), sha256=digest)


def verify(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]


assert cpu["status"] == "measured" and cpu["suffix_calls"] == 9
assert cpu["provenance"]["runtime"]["backend"] == "numpy" and cpu["provenance"]["devices"] is None
assert guard.get("status") is None and "stop_reason" not in guard
assert guard["resource_budget"]["process_memory_mib"] == stopped["resource_budget"]["process_memory_mib"] == 384
assert guard["resource_budget"]["available_reserve_mib"] == stopped["resource_budget"]["available_reserve_mib"] == 1500
assert stopped["status"] == "resource_stop" and stopped["stop_reason"] == "process_memory_limit"
assert profile["status"] == "profiled" and profile["jax_imported"]
verify(cpu["producer"])
for item in cpu["parents"]:
    verify(item)
verify(cpu["suffix"]["suffix_source"])
verify(cpu["suffix"]["original_source"])
verify(cpu["metadata_override"]["generated_source"])
with zipfile.ZipFile(cpu["provenance"]["source_snapshot"]) as archive:
    for name, digest in cpu["provenance"]["source_sha256"].items():
        assert hashlib.sha256(archive.read(name)).hexdigest() == digest, name
    original_metadata = archive.read("benchmarks/ad_demos/provenance.py")
old = ast.parse(original_metadata)
expected = copy.deepcopy(old)
changed = 0
for node in ast.walk(expected):
    if isinstance(node, ast.keyword) and node.arg == "devices":
        assert isinstance(node.value, ast.IfExp)
        node.value.test = ast.BoolOp(op=ast.And(), values=[
            ast.Compare(left=ast.Attribute(value=ast.Name(id="runtime_settings", ctx=ast.Load()), attr="backend", ctx=ast.Load()),
                        ops=[ast.Eq()], comparators=[ast.Constant(value="jax")]), node.value.test])
        changed += 1
assert changed == 1
current_metadata = Path("benchmarks/ad_demos/provenance.py")
assert ast.dump(ast.parse(current_metadata.read_text())) == ast.dump(expected)
generated = ast.parse(Path(cpu["metadata_override"]["generated_source"]["path"]).read_text())
expected_function = next(node for node in expected.body if isinstance(node, ast.FunctionDef) and node.name == "collect")
assert ast.dump(generated.body[0]) == ast.dump(expected_function)
numerical_sources = {name:digest for name,digest in cpu["provenance"]["source_sha256"].items()
                     if name not in ("benchmarks/ad_demos/provenance.py", "benchmarks/ad_demos/triage.py")}
for name, digest in numerical_sources.items():
    assert ref(name)["sha256"] == digest, name

for item in (cpu["baseline"], native["ordinary"], cpu["terminal_seed"]):
    verify(item)
with np.load(cpu["baseline"]["path"]) as a, np.load(native["ordinary"]["path"]) as b:
    checked = 0
    for name in b.files:
        if not np.issubdtype(b[name].dtype, np.floating):
            continue
        np.testing.assert_allclose(a[name], b[name], rtol=1e-10, atol=1e-9, err_msg=name)
        checked += 1
assert checked == 124
rows = []
for sample in cpu["samples"]:
    verify(sample["plus"])
    verify(sample["minus"])
    terms = []
    with np.load(sample["plus"]["path"]) as a, np.load(sample["minus"]["path"]) as b, np.load(cpu["terminal_seed"]["path"]) as seed:
        field, index = sample["field"], tuple(sample["index"])
        delta = a[field][..., 0] - b[field][..., 0]
        assert np.count_nonzero(delta) == 1
        assert np.isclose(delta[index[:3]], 2*sample["epsilon"], rtol=1e-14, atol=0)
        for name in a.files:
            if "terminal_" + name in seed.files:
                terms.append(np.sum((a[name].astype(np.longdouble)-b[name].astype(np.longdouble))*seed["terminal_"+name].astype(np.longdouble), dtype=np.longdouble))
    fd = float(np.sum(terms, dtype=np.longdouble)/(2*sample["epsilon"]))
    assert fd == sample["finite_difference"]
    assert np.isclose(fd, sample["backend_opt0_adjoint"], rtol=1e-5, atol=1e-9)
    assert not np.isclose(fd, sample["original_adjoint"], rtol=1e-5, atol=1e-9)
    reference = next(row for row in boundary["samples"] if row["field"] == field)
    assert reference["backend_opt0_history_gradient"] == sample["backend_opt0_adjoint"]
    assert reference["original_history_gradient"] == sample["original_adjoint"]
    rows.append({name:sample[name] for name in ("field", "index", "epsilon", "finite_difference", "backend_opt0_adjoint", "original_adjoint")})
assert len(rows) == 4
tests = root/"history-provenance-regressions.log"
assert "44 passed" in tests.read_text()
report = dict(status="passed", producer=ref(__file__), parents=[ref(root/name) for name in names],
              metadata_compatibility=dict(path=str(current_metadata), before_sha256=hashlib.sha256(original_metadata).hexdigest(),
                                          after_sha256=ref(current_metadata)["sha256"], only_change="Query JAX devices only when JAX is the configured backend", matches_controlled_function_ast=True),
              unchanged_numerical_source_sha256=numerical_sources, tests=ref(tests), primal_fields_verified=124,
              independent_history_comparisons=rows, ordinary_suffix_calls=9, AD_products=0,
              native_gpu_composition_accepted=False, production_numerical_remedy_adopted=False,
              scope="A separately specified NumPy thermodynamic suffix agrees with native GPU endpoint fields under the original primal criterion and supplies two-scale ordinary differences excluding the original full-state history gradients. This extends the discrepancy beyond the original geometry-control ray; it does not invalidate every historical result or accept a GPU checkpoint remedy. The sole adopted change is a metadata device-query guard, exactly matching the measured process-local control. All numerical sources remain byte-identical.",
              seconds=time.perf_counter()-started)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(dict(status=report["status"], primal_fields=checked, history_comparisons=len(rows), seconds=report["seconds"])))
