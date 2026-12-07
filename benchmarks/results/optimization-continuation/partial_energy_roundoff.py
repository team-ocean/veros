"""Measure native work discrepancies before choosing a recovery-error allowance."""

from pathlib import Path
import ast
import hashlib
import json
import sys
import time
from benchmarks.ad_demos.baseline import configure
configure("cpu")
import numpy as np
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result

root = Path(__file__).parent
path = root / "partial-energy-roundoff.json"
assert not path.exists()
started = time.perf_counter()
source_path = Path("test/partial_energy_test.py")
source = source_path.read_text()
node = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)
            and node.name == "test_native_partial_energy_records_and_mixing_work")
node.decorator_list = []
node.body += ast.parse('''return dict(
    salt_drift=float(jnp.max(jnp.abs(vs.salt[...,new]-35*vs.maskT))),
    salt_iso_tendency_max=float(jnp.max(jnp.abs(vs.dsalt_iso))),
    salt_vertical_tendency_max=float(jnp.max(jnp.abs(vs.dsalt_vmix))),
    eps_recovery_scale=float(jnp.finfo(vs.temp.dtype).eps / simulation.state.settings.dt_tracer * jnp.sum(
        (jnp.abs(vs.int_drhodT[...,old]*vs.temp[...,old])+jnp.abs(vs.int_drhodS[...,old]*vs.salt[...,old]))
        *vs.area_t[...,None]*vs.dzt*vs.hfacT)*simulation.state.settings.grav/simulation.state.settings.rho_0)
)''').body
derived = ast.unparse(ast.fix_missing_locations(node))
namespace = dict(np=np)
sys.path.insert(0, str(Path("test").resolve()))
exec(compile(derived, str(source_path), "exec"), namespace)
report = dict(status="running", provenance=collect(dict(setup="partial_energy_roundoff"), source_directory=root/"sources"),
              producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              test_source_sha256=hashlib.sha256(source.encode()).hexdigest(), derived_test_source=derived, measurements=[])
original = np.testing.assert_allclose
def record(actual, expected, **kwargs):
    a, b = float(actual), float(expected)
    report["measurements"][-1]["work_comparisons"].append(dict(actual=a,expected=b,absolute_error=abs(a-b),original_tolerance=kwargs))
try:
    np.testing.assert_allclose = record
    for eos in (1, 3):
        row = dict(eos=eos,work_comparisons=[])
        report["measurements"].append(row)
        row.update(namespace[node.name](eos))
finally:
    np.testing.assert_allclose = original
report.update(status="measured",seconds=time.perf_counter()-started,
              scope="The original native test and strict thresholds are retained separately. Only its comparison reporter is replaced to collect every discrepancy; no model calculations or gates are changed. The salinity starts uniformly at 35 with no salinity forcing. epsilon times the input-energy scale estimates the resolution of recovered tracer tendencies; it is not a certified solver error bound.")
write_result(path,report)
print(json.dumps(report["measurements"]))
