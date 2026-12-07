"""Bound the cost of four forward products using a source-matched saved orbit."""

from pathlib import Path
import hashlib
import json
import sys
import time
import traceback
import zipfile

directory = Path(__file__).parent / "statistical-forward-gradient"
directory.mkdir(exist_ok=True)
frozen = Path(__file__).parent / "statistics-perturbation-resume"
manifest = json.loads((frozen / "physics-manifest.json").read_text())
parent = Path(manifest["parent_report"]["path"])
assert hashlib.sha256(parent.read_bytes()).hexdigest() == manifest["parent_report"]["sha256"]
prior = json.loads(parent.read_text())
physics = (frozen / "physics").resolve()
for name, digest in {**manifest["physics_source_sha256"], **manifest["native_extensions"]}.items():
    assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest
sys.path.insert(0, str(physics))
from benchmarks.ad_demos.baseline import configure
configure("cpu")
import jax
import jax.numpy as jnp
import numpy as np
from veros.adjustment import ImplicitResponse
from benchmarks.ad_demos.research import ResearchOcean, Response, CASES, control_indices
from benchmarks.ad_demos.provenance import collect, ROOT
from benchmarks.ad_demos.__main__ import write_result

config = prior["config"]
provenance = collect(config)
assert provenance["versions"] == prior["provenance"]["versions"]
assert provenance["runtime"] == prior["provenance"]["runtime"]
contents = {name: (physics / name if name.startswith("veros/") else ROOT / name).read_bytes()
            for name in provenance["source_sha256"]}
sources = {name: hashlib.sha256(raw).hexdigest() for name, raw in contents.items()}
model = lambda data: {name: digest for name, digest in data.items() if name.startswith("veros/") or name in
                     ("benchmarks/ad_demos/research_ocean.py", "benchmarks/ad_demos/adjusted_basin.py",
                      "benchmarks/ad_demos/responses.py")}
assert model(sources) == model(prior["provenance"]["source_sha256"])
archive = directory / "sources.zip"
assert not archive.exists()
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as target:
    for name, raw in sorted(contents.items()):
        target.writestr(name, raw)
provenance.update(source_sha256=sources, source_snapshot=str(archive))
started = time.perf_counter()
report = dict(status="running", provenance=provenance, parent_report=manifest["parent_report"],
              probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              config=config, root_reuses=[], products=[], new_root_solves=0)
path = directory / "result.json"
assert not path.exists()
def save():
    report["seconds"] = time.perf_counter() - started
    write_result(path, report)
save()
candidates = []
for reference in prior["root_snapshots"].values():
    snapshot = Path(reference["path"])
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == reference["sha256"]
    with np.load(snapshot) as data:
        candidates.append(({name: data[name] for name in data.files}, reference))
original_solve = ImplicitResponse.solve
def solve(self, inputs):
    inputs = np.asarray(inputs)
    key = hashlib.sha256(inputs.tobytes()).digest()
    if key not in self.cache:
        initial = np.asarray(self.initial(inputs))
        old, reference = next((old, ref) for old, ref in candidates
                              if np.array_equal(inputs, old["inputs"])
                              and np.array_equal(initial, old["initial_state"]))
        residual = self.norm(old["state"] - np.asarray(self.mapping(old["state"], inputs)))
        assert residual < self.tolerance * .1
        observations = np.asarray(self.observe(old["state"], inputs))
        np.testing.assert_allclose(observations, old["observations"], rtol=1e-11, atol=1e-11)
        self.cache[key] = dict(reference["metadata"], **old, residual=residual, converged=True)
        report["root_reuses"].append(dict(snapshot=reference, current_residual=residual))
        save()
    return original_solve(self, inputs)
ImplicitResponse.solve = solve
try:
    case = CASES["perturbation_statistics"]
    ocean = ResearchOcean(config, case)
    assert dict(ocean.sim.state.settings.items()) == prior["metrics"]["model_settings"]
    response = Response(ocean, control_indices(case), config)
    response.thresholds = jnp.asarray(prior["metrics"]["climate_event_thresholds"])
    objective = lambda z: response.values(z)[2, ocean.heat_index]
    point = jnp.zeros(4)
    expected = [row["detail"] for row in prior["checks"] if row["name"] == "finite statistical gradient"][-1]
    report["expected_vjp_gradient"] = expected
    for index, direction in enumerate(jnp.eye(4)):
        begin = time.perf_counter()
        value, tangent = jax.jvp(objective, (point,), (direction,))
        report["products"].append(dict(index=index, value=float(value), tangent=float(tangent),
                                        seconds=time.perf_counter() - begin))
        save()
    gradient = [row["tangent"] for row in report["products"]]
    np.testing.assert_allclose(gradient, expected, rtol=1e-7, atol=1e-12)
    report.update(status="passed", gradient=gradient, gradient_matches_parent_vjp=True,
                  scope="Four coordinate JVPs compared with the independent parent VJP at the same baseline, sources, thresholds, and verified saved orbit. First product includes compilation. No forward climate samples or new root solves.")
except Exception as error:
    report.update(status="error", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
save()
