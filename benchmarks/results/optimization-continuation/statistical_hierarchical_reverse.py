"""Bound the cost of four forward products using a source-matched saved orbit."""

from pathlib import Path
import hashlib
import json
import sys
import time
import traceback
import zipfile

directory = Path(__file__).parent / "statistical-hierarchical-reverse"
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
engines = []
original_solve = ImplicitResponse.solve
def solve(self, inputs):
    if self not in engines: engines.append(self)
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
    response.values(jnp.zeros(4)).block_until_ready()
    assert len(engines)==1
    engine=engines[0]
    adapter=engine.mapping.__self__
    result=next(iter(engine.cache.values()))
    initial,parameters=adapter.construct(result['state'],result['inputs'])
    from benchmarks.ad_demos.finite_response import add_cotangents
    rng=np.random.default_rng(41)
    seed=jax.tree.map(lambda leaf:jnp.asarray(.01*rng.normal(size=leaf.shape),dtype=leaf.dtype) if jnp.issubdtype(leaf.dtype,jnp.inexact)
                      else np.zeros(leaf.shape,dtype=jax.dtypes.float0),initial)
    compiled={}
    def reverse_block(carry,parameters,length,seed):
        if length not in compiled:
            def advance(c,p):
                return jax.lax.scan(lambda current,index:(adapter.prepared.step(current,parameters=p)[0],None),
                                    c,jnp.arange(length))[0]
            compiled[length]=jax.jit(lambda c,p,s:jax.vjp(advance,c,p)[1](s))
        return compiled[length](carry,parameters,seed)
    def blocked(carry,parameters,length,seed):
        assert length%24==0 and length//24+3<=adapter.ram_checkpoints
        starts=[]
        for index in range(length//24):
            starts.append(carry)
            carry=adapter.advance(carry,parameters,24)
        total=jax.tree.map(jnp.zeros_like,parameters)
        for carry in reversed(starts):
            inner=[]
            for index in range(3):
                inner.append(carry)
                carry=adapter.advance(carry,parameters,8)
            for carry in reversed(inner):
                seed,gradient=reverse_block(carry,parameters,8,seed)
                total=add_cotangents(total,gradient)
        return seed,total
    def compare(left,right):
        errors=[]
        for actual,expected in zip(jax.tree.leaves(left),jax.tree.leaves(right)):
            if actual.dtype==jax.dtypes.float0:continue
            actual,expected=np.asarray(actual),np.asarray(expected)
            if actual.size:
                error=float(np.max(abs(actual-expected))/max(1,float(np.max(abs(expected)))))
                errors.append(error)
                np.testing.assert_allclose(actual,expected,rtol=1e-9,atol=1e-10)
        return max(errors)
    report['scope']='Pilot of hierarchical checkpoints with outer spacing 24 and shared eight-step compiled reverse blocks, using a reproducible random full-carry seed. Physical sources, initial orbit, and per-step map match the parent. Carry and parameter cotangents are checked against the existing binomial checkpoint reverse. A timing pilot does not establish general production support.'
    report['reverse_checks']=[]
    for length in (24,adapter.period_steps):
        row=dict(length=length,ram_checkpoints=adapter.ram_checkpoints)
        report['reverse_checks'].append(row)
        save()
        begin=time.perf_counter()
        reference=adapter.reverse_segment(initial,parameters,length,seed)
        jax.block_until_ready(reference)
        row['existing_reverse_seconds']=time.perf_counter()-begin
        save()
        begin=time.perf_counter()
        actual=blocked(initial,parameters,length,seed)
        jax.block_until_ready(actual)
        row['blocked_reverse_seconds']=time.perf_counter()-begin
        row['maximum_cotangent_scaled_error']=compare(actual,reference)
        row['peak_stored_carries']=length//24+3
        save()
        begin=time.perf_counter()
        repeated=blocked(initial,parameters,length,seed)
        jax.block_until_ready(repeated)
        row['repeated_blocked_seconds']=time.perf_counter()-begin
        row['repeat_scaled_error']=compare(repeated,reference)
        save()
    report['status']='passed'
except Exception as error:
    report.update(status='error',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
save()
