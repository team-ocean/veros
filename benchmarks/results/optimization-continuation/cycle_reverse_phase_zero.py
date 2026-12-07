"""Bound the cost of four forward products using a source-matched saved orbit."""

from pathlib import Path
import hashlib
import json
import sys
import time
import traceback
import zipfile

directory = Path(__file__).parent / "cycle-reverse-phase-zero"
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
import ast
import importlib.util
import veros
live_module=Path('veros/ocean_response.py').resolve()
class PhysicalProgram(ast.NodeTransformer):
    def visit_ClassDef(self,node):
        if node.name!='OceanMap':return self.generic_visit(node)
        node.body=[item for item in node.body if not isinstance(item,ast.FunctionDef)
                   or item.name not in ('reverse_segment','_hierarchical_reverse')]
        return self.generic_visit(node)
    def visit_Assign(self,node):
        if any(isinstance(target,ast.Attribute) and isinstance(target.value,ast.Name)
               and target.value.id=='self' and target.attr in ('reverse_block','checkpoint_statistics')
               for target in node.targets):return None
        return self.generic_visit(node)
old_ast=PhysicalProgram().visit(ast.parse((physics/'veros/ocean_response.py').read_text()))
new_ast=PhysicalProgram().visit(ast.parse(live_module.read_text()))
assert ast.dump(old_ast,include_attributes=False)==ast.dump(new_ast,include_attributes=False)
spec=importlib.util.spec_from_file_location('veros.ocean_response',live_module)
module=importlib.util.module_from_spec(spec)
sys.modules['veros.ocean_response']=module
spec.loader.exec_module(module)
setattr(veros,'ocean_response',module)
from veros.adjustment import ImplicitResponse
from benchmarks.ad_demos.research import ResearchOcean, Response, CASES, control_indices
from benchmarks.ad_demos.provenance import collect, ROOT
from benchmarks.ad_demos.__main__ import write_result

config = prior["config"]
provenance = collect(config)
assert provenance["versions"] == prior["provenance"]["versions"]
assert provenance["runtime"] == prior["provenance"]["runtime"]
contents = {name: (live_module if name=="veros/ocean_response.py" else physics / name if name.startswith("veros/") else ROOT / name).read_bytes()
            for name in provenance["source_sha256"]}
sources = {name: hashlib.sha256(raw).hexdigest() for name, raw in contents.items()}
model = lambda data: {name: digest for name, digest in data.items() if name.startswith("veros/") or name in
                     ("benchmarks/ad_demos/research_ocean.py", "benchmarks/ad_demos/adjusted_basin.py",
                      "benchmarks/ad_demos/responses.py")}
assert {name:digest for name,digest in model(sources).items() if name!="veros/ocean_response.py"} == {name:digest for name,digest in model(prior["provenance"]["source_sha256"]).items() if name!="veros/ocean_response.py"}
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
engines=[]
original_solve = ImplicitResponse.solve
def solve(self, inputs):
    if self not in engines:engines.append(self)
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
    case=CASES['perturbation_statistics']
    ocean=ResearchOcean(config,case)
    assert dict(ocean.sim.state.settings.items())==prior['metrics']['model_settings']
    response=Response(ocean,control_indices(case),config)
    response.thresholds=jnp.asarray(prior['metrics']['climate_event_thresholds'])
    point=jnp.zeros(4)
    baseline=response.values(point)
    heat=baseline[0,ocean.heat_index]
    objectives=[('heat',lambda z:-(response.values(z)[0,ocean.heat_index]-heat)),
                ('event',lambda z:response.values(z)[2,ocean.heat_index])]
    expected=[row['detail'] for row in prior['checks'] if row['name']=='finite statistical gradient']
    assert len(expected)==2 and len(engines)==1
    adapter=engines[0].mapping.__self__
    assert type(adapter).__module__=='veros.ocean_response' and adapter.reverse_block is None
    report.update(physical_primal_program_matches_parent=True,derivatives=[],
                  scope='End-to-end event gradient with the final production hierarchical and zero-length identity pullbacks, on frozen parent physical kernels. The binomial driver is replaced by a rejection guard so a zero segment cannot silently evaluate an unused step. All non-AD OceanMap code is AST-identical to the parent. The saved orbit is revalidated; gradients are compared with the independently measured parent VJPs and current JVPs. This is a numerical component audit, not a complete statistical case or a new branch-stability certification.')
    save()
    direction=jnp.arange(1,5,dtype=point.dtype)/jnp.sqrt(30.)
    def unused(*args,**kwargs):
        raise AssertionError('The declared CPU segments must use hierarchical or identity pullbacks')
    adapter.driver.value_and_grad=unused
    for (name,objective),reference in zip(objectives,expected):
        if name!='event':continue
        begin=time.perf_counter()
        value,gradient=jax.value_and_grad(objective)(point)
        elapsed=time.perf_counter()-begin
        np.testing.assert_allclose(gradient,reference,rtol=1e-7,atol=1e-12)
        _,product=jax.jvp(objective,(point,),(direction,))
        np.testing.assert_allclose(product,jnp.vdot(gradient,direction),rtol=1e-7,atol=1e-12)
        statistics=dict(adapter.checkpoint_statistics)
        assert statistics['hierarchical_evaluations']>0
        assert statistics['peak_ram_checkpoints']<=adapter.ram_checkpoints==64
        report['derivatives'].append(dict(name=name,value=float(value),gradient=np.asarray(gradient).tolist(),
                                          parent_gradient=reference,directional_product=float(product),
                                          reverse_seconds=elapsed,checkpoint=statistics,
                                          linear_solve=engines[0].last_linear_solve))
        save()
    report['status']='passed'
except Exception as error:
    report.update(status='error',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
save()
