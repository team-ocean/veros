"""One-sided physical products at the native absolute-root zero-bank boundary."""
import ast
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import zipfile

os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
os.environ['JAX_PLATFORMS'] = 'cpu'
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.provenance import collect
from native_finite_energy_policy_v1 import simulation
from native_midpoint_production_policy_v3 import install

B = Path(__file__).resolve().parent
REPO = B.parents[2]
SP = B/'native-midpoint-boundary-products-v1-specification.json'
SPEC = json.loads(SP.read_text())
OUT = B/'native-midpoint-boundary-products-v1-cpu'
OUT.mkdir(exist_ok=False)
START = time.perf_counter()
report = dict(status='running',stage='admission',evaluations=0,AD_calls=0,FD=[],snapshot_bytes=0,timing=dict(snapshot_seconds=0.))


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path']) == item,item['path']
    return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as data:
        return {n:data[n] for n in data.files}


def functions(item,names,scope):
    path = checked(item)
    nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)


def arrays(name,**values):
    path = OUT/(name+'.npz')
    assert not path.exists()
    np.savez_compressed(path,**{k:np.asarray(v) for k,v in values.items()})
    return ref(path)


def save():
    report['seconds'] = time.perf_counter()-START
    (OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')


report.update(producer=ref(__file__),specification=ref(SP))
save()
try:
    proof = json.loads(checked(SPEC['boundary_verification']).read_text())
    assert proof['status'] == 'verified'
    parent = json.loads(checked(proof['parent']).read_text())
    zero = next(c for c in parent['cases'] if c['policy_version'] == 3 and c['energy_scale'] == 0)
    for item in SPEC['native_sources']:checked(item)
    for name in ('policy','primitive','simulation_helper'):checked(SPEC[name])
    functions(SPEC['carry_helper'],{'snapshot'},globals())
    report['policy'] = {k:v for k,v in install().items() if not callable(v)}
    assert report['policy']['helper'] == SPEC['policy']
    model = simulation(dt_seconds=SPEC['dt_seconds'],energy_multiplier=SPEC['energy_multiplier'],shear_amplitude=SPEC['shear_amplitude'],prandtl=1.)
    prepared = model.prepare_integrator(record_diagnostics=(),checkpoint=True)
    initial = prepared.pack(model.state)
    report['settings'] = dict(model.state.settings.items())
    assert report['settings'] == zero['settings']
    report['provenance'] = collect(dict(setup='native_midpoint_boundary_products_v1',device='cpu'),source_directory=OUT/'sources')
    for k in ('runtime','versions','native_extensions','cpu_affinity'):assert report['provenance'][k] == zero['provenance'][k],k
    for name,digest in zero['provenance']['source_sha256'].items():assert ref(REPO/name)['sha256'] == digest,name
    energy = initial.variables.tke[2:4,2:4,:,initial.variables.tau]
    incoming_n = initial.variables.Nsqr[2:4,2:4,:,initial.variables.tau]
    coefficient_scale = model.state.settings.c_k*jnp.sqrt(2/incoming_n)*energy
    report['normalization'] = arrays('fixed-normalization',energy=energy,coefficient=coefficient_scale)

    def controlled(z):
        return prepared.replace_variables(initial,tke=initial.variables.tke*z[0])

    def features(endpoint):
        vs = endpoint.variables
        region = (slice(2,4),slice(2,4))
        sl = (*region,slice(None),vs.tau)
        return jnp.concatenate((vs.temp[sl].ravel(),(vs.salt[sl]-35).ravel(),(vs.tke[sl]/1e-6).ravel(),
            (vs.kappaH[region][...,:-1]/coefficient_scale[...,:-1]).ravel(),vs.u[sl].ravel(),vs.v[sl].ravel(),
            (SPEC['dt_seconds']*vs.K_diss_v[region]/energy).ravel(),
            (SPEC['dt_seconds']*vs.P_diss_v[region]/energy).ravel(),
            (SPEC['dt_seconds']*vs.tke_diss[region]/energy).ravel()))

    def response(z):
        endpoint,_ = prepared.step(controlled(z))
        return features(endpoint)

    point = jnp.zeros(1)
    start = controlled(point)
    endpoint,_ = prepared.step(start)
    jax.block_until_ready(endpoint)
    prepared.check_status(endpoint)
    report['evaluations'] += 1
    before,schema = snapshot(OUT/'initial.npz',start)
    after,actual_schema = snapshot(OUT/'endpoint.npz',endpoint)
    assert schema == actual_schema
    for original,current in ((zero['initial'],before),(zero['endpoint'],after)):
        a,b = read(original),read(current)
        assert a.keys() == b.keys() and all(np.array_equal(a[n],b[n]) for n in a),'exact145field boundary replay'
    baseline = np.asarray(features(endpoint))
    assert baseline.size == 140 and np.isfinite(baseline).all()
    report.update(initial=before,endpoint=after)
    report['stage'] = 'JVP'
    primal,tangent = jax.jvp(response,(point,),(jnp.ones(1),))
    primal,tangent = np.asarray(primal),np.asarray(tangent)
    report['evaluations'] += 1
    report['AD_calls'] += 1
    assert np.isfinite(tangent).all() and np.allclose(primal,baseline,rtol=1e-10,atol=1e-9)
    seed = np.cos(np.arange(140)+.5)
    seed /= np.linalg.norm(seed)
    report['stage'] = 'VJP'
    reverse_primal,pullback = jax.vjp(response,point)
    gradient = np.asarray(pullback(jnp.asarray(seed))[0])
    report['evaluations'] += 1
    report['AD_calls'] += 1
    assert np.isfinite(gradient).all() and np.allclose(gradient,seed@tangent,rtol=1e-5,atol=1e-9)
    assert np.allclose(np.asarray(reverse_primal),baseline,rtol=1e-10,atol=1e-9)
    report['products'] = arrays('products',baseline=baseline,tangent=tangent,seed=seed,gradient=gradient)
    for epsilon in SPEC['one_sided_scales']:
        report['stage'] = f'FD-{epsilon}'
        start = controlled(jnp.asarray([epsilon]))
        endpoint,_ = prepared.step(start)
        jax.block_until_ready(endpoint)
        prepared.check_status(endpoint)
        report['evaluations'] += 1
        before,actual_schema = snapshot(OUT/f'FD-{epsilon}-input.npz',start)
        after,actual_schema = snapshot(OUT/f'FD-{epsilon}-endpoint.npz',endpoint)
        values = np.asarray(features(endpoint))
        assert np.isfinite(values).all()
        fd = (values-baseline)/epsilon
        groups = [(0,16),(16,32),(32,48),(48,60),(60,76),(76,92),(92,108),(108,124),(124,140)]
        errors = [float(np.linalg.norm(fd[a:b]-tangent[a:b])) for a,b in groups]
        norms = [float(np.linalg.norm(tangent[a:b])) for a,b in groups]
        passes = [e<=1e-8+.002*n for e,n in zip(errors,norms)]
        report['FD'].append(dict(epsilon=epsilon,initial=before,endpoint=after,features=arrays(f'FD-{epsilon}',values=values),errors=errors,norms=norms,groups_pass=passes))
        assert all(passes),'original numeric group budget for separately specified one-sided boundary family'
    assert report['evaluations'] == 5 and report['AD_calls'] == 2
    report.update(status='measured',stage='complete',decision='One-sided native physical zero-bank products and ordinary differences measured at original numerical budgets. Independent analytic-limit and physical endpoint checks are required; no full-carry boundary differentiability follows.')
except Exception as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:
    save()
print(json.dumps({k:report.get(k) for k in ('status','stage','evaluations','AD_calls','seconds','error')}),flush=True)
