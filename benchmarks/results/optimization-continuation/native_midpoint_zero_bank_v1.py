"""Native zero-bank discriminator and absolute-coefficient root preflight."""
import ast
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import zipfile

os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
os.environ['JAX_PLATFORMS'] = 'cpu'
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import numpy as np
from scipy.linalg import expm
from benchmarks.ad_demos.provenance import collect
from native_finite_energy_policy_v1 import simulation
from native_midpoint_production_policy_v2 import install as install_v2
from native_midpoint_production_policy_v3 import install as install_v3

B = Path(__file__).resolve().parent
REPO = B.parents[2]
SP = B/'native-midpoint-zero-bank-v1-specification.json'
SPEC = json.loads(SP.read_text())
OUT = B/'native-midpoint-zero-bank-v1-cpu'
OUT.mkdir(exist_ok=False)
START = time.perf_counter()
LD = np.longdouble
report = dict(status='running',stage='admission',cases=[],native_steps=0,AD_calls=0,
              snapshot_bytes=0,timing=dict(snapshot_seconds=0.),checks=0)


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path']) == item,item['path']
    return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as data:
        return {n:data[n] for n in data.files}


def check(condition,name):
    report['checks'] += 1
    assert bool(condition),name


def functions(item,names,scope):
    path = checked(item)
    nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)


def save():
    report['seconds'] = time.perf_counter()-START
    (OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')


report.update(producer=ref(__file__),specification=ref(SP))
save()
try:
    baseline = json.loads(checked(SPEC['baseline']).read_text())
    baseline_primary = json.loads(checked(baseline['specification']).read_text())
    baseline_proof = json.loads(checked(SPEC['baseline_verification']).read_text())
    assert baseline_proof['status'] == 'verified'
    for key in ('policy_v2','policy_v3','primitive','simulation_helper'):checked(SPEC[key])
    for item in SPEC['native_sources']:checked(item)
    original = read(baseline['initial'])
    functions(SPEC['carry_helper'],{'snapshot'},globals())
    physical = dict(np=np,LD=LD,check=check,checked=checked,expm=expm,ast=ast)
    functions(SPEC['physical_helper'],{'column_oracle','audit_native'},physical)
    column = physical['column_oracle'](SPEC['column_audit'])
    proof = json.loads(checked(SPEC['solver_verification']).read_text())
    solver = dict(np=np,LD=LD)
    functions(proof['producer'],{'matrix','solve','shear_source'},solver)
    constants = {}
    eos = next(i for i in SPEC['native_sources'] if i['path'].endswith('/density/linear_eq.py'))
    for node in ast.parse(checked(eos).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            constants[node.targets[0].id] = eval(compile(ast.Expression(node.value),eos['path'],'eval'),{},constants)
    for version,installer in ((2,install_v2),(3,install_v3)):
        policy = {k:v for k,v in installer().items() if not callable(v)}
        assert policy['helper'] == SPEC[f'policy_v{version}']
        model = simulation(dt_seconds=SPEC['dt_seconds'],energy_multiplier=SPEC['energy_multiplier'],
                           shear_amplitude=SPEC['shear_amplitude'],prandtl=1.)
        prepared = model.prepare_integrator(record_diagnostics=(),checkpoint=True)
        initial_carry = prepared.pack(model.state)
        for n,v in initial_carry.variables.items(): check(np.array_equal(np.asarray(v),original[n]),'exact original '+n)
        settings = dict(model.state.settings.items())
        assert settings == baseline['settings']
        parameters,inputs = prepared.validate_parameters(None),prepared.validate_step_inputs(None)
        for epsilon in SPEC[f'energy_scales_v{version}']:
            label = f'v{version}-energy-{epsilon:g}'
            report['stage'] = label
            directory = OUT/label
            directory.mkdir()
            carry = prepared.replace_variables(initial_carry,tke=initial_carry.variables.tke*epsilon)
            initial,schema = snapshot(directory/'initial.npz',carry)
            provenance = collect(dict(setup='native_midpoint_zero_bank_v1',device='cpu'),source_directory=directory/'sources')
            for k in ('runtime','versions','native_extensions','cpu_affinity'): assert provenance[k] == baseline['provenance'][k],k
            for name,digest in baseline['provenance']['source_sha256'].items():assert ref(REPO/name)['sha256'] == digest,name
            executable = prepared._compiled_step.lower(carry,parameters,inputs).compile()
            endpoint_carry,_ = executable(carry,parameters,inputs)
            jax.block_until_ready(endpoint_carry)
            report['native_steps'] += 1
            assert report['native_steps'] <= 7
            status_error = None
            try: prepared.check_status(endpoint_carry)
            except Exception as error: status_error = f'{type(error).__name__}: {error}'
            endpoint,actual_schema = snapshot(directory/'endpoint.npz',endpoint_carry)
            assert actual_schema == schema
            a,b = read(initial),read(endpoint)
            nonfinite = [n for n in b if not np.isfinite(b[n]).all()]
            case = dict(label=label,policy_version=version,policy=policy,energy_scale=epsilon,settings=settings,
                        initial=initial,endpoint=endpoint,carry_schema=schema,provenance=provenance,
                        nonfinite_fields=nonfinite,status_error=status_error)
            report['cases'].append(case)
            if version == 2 and epsilon == 0:
                check(bool(nonfinite),'predicted V2 zero-bank normalization failure')
            else:
                check(not nonfinite and status_error is None,'valid native boundary candidate')
                if epsilon > 0:
                    case['physical'] = physical['audit_native'](a,b,settings,b['K_diss_v'],solver,solver['shear_source'],column,constants,LD(SPEC['PE_recovery_bound_J']))
                else:
                    check(all(np.array_equal(a[n][...,int(a['tau'])],b[n][...,int(b['tau'])]) for n in ('temp','salt','u','v','tke','Nsqr')),'exact absorbing zero-energy physical state')
                    check(all(np.all(b[n] == 0) for n in ('kappaM','kappaH','K_diss_v','P_diss_v','tke_diss','tke_surf_corr','P_diss_nonlin')),'exact zero physical coefficients and transfers')
            save()
    report.update(status='measured',stage='complete',decision='Zero/strict-positive native preflight measured, preserving the normalized-root failure. Independent limit, full-carry and physical-equation verification is required before accepting the absolute-root candidate.')
except Exception as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:
    save()
print(json.dumps({k:report.get(k) for k in ('status','stage','native_steps','seconds','error')}),flush=True)
