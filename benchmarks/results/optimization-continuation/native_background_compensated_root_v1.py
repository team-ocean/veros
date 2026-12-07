"""Residual-preserving coupled increments at the first limiting native substep."""
from pathlib import Path
from decimal import Decimal as D, getcontext
import ast
import copy
import hashlib
import json
import time
import traceback
import numpy as np
from scipy.linalg import expm

B = Path(__file__).resolve().parent
SP = B / 'native-background-compensated-root-v1-specification.json'
SPEC = json.loads(SP.read_text())
OUT = B / 'native-background-compensated-root-v1.json'
assert not OUT.exists()
START = time.perf_counter()
getcontext().prec = 90
result = dict(status='running', checks=0, primitive_calls=0, new_native_steps=0, AD_calls=0, roots=[])


def ref(p):
    p = Path(p)
    return dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path']) == item
    return Path(item['path'])


def read(item):
    with np.load(checked(item), allow_pickle=False) as z:
        return {n: z[n] for n in z.files}


def check(okay, name):
    result['checks'] += 1
    assert bool(okay), name


def run():
    checked(SPEC['producer'])
    proof = json.loads(checked(SPEC['primitive_verification']).read_text())
    check(proof['compensated_primitives_admitted'], 'finite-response primitives independently admitted')
    primitive = json.loads(checked(proof['parent']).read_text())
    pspec = json.loads(checked(primitive['specification']).read_text())
    source = checked(primitive['producer'])
    # Reuse the frozen primitive setup without its supplied-coefficient trial loop.
    functions = [n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef)]
    setup = copy.deepcopy(next(n for n in functions if n.name == 'run'))
    cut = next(i for i,n in enumerate(setup.body) if isinstance(n, ast.Assign)
               and any(isinstance(t,ast.Name) and t.id == 'zero' for t in n.targets))
    setup.name = 'initialize'; setup.body = setup.body[:cut]
    scope = dict(np=np, expm=expm, Path=Path, D=D, json=json, hashlib=hashlib,
                 SPEC=pspec, __file__=str(source), result=dict(checks=0))
    exec(compile(ast.Module(body=functions+[setup], type_ignores=[]), str(source), 'exec'), scope)
    scope['initialize']()
    reference = json.loads(checked(pspec['reference']).read_text())
    ospec = json.loads(checked(reference['specification']).read_text())
    raw = json.loads(checked(ospec['native_report']).read_text())
    tangent = read(raw['streamed_products'][2]['steps'][2]['tangent'])
    direction = np.r_[tangent['kappaM'][2,2], tangent['research_background_factor'][2,2]]
    check(np.all(direction != 0), 'nonzero original native tangent components')
    a = read(ospec['initial'])
    bank = a['research_background_energy'][2,2]
    native_derivative = reference['native_local_derivative_J']
    primitive_function = scope['primitive']
    kappa, fraction, mean, rate = [scope[n] for n in ('kappa','fraction','mean','rate')]
    mid, dt, background = [scope[n] for n in ('mid','dt','background')]
    for family in ('ideal','actual_input'):
        for ray in ospec['rays']:
            sigma = ray['epsilon'] * ray['sign']
            if family == 'ideal':
                delta_bank = float(D(str(ray['epsilon']))*D(ray['sign'])*D.from_float(1e-8))
            else:
                actual = read(ray['initial'])['research_background_energy'][2,2]
                delta_bank = float(D.from_float(float(actual[2]))-D.from_float(float(bank[2])))
            scale = abs(direction * sigma)
            z = direction*sigma/scale

            def evaluate(z):
                result['primitive_calls'] += 1
                check(result['primitive_calls']<=SPEC['budget']['maximum_primitive_calls'], 'primitive call cap')
                dx = z*scale
                response = primitive_function(dx[:4], dx[4])
                # Difference of the coupled residuals, with the native baseline fixed.
                energy = dx[:4] - (response['delta_rate']*mean
                                  + (rate+response['delta_rate'])*response['delta_mean'])
                funding = dt*background*(dx[4]*mid[2]
                          + (fraction+dx[4])*response['delta_mid'][2])-delta_bank
                residual = np.r_[energy/scale[:4], funding/abs(delta_bank)]
                return residual, response

            for iteration in range(8):
                residual, response = evaluate(z)
                error = np.max(abs(residual))
                if error < 5e-16:
                    break
                jac = np.zeros((5,5))
                for j in range(5):
                    shift = np.zeros(5);shift[j] = 1e-4
                    rp,_ = evaluate(z+shift);rm,_ = evaluate(z-shift)
                    jac[:,j] = (rp-rm)/(2e-4)
                z += np.linalg.solve(jac,-residual)
            else:
                raise AssertionError('increment root did not resolve scaled residual')
            dx = z*scale
            check(min(kappa+dx[:4])>0 and 0<fraction+dx[4]<1, 'same unique limiting branch')
            check(response['maximum_balance_specific']<1e-24, 'finite physical balance')
            check(abs(response['transport_global_specific'])<1e-24, 'finite transport conservation')
            check(np.all(response['delta_salt']==0), 'constant salinity response')
            check(abs(response['temperature_inventory_change'])<1e-23, 'finite tracer inventory')
            prediction = sigma*native_derivative
            result['roots'].append(dict(family=family,epsilon=ray['epsilon'],sign=ray['sign'],
                delta_bank=delta_bank,delta_kappa=dx[:4].tolist(),delta_fraction=float(dx[4]),
                scaled_residual=float(error),iterations=iteration,
                physical_work_change_J=response['physical_work_change_J'],
                prediction_J=prediction,remainder_J=abs(response['physical_work_change_J']-prediction),
                response={n:np.asarray(v).tolist() for n,v in response.items()}))
    orders=[]
    for family in ('ideal','actual_input'):
        for sign in (-1,1):
            first=next(r for r in result['roots'] if r['family']==family and r['sign']==sign and r['epsilon']==.001)
            second=next(r for r in result['roots'] if r['family']==family and r['sign']==sign and r['epsilon']==.0003)
            order=np.log(second['remainder_J']/first['remainder_J'])/np.log(.0003/.001)
            check(order>=1.8,'original local Taylor order')
            orders.append(dict(family=family,sign=sign,order=float(order)))
    result.update(status='measured',Taylor_orders=orders,baseline_coefficients=primitive['baseline_coefficients'],
        scope='Native fixed-baseline residual-preserving finite increments. Native tangent seeds only; no supplied reference increments. Preserves native baseline root defect rather than imposing exact perturbed root. No full-window/native admission.')


try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),seconds=time.perf_counter()-START)
    OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','primitive_calls','Taylor_orders','seconds','error')}))
if result['status']!='measured':
    raise SystemExit(1)
