"""Original-resolution full-hour screen of the verified midpoint column."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.optimize import root

B=Path(__file__).resolve().parent
SP=B/'centered-production-hour-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'centered-production-hour-v1.json'
assert not OUT.exists()
START=time.perf_counter()
report=dict(status='running',levels=[],new_column_steps=0,reused_column_steps=0,new_native_steps=0,AD_calls=0)


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']
    return Path(item['path'])


def functions(item,names):
    path=checked(item)
    nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(nodes)==len(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),globals())


try:
    checked(SPEC['producer'])
    assert json.loads(checked(SPEC['pilot_verification']).read_text())['status']=='verified'
    pilot=json.loads(checked(SPEC['pilot']).read_text())
    pilot_spec=json.loads(checked(pilot['specification']).read_text())
    previous=json.loads(checked(pilot_spec['parent']).read_text())
    previous_spec=json.loads(checked(previous['specification']).read_text())
    native=json.loads(checked(previous_spec['native_parent']).read_text());settings=native['levels'][0]['settings']
    with np.load(checked(pilot['pilot_trajectory']),allow_pickle=False) as data:
        start=data['states'][0,0];prefix=data['states'][0,1];prefix_aux=data['auxiliary'][0];prefix_residual=data['residuals'][0]
        h,d,z,limit,area=(data[n] for n in ('h','d','z','limit','area_sum'))
    functions(previous['producer'],{'matrix','moments','updated_buoyancy'})
    functions(pilot['producer'],{'advance'})
    for count in SPEC['levels']+[1]:
        states,auxiliary,residuals=[start],[],[]
        if count==256:
            states.append(prefix);auxiliary.append(prefix_aux);residuals.append(prefix_residual)
            report['reused_column_steps']+=1
        while len(auxiliary)<count:
            endpoint,aux,residual=advance(states[-1],3600/count)
            states.append(endpoint);auxiliary.append(aux);residuals.append(residual)
            report['new_column_steps']+=1
        path=B/f'centered-production-hour-v1-steps-{count}.npz'
        assert not path.exists()
        np.savez_compressed(path,states=np.array(states),auxiliary=np.array(auxiliary),residuals=np.array(residuals),
                            h=h,d=d,z=z,limit=limit,area_sum=area)
        report['levels'].append(dict(steps=count,dt_seconds=3600/count,trajectory=ref(path)))
        print(json.dumps(dict(completed_steps=count,new_column_steps=report['new_column_steps'])),flush=True)
    report.update(status='measured',producer=ref(__file__),specification=ref(SP),
                  decision='Full-hour midpoint column completes at original resolutions; independent full physical reconstruction and unchanged temporal/source gates determine admission.')
except Exception as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START
OUT.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({n:report.get(n) for n in ('status','new_column_steps','reused_column_steps','seconds','error')}),flush=True)
