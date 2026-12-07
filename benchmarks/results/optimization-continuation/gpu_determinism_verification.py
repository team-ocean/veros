"""Verify native repeatability and one-step parity directly from saved arrays."""
from pathlib import Path
import hashlib
import json
import time

import numpy as np
root=Path(__file__).resolve().parent
output=root/'gpu-determinism-verification.json'
assert not output.exists()
paths=[root/('global-forward-determinism-'+mode)/'result.json' for mode in ('baseline','deterministic')]
baseline,deterministic=[json.loads(path.read_text()) for path in paths]
started=time.perf_counter()
for report in (baseline,deterministic):
    assert report['status']=='measured' and not report['completed_case']
    for reference in (report['producer'],report['entrypoint'],*report['parents']):
        assert hashlib.sha256(Path(reference['path']).read_bytes()).hexdigest()==reference['sha256']
assert baseline['provenance']['versions']==deterministic['provenance']['versions']
assert baseline['provenance']['source_sha256']==deterministic['provenance']['source_sha256']
assert baseline['provenance']['assets']==deterministic['provenance']['assets']
assert 'xla_gpu_deterministic_ops' not in baseline['config']['xla_flags']
assert deterministic['config']['xla_flags'].strip()=='--xla_gpu_deterministic_ops=true'
values={}
measurements=[]
for mode,report in (('baseline',baseline),('deterministic',deterministic)):
    for row in report['samples']:
        reference=row['endpoints'];assert hashlib.sha256(Path(reference['path']).read_bytes()).hexdigest()==reference['sha256']
        with np.load(reference['path']) as data:a,b=data['first'],data['second']
        assert a.shape==b.shape==(2332800,) and np.isfinite([a,b]).all()
        identical=bool(np.array_equal(a,b));error=float(np.max(abs(a-b)))
        assert identical==row['bitwise_equal'] and error==row['maximum_scaled_error']
        measurements.append(dict(variant=mode,horizon=row['horizon'],bitwise_equal=identical,maximum_scaled_error=error))
        values[mode,row['horizon']]=a
assert measurements[0]['horizon']==1 and not measurements[0]['bitwise_equal']
assert [(row['horizon'],row['bitwise_equal']) for row in measurements if row['variant']=='deterministic']==[(1,True),(360,True)]
first_difference=values['baseline',1]-values['deterministic',1]
partition=json.loads((root/'global-seasonal-residual-fields.json').read_text())
fields=[];offset=0
for field in partition['fields']:
    count=field['coordinates'];a=values['baseline',1][offset:offset+count];b=values['deterministic',1][offset:offset+count]
    error=float(np.max(abs(a-b)))
    passed=bool(np.allclose(a,b,rtol=1e-10,atol=1e-12))
    assert passed,field['field']
    fields.append(dict(field=field['field'],maximum_scaled_difference=error,maximum_physical_difference=error*field['physical_scale'],one_step_primal_parity_passed=passed))
    offset+=count
assert offset==2332800
report=dict(status='passed',producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),parents=[dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths],repeatability=measurements,one_step_primal_parity=fields,primal_tolerance=dict(rtol=1e-10,atol=1e-12),new_ocean_steps=0,completed_case=False,seconds=time.perf_counter()-started,scope='Array and provenance verification of native baseline one-step variability and bitwise deterministic-variant one-step/annual repeats. Check all sixteen packed fields for close one-step physical parity across variants. Execution variants remain separate; no production default, annual derivative, adjusted state, stability or matrix case is accepted.')
output.write_text(json.dumps(report,indent=2)+'\n')
print('Verified deterministic native repeats and all sixteen one-step parity fields')
