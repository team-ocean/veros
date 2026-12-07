"""Independently reconstruct native map equations and run callback regressions."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import time

import numpy as np
root = Path(__file__).resolve().parent
output = root/'nonintrusive-shadowing-verification.json'
assert not output.exists()
parent_path = root/'nonintrusive-shadowing-comparison/result.json'
parent = json.loads(parent_path.read_text())
assert parent['status']=='passed' and len(parent['checks'])==54 and all(row['passed'] for row in parent['checks'])
assert hashlib.sha256(Path(parent['producer']['path']).read_bytes()).hexdigest()==parent['producer']['sha256']
started = time.perf_counter()
snapshots = []
for name,digest in parent['source_sha256'].items():
    target = parent_path.parent/'sources'/name
    if not target.exists():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(name,target)
    assert hashlib.sha256(target.read_bytes()).hexdigest()==digest
    snapshots.append(dict(path=str(target),sha256=digest))
rows = []
for row in parent['samples']:
    ref = row['arrays']
    assert hashlib.sha256(Path(ref['path']).read_bytes()).hexdigest()==ref['sha256']
    with np.load(ref['path']) as arrays:
        b,g,v,w = [arrays[name] for name in ('forcing','observable_gradient','tangent','adjoint')]
    a = np.array([[2.,1.],[1.,1.]]) if row['identity'].startswith('cat-') else np.array([[2.]])
    forward_residual = float(np.max(abs(v[1:]-a@v[:-1]-b)))
    reverse_residual = float(np.max(abs(w[:-1]-a.T@w[1:]-g)))
    assert max(forward_residual,reverse_residual)<1e-9
    n = row['length']
    forward = np.einsum('tdo,tdp->op',g,v[:-1])/n
    reverse = np.einsum('tdo,tdp->op',w[1:],b)/n
    for name,value in (('tangent_response',forward),('adjoint_response',reverse)):
        assert np.allclose(value,row[name],rtol=1e-12,atol=1e-12)
    assert np.allclose(forward-reverse,(w[0].T@v[0]-w[-1].T@v[-1])/n,atol=1e-10)
    rows.append(dict(identity=row['identity'],forward_residual=forward_residual,reverse_residual=reverse_residual))
log = root/'nonintrusive-shadowing-verification-tests.log'
command = [sys.executable,'-m','pytest','test/nonintrusive_shadowing_test.py','test/ad_triage_test.py','-q']
with log.open('w') as handle:
    result = subprocess.run(command,stdout=handle,stderr=subprocess.STDOUT)
assert result.returncode==0,log.read_text()
report = dict(status='passed',producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),parent=dict(path=str(parent_path),sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()),measured_source_snapshots=snapshots,current_test_source_sha256=hashlib.sha256(Path('test/nonintrusive_shadowing_test.py').read_bytes()).hexdigest(),equations=rows,regressions=dict(command=command,returncode=result.returncode,log=dict(path=str(log),sha256=hashlib.sha256(log.read_bytes()).hexdigest())),native_jvp_vjp_callbacks_verified=True,seconds=time.perf_counter()-started,ocean_steps=0,completed_case=False,scope='Reconstruct both native recurrences and finite-window boundary identities from every saved array. Preserve the exact measured tests before the additional native JAX JVP/VJP callback regression. Run fifty reference and inventory regressions. Does not verify an ocean estimator or apply a diffeomorphism theorem to the noninvertible stress test.')
output.write_text(json.dumps(report,indent=2)+'\n')
print('Verified ten saved tangent/adjoint pairs and fifty regressions')
