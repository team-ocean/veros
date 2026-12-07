"""Index retained corrected-domain state and operator gates without new ocean calls."""
from pathlib import Path
import hashlib
import json
import numpy as np
from benchmarks.ad_demos.__main__ import write_result

root=Path(__file__).parent;output=root/'aligned-equilibrium-progress.json';assert not output.exists()
def ref(path):return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
names=('aligned-fine-equilibrium-preflight','aligned-fine-equilibrium-relaxation','aligned-fine-equilibrium-root',
       'aligned-fine-equilibrium-correction','aligned-fine-equilibrium-fresh-inverse','aligned-fine-equilibrium-history')
rows=[];reports={}
for name in names:
    path=root/(name+'.json');item=json.loads(path.read_text());reports[name]=item
    assert item['status']=='measured'
    rows.append(dict(evidence=ref(path),residual=item.get('residual',item.get('final_root_residual',item.get('corrected_root_residual'))),
                     state_gate_passed=item.get('root_converged',False)))
checked=reports['aligned-fine-equilibrium-fresh-inverse']
assert not checked['root_converged'] and checked['iterations'][0]['linear_residual']<1e-10
best=reports['aligned-fine-equilibrium-correction'];assert not best['root_converged']
assert checked['initial_residual']==best['residual']
assert all(t['residual']>=best['residual']for t in checked['iterations'][0]['trials'])
representation=root/'aligned-fine-sparse-verified/products.json';matrix=json.loads(representation.read_text())
assert matrix['status']=='passed' and matrix['transpose_relative_error']<1e-10
assert all(c['relative_error']<1e-10 for c in matrix['holdouts'])
# The per-stage state snapshots bind the mapped state that was checked.
# An unused relaxation export retained a pre-relaxation mapped_state.
relaxed=reports['aligned-fine-equilibrium-relaxation'];unused=Path(relaxed['warm_start']['path'])
with np.load(unused)as data:exported_residual=float(np.max(abs(data['mapped_state']-data['state'])))
assert exported_residual>100*relaxed['final_root_residual']
result=dict(status='passed',producer=ref(Path(__file__)),experiments=rows,
    state_gate=dict(tolerance=1e-12,best_native_residual=best['residual'],passed=False,
                    verified_state=best['state_snapshot'],fresh_inverse_linear_residual=checked['iterations'][0]['linear_residual']),
    corrected_operator=dict(evidence=ref(representation),verified=True,dimension=matrix['reduced_dimension'],
                            maximum_native_product_error=max(c['relative_error']for c in matrix['holdouts']),
                            transpose_error=matrix['transpose_relative_error']),
    excluded_export=dict(evidence=ref(unused),reason='The unused relaxation export mapped_state precedes its final relaxation. Subsequent work uses the separately saved per-stage states; this export is not a residual certificate.',
                         exported_residual=exported_residual,reported_current_residual=relaxed['final_root_residual']),
    stability_verified=False,implicit_sensitivity_verified=False,closure_case_completed=False,
    next_gate='Resolve the full native nonlinear state residual before the fresh dominant-spectrum or implicit-sensitivity certification. Inspect numerical resolution and constrained/history consistency rather than repeat the exhausted line search.',
    new_ocean_operator_calls=0,scope='Verified experiment lineage and retained unresolved gates; no corrected equilibrium closure acceptance or impossibility claim.')
write_result(output,result)
print(dict(status=result['status'],state_gate=result['state_gate'],corrected_operator=result['corrected_operator']))
