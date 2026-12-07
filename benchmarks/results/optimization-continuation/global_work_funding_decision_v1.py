"""Record the separate interior and boundary funding requirements of the saved step."""
import hashlib
import json
from pathlib import Path

B=Path(__file__).resolve().parent
OUT=B/'global-work-funding-decision-v1.json'
assert not OUT.exists()


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(name):
    p=B/name;d=json.loads(p.read_text())
    for k in ('producer','specification','parent'):
        if k in d:assert ref(d[k]['path'])==d[k]
    return d,ref(p)


failed,failed_ref=read('global-background-work-v1.json')
background,background_ref=read('global-background-work-v2.json')
surface,surface_ref=read('global-surface-work-v1.json')
assert failed['status']=='failed'
assert background['status']==surface['status']=='verified'
assert not background['interior_background_funding_removes_all_frozen_deficits']
assert surface['surface_drain_explains_residual_frozen_deficits']
costs={}
for n in ('global-background-work-v1','global-background-work-v2','global-surface-work-v1'):
    guard,guard_ref=read(n+'-guard.json')
    if n.endswith('v1') and n.startswith('global-background'):assert guard['status']=='error' and guard['returncode']==1
    else:assert 'status' not in guard and 'stop_reason' not in guard
    costs[n]=dict(report=guard_ref,**guard['resource_budget'])
decision=dict(version=1,status='verified',producer=ref(__file__),
    background_reconstruction=background_ref,surface_discriminator=surface_ref,
    retained_inventory_mask_failure=failed_ref,
    finite_mixing_decision=ref(B/'native-wbank-finite-decision-v1.json'),
    finding='In both matched saved global first-day substeps, incoming physical TKE is zero and all tracer diffusivity is prescribed. Externally funding consuming interior background work reduces negative-energy inventory by about 99.5% but leaves 2412 negative cells in 1173 columns. Every residual column has a negative surface RHS; remaining interior sources are nonnegative. Independently tridiagonal funding of consuming surface work also removes all negative values before surface clipping.',
    cases=[dict(case=a['case'],original_negative_cells=a['original_negative_cells'],
        original_negative_energy_J=a['original_negative_energy_J'],
        interior_background_work_J=a['consuming_interior_background_work_J'],
        residual_negative_cells=a['frozen_funded_negative_cells'],
        residual_negative_energy_J=a['frozen_funded_negative_energy_J'],
        negative_inventory_reduction_fraction=1-a['frozen_funded_negative_energy_J']/a['original_negative_energy_J'],
        residual_negative_columns=a['residual_negative_columns'],
        surface_consuming_work_J=s['additional_consuming_surface_work_J'],
        all_work_funded_negative_cells=s['funded_interior_and_surface_negative_cells'],
        maximum_native_column_error=a['maximum_native_column_reconstruction_error'])
        for a,s in zip(background['cases'],surface['cases'],strict=True)],
    interpretation='A finite interior background-work bank alone is insufficient for the frozen first-step zero-TKE source problem. Surface clipping leaves an interior deficit because vertical diffusion transmits the surface drain before clipping. The replacement study needs an explicit thermodynamic boundary-work interpretation alongside interior background mixing. This calculation does not choose an external reservoir or establish an ocean repair.',
    scope='One saved first-day momentum substep in matched partial/full-cell global geometries, using complete historical source and raw-state hashes. Nonlinear dynamic-enthalpy diagnostic work is reconstructed from stored endpoint fields; it is not exact finite ocean PE recovery. Fixed-source funding is an algebraic discriminator, not a trajectory or global positivity claim.',
    next_action='Freeze a small native stable linear-EOS zero-TKE column test with signed prescribed surface heat forcing. Independently recover exact PE change and tracer boundary energy input, separating them from turbulent mixing work. Use zero-forcing and opposite-sign controls to decide which boundary term belongs in the physical TKE budget before adding a finite background-work bank. Keep explicit source/heat/PE balances and inventory criteria; do not inherit nonlinear/global support or prescribe an unlimited external energy repair.',
    preserved='Original implementation plan, criteria, all35matrix outcomes, original signed/global failures, transient import failures and the +0.01/joint finite-trial failures remain unchanged. V1 land-forcing inventory failure retained; V2 repairs only wet surface support. Native core sources unchanged. Goal active and incomplete.',
    costs=costs,total_guarded_seconds=sum(v['seconds'] for v in costs.values()),
    maximum_sampled_process_tree_mib=max(v['sampled_peak_process_tree_mib'] for v in costs.values()),
    new_ocean_calls=0,AD_calls=0)
OUT.write_text(json.dumps(decision,indent=2)+'\n')
print(json.dumps({k:decision[k] for k in ('status','total_guarded_seconds','maximum_sampled_process_tree_mib','next_action')}))
