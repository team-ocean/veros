"""Matched-window allocation and declared physical/background refinement screens."""
import numpy as np

LD=np.longdouble


def allocation(metrics):
    names=('physical_work_J','background_work_J','PE_change_J','boundary_PE_input_J','physical_shear_J','KE_change_J','heat_J','recovery_bound_J','net_transport_J')
    totals={n:float(sum(LD(m[n]) for m in metrics)) for n in names}
    totals.update(initial_TKE_J=metrics[0]['initial_TKE_J'],remaining_TKE_J=metrics[-1]['remaining_TKE_J'],initial_background_J=metrics[0]['initial_background_J'],remaining_background_J=metrics[-1]['remaining_background_J'])
    totals['energy_residual_J']=float(LD(totals['KE_change_J'])+LD(totals['PE_change_J'])+LD(totals['remaining_TKE_J'])-LD(totals['initial_TKE_J'])+LD(totals['remaining_background_J'])-LD(totals['initial_background_J'])+LD(totals['heat_J'])-LD(totals['boundary_PE_input_J']))
    # The existing physical-bank gates compare internally funded PE work.
    totals.update(initial_bank_J=totals['initial_TKE_J'],PE_gain_J=totals['PE_change_J']-totals['boundary_PE_input_J'],TKE_heat_J=totals['heat_J'],BE_heat_J=0.,independent_recovery_bound_J=totals['recovery_bound_J'])
    assert abs(totals['energy_residual_J'])<=totals['recovery_bound_J']
    return totals


def background_gates(levels,reference_bounds):
    bank=LD(levels[0]['initial_background_J'])
    comparisons=[]
    for name in ('background_work_J','remaining_background_J'):
        d0,d1=(abs(LD(levels[i+1][name])-LD(levels[i][name])) for i in (0,1))
        f0,f1=(sum(LD(v) for v in reference_bounds[i:i+2]) for i in (0,1))
        resolved=bool(d0>f0 and d1>f1);order=float(np.log2(d0/d1)) if resolved else None
        passed=bool(d1<=LD('.01')*bank and (not resolved or order>=.8))
        comparisons.append(dict(quantity=name,coarse_difference_J=float(d0),fine_difference_J=float(d1),fine_difference_initial_background_fraction=float(d1/bank),order_resolved=resolved,observed_order=order,passed=passed))
    precision=all(LD(v)<LD('.001')*bank for v in reference_bounds)
    return dict(comparisons=comparisons,independent_recovery_passes=precision,passed=bool(precision and all(c['passed'] for c in comparisons)),scope='Additional explicitly scoped1%own-background-bank and resolved-order0.8screen. Original physical-bank temporal/source gates remain separate and unchanged.')
