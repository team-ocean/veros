"""Predict the finite-bank shear boundary from immutable column states only."""

import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
SPEC_PATH = ROOT / 'native-finite-energy-boundary-saved-v1-specification.json'
OUTPUT = ROOT / 'native-finite-energy-boundary-saved-v1.json'
LD = np.longdouble


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])['sha256'] == item['sha256'], item['path']
    return Path(item['path'])


def main():
    assert not OUTPUT.exists()
    started = time.perf_counter()
    result = dict(status='running', producer=ref(__file__), specification=ref(SPEC_PATH), checks=[], columns=[],
        model_steps=0, native_kernel_calls=0, AD_calls=0, GPU_calls=0, physical_transition_claim=False)
    def save():
        result['seconds'] = time.perf_counter() - started
        OUTPUT.write_text(json.dumps(result, indent=2) + '\n')
    def require(name, passed, detail=None):
        result['checks'].append(dict(name=name, passed=bool(passed), detail=detail))
        assert passed, name
    save()
    try:
        spec = json.loads(SPEC_PATH.read_text())
        for item in spec['sources']:
            checked(item)
        primal = json.loads(checked(spec['primal']).read_text())
        temporal = json.loads(checked(spec['temporal']).read_text())
        require('original temporal inadequacy retained', temporal['status'] == 'verified' and temporal['temporal_gates']['hourly_comparison']['PE_gain_J'] > .6,
            temporal['preserved_hourly_allocation'])
        rows = [next(row for row in primal['runs'] if row['label'] == label) for label in ('limited-1', 'shear_powered-1')]
        require('same physical settings', rows[0]['settings'] == rows[1]['settings'])
        cfg = rows[0]['settings']
        require('fixed coefficient assumptions', cfg['dt_mom'] == cfg['dt_tracer'] == 3600 and cfg['Prandtl_tke0'] == 1 and not cfg['enable_Prandtl_tke'] and cfg['enable_tke'] and cfg['eq_of_state_type'] == 1 and not cfg['enable_partial_cells'] and cfg['alpha_tke'] == 0 and not cfg['enable_tke_hor_diffusion'] and not cfg['enable_momentum_sources'])
        inputs, endpoints = [], []
        for row in rows:
            with np.load(checked(row['initial'])) as a, np.load(checked(row['endpoint'])) as b:
                inputs.append({name:a[name] for name in a.files})
                endpoints.append({name:b[name] for name in b.files})
        a, shear_initial = inputs
        limited, powered = endpoints
        require('only original u initialization differs', set(a) == set(shear_initial) and all(np.array_equal(a[name], shear_initial[name]) for name in a if name != 'u'))
        require('zero unsheared velocity', not np.any(a['u']) and not np.any(a['v']))
        center = np.sum(a['zt'] * a['dzt']) / np.sum(a['dzt'])
        profile2 = 2 * (a['zt'] - center) / 100
        require('archived amplitude two velocity profile', np.allclose(shear_initial['u'], profile2[None,None,:,None] * shear_initial['maskU'][...,None], rtol=0, atol=1e-15))
        require('same old nominal coefficient fields', all(np.array_equal(limited[name], powered[name]) for name in ('kappaM','Prandtlnumber','mxl','sqrttke')))
        require('no bank transport in original cases', primal['research_policy']['transport_diffusivity'] == 0)
        # Reuse only independent small-system algebra, never the audit module top level.
        audit_path = checked(spec['independent_audit'])
        names = {'solve','matrix','shear_source'}
        definitions = [node for node in ast.parse(audit_path.read_text()).body if isinstance(node,ast.FunctionDef) and node.name in names]
        require('three pure independent definitions', len(definitions) == 3)
        namespace = dict(np=np,LD=LD)
        exec(compile(ast.fix_missing_locations(ast.Module(body=definitions,type_ignores=[])),str(audit_path),'exec'),namespace)
        solve, matrix, shear_source = (namespace[name] for name in ('solve','matrix','shear_source'))
        constants = {}
        for node in ast.parse(checked(spec['linear_eos']).read_text()).body:
            if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
                constants[node.targets[0].id] = eval(compile(ast.Expression(node.value),'linear_eq.py','eval'),{},constants)
        gravity, rho0 = LD(str(cfg['grav'])), LD(str(cfg['rho_0']))
        bt, bs, reos = (LD(constants[name]) for name in ('betaT','betaS','rho0'))
        dt, h, distance = LD(3600), a['dzt'].astype(LD),a['dzw'].astype(LD)
        tau, end_tau = int(a['tau']),int(powered['tau'])
        # Independently solve the saved physical friction system on all faces
        # used by W-grid interpolation, including its one-cell halo footprint.
        predicted = {name:value.copy() for name,value in powered.items()}
        maximum_velocity_error = LD(0)
        for name,grid in (('u','U'),('v','V')):
            for x in range(1,4):
                for y in range(1,4):
                    following = powered['kappaM'][x+1,y] if grid == 'U' else powered['kappaM'][x,y+1]
                    viscosity = (powered['kappaM'][x,y].astype(LD) + following.astype(LD))/2
                    mask = powered['mask'+grid][x,y]
                    viscosity[:-1] *= mask[:-1] & mask[1:]
                    velocity = solve(matrix(viscosity,h,distance,dt),shear_initial[name][x,y,:,tau].astype(LD))
                    maximum_velocity_error = max(maximum_velocity_error,np.max(abs(velocity-powered[name][x,y,:,end_tau])))
                    predicted[name][x,y,:,end_tau] = velocity
        require('dense physical friction replay', maximum_velocity_error <= 1e-11,float(maximum_velocity_error))
        source2 = shear_source(powered)
        source2_dense = shear_source(predicted)
        require('independent physical source parity',np.allclose(source2[2:-2,2:-2],source2_dense[2:-2,2:-2],rtol=1e-11,atol=1e-20),float(np.max(abs(source2-source2_dense))))
        source1 = source2 / 4
        eps = LD(np.finfo(float).eps)
        column_thresholds = []
        for x in range(2,4):
            for y in range(2,4):
                nominal = powered['kappaM'][x,y].astype(LD)/powered['Prandtlnumber'][x,y].astype(LD)
                energy = a['tke'][x,y,:,tau].astype(LD)
                oldT,oldS = (a[name][x,y,:,tau].astype(LD) for name in ('temp','salt'))
                def demand(factor, timestep=dt):
                    m = matrix(nominal*factor,h,distance,timestep)
                    T,S = solve(m,oldT),solve(m,oldS)
                    ns = gravity*reos/rho0*(bt*np.diff(T)-bs*np.diff(S))/distance[:-1]
                    return timestep*nominal[:-1]*factor*ns
                full = demand(LD(1))
                production = source1[x,y,:-1]
                positive = (nominal[:-1]>0) & a['maskW'][x,y,:-1]
                need = full-energy[:-1]
                require('positive resolved production at consuming interfaces',np.all(production[positive]>0))
                thresholds = np.where(positive,need/(dt*production),-np.inf)
                order = np.argsort(thresholds)
                active,runner = int(order[-1]),int(order[-2])
                critical2 = thresholds[active]
                require('finite positive predicted crossing',np.isfinite(critical2) and critical2>0)
                critical = np.sqrt(critical2)
                # Screening allowance covers input rounding and the independent
                # four-by-four arithmetic. It is not interval certification.
                work_allowance = 500*eps*(abs(full)+abs(energy[:-1]))
                source_allowance = 500*eps*np.maximum(abs(production),LD('1e-300'))
                threshold_allowance = work_allowance/(dt*production) + abs(thresholds)*source_allowance/production
                critical_allowance = threshold_allowance[active]/(2*critical)
                gap = thresholds[active]-thresholds[runner]
                require('unique vertical active interface resolved',gap>threshold_allowance[active]+threshold_allowance[runner])
                # Distinct double solves provide a second arithmetic check.
                md = np.asarray(matrix(nominal,h,distance,dt),dtype=float)
                td,sd = np.linalg.solve(md,np.asarray(oldT,dtype=float)),np.linalg.solve(md,np.asarray(oldS,dtype=float))
                wd = float(dt)*np.asarray(nominal[:-1],dtype=float)*float(gravity*reos/rho0)*(float(bt)*np.diff(td)-float(bs)*np.diff(sd))/np.asarray(distance[:-1],dtype=float)
                require('double/extended full work within screening allowance',np.all(abs(wd-full)<=work_allowance))
                strict = []
                def root_for(amplitude):
                    bank = energy[:-1]+dt*amplitude**2*production
                    scale = max(np.max(abs(bank)),LD('1e-300'))
                    def margins(logfactor):
                        return (demand(np.exp(logfactor))-bank)/scale
                    if np.max(margins(LD(0))[positive])<=0:
                        logroot,factor = LD(0),LD(1)
                    else:
                        lo,hi = LD(-700),LD(0)
                        for _ in range(80):
                            mid=(lo+hi)/2
                            if np.max(margins(mid)[positive])<=0:lo=mid
                            else:hi=mid
                        logroot=(lo+hi)/2
                        factor=np.exp(logroot)*(1-LD('1e-10'))
                    margin=margins(logroot)
                    order=np.argsort(np.where(positive,margin,-np.inf))
                    act,second=int(order[-1]),int(order[-2])
                    m=matrix(nominal*np.exp(logroot),h,distance,dt)
                    T,S=solve(m,oldT),solve(m,oldS)
                    dT,dS=solve(m,T-oldT),solve(m,S-oldS)
                    dns=gravity*reos/rho0*(bt*np.diff(dT)-bs*np.diff(dS))/distance[:-1]
                    slope=(demand(np.exp(logroot))+dt*nominal[:-1]*np.exp(logroot)*dns)/scale
                    return dict(amplitude=float(amplitude),factor=float(factor),funded=bool(factor==1),active_interface=act,active_gap_normalized=float(margin[act]-margin[second]),active_logfactor_slope=float(slope[act]))
                for offset in (-.01,.01,-.001,.001):
                    amplitude=critical*(1+LD(str(offset)))
                    item=root_for(amplitude);item['relative_offset']=offset
                    require('predicted branch '+str(offset),item['funded']==(offset>0))
                    if offset<0:
                        require('strict predicted limited active gap',item['active_gap_normalized']>1000*float(eps) and item['active_logfactor_slope']>1000*float(eps))
                    strict.append(item)
                fd=[]
                for offset in (-.01,.01):
                    for delta in (LD('.001'),LD('.0003')):
                        for sign in (-1,1):
                            item=root_for(critical*(1+LD(str(offset)))*np.exp(sign*delta))
                            require('outer log perturbation stays on own branch',item['funded']==(offset>0))
                            fd.append(dict(outer_offset=offset,log_delta=float(sign*delta),**item))
                refined=[]
                for count in (256,512,1024):
                    work=demand(LD(1),dt/count)
                    refined.append(dict(steps=count,dt_seconds=float(dt/count),maximum_unsheared_nominal_work_to_bank_ratio=float(np.max(work[positive]/energy[:-1][positive])),funded_at_zero_shear=bool(np.all(work[positive]<=energy[:-1][positive]))))
                column_thresholds.append(float(critical))
                result['columns'].append(dict(column=[x-2,y-2],old_bank_J_kg=energy[:-1].astype(float).tolist(),full_nominal_work_J_kg=full.astype(float).tolist(),unit_amplitude_source_W_kg=production.astype(float).tolist(),squared_amplitude_thresholds=thresholds.astype(float).tolist(),critical_amplitude=float(critical),active_interface=active,runner_up_interface=runner,squared_threshold_gap=float(gap),threshold_screening_uncertainty=float(critical_allowance),squared_threshold_uncertainties=threshold_allowance.astype(float).tolist(),strict_predictions=strict,outer_log_FD_predictions=fd,refined_frozen_initial_demand=refined))
        require('homogeneous column thresholds identical',max(column_thresholds)==min(column_thresholds))
        result.update(status='verified_saved_prediction',critical_amplitude=column_thresholds[0],
            source_assumptions=['Fixed positive oldTKE and stable linearEOS T/S; fixed Prandtl1 and original old-state nominal coefficients.','Zero horizontal bank transport, no imposed wind/Coriolis, homogeneous column shear and native implicit friction.','Momentum friction is linear in initial shear amplitude and physical new-gradient production is quadratic; numerical BE damping is not available bank production.','Four identical horizontal columns have tied global thresholds; uniqueness is only among consuming vertical interfaces inside each independent column.'],
            discrete_boundary_campaign_admitted=True,
            admission='Admit the frozen four ordinary amplitude checks for the preserved3600sdiscrete map only. Before any AD, independently verify actual native branch labels, active-interface gaps, stable finite states and unchanged physical energy/positivity gates. Outer strict-branch products follow only after those gates. Root must separately admit native execution and freeze its producer/spec/guard.',
            budget_for_separate_native_campaign=spec['proposed_native_budget'],
            claim_limits='The hourly PE/heat partition is temporally inadequate; this boundary is a discrete constrained-policy transition, not a physical turbulence threshold. No derivative is claimed at the crossing, no refined-map kink is forced, and no production/global/closure adoption or whole-goal completion follows.',
            uncertainty_scope='The500eps allowances and double/extended comparison resolve this separated fixture numerically but are not rigorous interval bounds. New native checks remain decisive; do not move the predicted threshold after observing their outcomes.')
    except Exception as error:
        result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc(),discrete_boundary_campaign_admitted=False)
    finally:save()
    print(json.dumps(dict(status=result['status'],seconds=result['seconds'],critical_amplitude=result.get('critical_amplitude'),discrete_boundary_campaign_admitted=result['discrete_boundary_campaign_admitted'])))


if __name__=='__main__':main()
