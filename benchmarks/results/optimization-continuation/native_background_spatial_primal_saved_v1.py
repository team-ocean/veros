"""Independent spatial stress work, physical-bank and global energy audit."""
from pathlib import Path
import ast
import copy
import hashlib
import json
import time
import traceback
import numpy as np
from scipy.optimize import brentq
from native_wbank_spectral_audit_v1 import spectral_reference

B=Path(__file__).resolve().parent
SP=B/'native-background-spatial-primal-saved-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'native-background-spatial-primal-saved-v1.json';assert not OUT.exists()
START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,new_native_steps=0,AD_calls=0)


def ref(p):
    p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}


def check(okay,name):
    result['checks']+=1;assert bool(okay),name


def run():
    checked(SPEC['producer'])
    parent=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(parent['specification']).read_text())
    check(parent['status']=='measured' and parent['native_evaluations']==1 and parent['AD_calls']==0,'one completed native spatial step')
    check(all(c['passed'] for c in parent['checks']),'native producer prerequisites')
    check(list(json.loads(checked(SPEC['parent_guard']).read_text()))==['resource_budget'],'clean native guard')
    checked(parent['producer'])
    for name in ('policy','primitive','simulation_helper','carry_helper'):checked(primary[name])
    for item in primary['native_sources']:checked(item)
    original=json.loads(checked(primary['homogeneous_report']).read_text());a,b=read(parent['initial']),read(parent['endpoint']);control=read(original['baseline']['initial'])
    check(parent['settings']==original['prefix_settings'],'same physical settings')
    for name in ('runtime','versions','native_extensions','cpu_affinity'):check(parent['provenance'][name]==original['provenance'][name],'same runtime '+name)
    check(a.keys()==control.keys() and all(np.array_equal(a[n],control[n]) for n in a if n!='tke'),'only initial TKE changes')
    expected=control['tke'].copy();expected[3,2:4]*=5;expected[-2:]=expected[2:4];expected[:2]=expected[-4:-2]
    check(np.array_equal(a['tke'],expected),'independent declared spatial control and halos')
    # Load only original calibration/audit setup, before its homogeneous trajectory loop.
    proof=json.loads(checked(SPEC['audit_reference']).read_text());source=checked(proof['producer']);oldspec=json.loads(checked(proof['specification']).read_text())
    functions=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef)]
    setup=copy.deepcopy(next(n for n in functions if n.name=='run'))
    cut=next(i for i,n in enumerate(setup.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='base' for t in n.targets))
    setup.name='prepare';setup.body=setup.body[:cut]+ast.parse('return solver, constants').body
    scope=dict(np=np,LD=LD,Path=Path,ast=ast,json=json,hashlib=hashlib,brentq=brentq,spectral_reference=spectral_reference,SPEC=oldspec,result=dict(checks=0))
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions+[setup],type_ignores=[])),str(source),'exec'),scope)
    solver,constants=scope['prepare']()
    transform=json.loads(checked(SPEC['audit_transform']).read_text());text=checked(transform['variant']).read_text()
    for edit in reversed(transform['changes']):
        check(text.count(edit['variant'])==1,'declared spatial audit replacement');text=text.replace(edit['variant'],edit['original'])
    check(text==checked(transform['original']).read_text(),'all other original physical audit equations unchanged')
    physics=dict(np=np,LD=LD,check=check,brentq=brentq,spectral_reference=spectral_reference)
    node=next(n for n in ast.parse(checked(transform['variant']).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='audit_pair')
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(transform['variant']['path']),'exec'),physics)
    trial=dict(label='ample-spatial',background_pattern=a['research_background_energy'][2,2].tolist(),surface_temperature_flux=float(a['forc_temp_surface'][2,2]))
    metrics=physics['audit_pair'](a,b,parent['settings'],trial,primary['physical_criteria'],solver,constants)
    # Independently contract face stress work before U/V->T interpolation.
    t0,t1=int(a['tau']),int(b['tau']);dt=LD(parent['settings']['dt_mom']);rho=LD(parent['settings']['rho_0'])
    r=(slice(2,4),slice(2,4));width=a['dzw'].astype(LD).copy();width[-1]/=2
    k=b['kappaM'].astype(LD);face_work=LD(0);ke_change=LD(0)
    components={}
    for name,axis in [('u',0),('v',1)]:
        old=a[name].astype(LD)[:,:,:,t0];new=b[name].astype(LD)[:,:,:,t1];mid=(old+new)/2
        coefficient=(k[2:4,2:4,:3]+(k[3:5,2:4,:3] if axis==0 else k[2:4,3:5,:3]))/2
        mask=a['maskU' if axis==0 else 'maskV'][r]
        gradient=np.diff(mid[r],axis=-1)/a['dzw'][:-1].astype(LD)
        work=rho*dt*np.sum(coefficient*gradient**2*mask[...,1:]*mask[...,:-1]*a['area_'+name][r][...,None].astype(LD)*width[:3])
        change=rho/2*np.sum((new[r]-old[r])*(new[r]+old[r])*mask*a['area_'+name][r][...,None].astype(LD)*a['dzt'].astype(LD))
        components[name]=dict(stress_work_J=float(work),KE_change_J=float(change));face_work+=work;ke_change+=change
    mapped_source=rho*dt*np.sum(b['K_diss_v'][r].astype(LD)*a['area_t'][r][...,None].astype(LD)*width)
    transfer_error=abs(face_work-mapped_source)
    check(transfer_error<=500*LD(np.finfo(float).eps)*max(abs(face_work),LD(1)),'face stress mapped globally to physical Wsource without duplication')
    check(abs(ke_change+face_work)<=LD(metrics['recovery_bound_J']),'global face CNkinetic loss funds source')
    check(np.isclose(ke_change,metrics['KE_change_J'],rtol=1e-12,atol=1e-6),'independent face-volume kinetic contraction')
    witness={n:float(np.max(abs(b[n][2,2:4]-read(original['baseline']['states'][0])[n][2,2:4]))) for n in ('kappaM','K_diss_v')}
    check(all(v>1e-8 for v in witness.values()),'changed neighboring bank excites nonlocal stress/TKE response')
    result.update(status='verified',spatial_primal_admitted=True,metrics=metrics,
        face_stress_components=components,face_stress_work_J=float(face_work),mapped_TKE_source_J=float(mapped_source),
        stress_transfer_absolute_error_J=float(transfer_error),stress_transfer_relative_error=float(transfer_error/max(abs(face_work),LD(1))),
        global_stress_kinetic_residual_J=float(ke_change+face_work),nonlocal_witness=witness,
        original_physical_criteria=primary['physical_criteria'],
        decision='Admit original-scale native spatial-energy JVP/VJPtests at this nonuniform point; no longer trajectory or global/source/nonlinear adoption.',
        scope='One stable linearEOS native step with x-column3physicalTKE×5. Original physical budgets/root/cap criteria; staggered global KE transfer replaces inapplicable homogeneous per-column KE assertion. No new source/flux law.',
        original_ordinary_native_Taylor_gate_cleared=False)


try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START)
    OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','spatial_primal_admitted','stress_transfer_relative_error','global_stress_kinetic_residual_J','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
