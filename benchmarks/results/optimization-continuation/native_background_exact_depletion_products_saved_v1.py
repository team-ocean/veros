"""Independent full-native products, control, observer and concurrent energy checks."""
import ast
import textwrap
import hashlib
import json
from pathlib import Path
import time
import traceback
import zipfile

import numpy as np
from scipy.optimize import brentq
from native_wbank_spectral_audit_v1 import spectral_reference

B=Path(__file__).resolve().parent
SP=B/'native-background-exact-depletion-products-saved-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-background-exact-depletion-products-saved-v1.json'
assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,physical_pairs=0,FD=[],new_native_steps=0,AD_calls=0)


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}


def check(condition,name):
    result['checks']+=1;assert bool(condition),name


def functions(item,names,scope):
    p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    check(len(nodes)==len(names),'frozen independent functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),scope)


def features(a,b,normalization,settings):
    t0,t1=int(a['tau']),int(b['tau']);r=(slice(2,4),slice(2,4));sl=(*r,slice(None),t1)
    energy,coefficient=normalization['energy'].astype(LD),normalization['coefficient'].astype(LD)
    bank_ref=LD(normalization['background']);boundary=normalization['boundary'].astype(LD)
    nmid=.5*(a['Nsqr'][2:4,2:4,:,t0].astype(LD)+b['Nsqr'][2:4,2:4,:,t1].astype(LD));gamma=LD(settings['c_eps'])*np.sqrt(nmid/2)
    mean=b['tke_diss'][r].astype(LD)/gamma;k=b['kappaM'][r].astype(LD)
    h=b['dzt'].astype(LD);width=b['dzw'].astype(LD).copy();width[-1]/=2;imported=np.zeros_like(mean)
    for i in range(3):
        flux=LD(settings['alpha_tke'])*.5*(k[...,i]+k[...,i+1])*(mean[...,i+1]-mean[...,i])/h[i+1]
        imported[...,i]+=flux/width[i];imported[...,i+1]-=flux/width[i+1]
    dt=LD(settings['dt_tracer'])
    return np.concatenate((b['temp'][sl].astype(LD).ravel(),(b['salt'][sl].astype(LD)-35).ravel(),(b['tke'][sl].astype(LD)/LD('1e-6')).ravel(),
        (b['kappaH'][r][...,:-1].astype(LD)/coefficient[...,:-1]).ravel(),b['u'][sl].astype(LD).ravel(),b['v'][sl].astype(LD).ravel(),
        (dt*b['K_diss_v'][r].astype(LD)/energy).ravel(),(dt*b['P_diss_v'][r].astype(LD)/energy).ravel(),(dt*b['tke_diss'][r].astype(LD)/energy).ravel(),(dt*imported/energy).ravel(),
        (b['research_background_energy'][r].astype(LD)/bank_ref).ravel(),(b['research_background_kappa'][r][...,:-1].astype(LD)/LD('2e-5')).ravel(),
        (dt*b['research_background_work'][r].astype(LD)/bank_ref).ravel(),b['research_background_factor'][r].astype(LD).ravel(),(b['research_boundary_pe_flux'][r].astype(LD)/boundary).ravel()))


def run():
    checked(SPEC['producer']);raw=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(raw['specification']).read_text());checked(raw['producer'])
    check(raw['status']=='measured' and raw['stage']=='complete' and raw['native_evaluations']==11 and raw['AD_calls']==4,'complete two-step native map batch')
    check(all(x['passed'] for x in raw['checks']),'all native prerequisites passed')
    guard=json.loads(checked(SPEC['parent_guard']).read_text());check(list(guard)==['resource_budget'],'clean resource guard')
    for item in SPEC['bound_inputs']:checked(item)
    for n in ('policy','primitive','simulation_helper','carry_helper'):checked(primary[n])
    for item in primary['native_sources']:checked(item)
    with zipfile.ZipFile(raw['provenance']['source_snapshot']) as z:check({n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}==raw['provenance']['source_sha256'],'complete native source archive')
    source_change=json.loads(checked(SPEC['precision_source_change']).read_text());old_tree=ast.parse(checked(source_change['original']).read_text());new_tree=ast.parse(checked(source_change['variant']).read_text())
    old_select=next(n for n in ast.walk(old_tree) if isinstance(n,ast.FunctionDef) and n.name=='select');new_select=next(n for n in ast.walk(new_tree) if isinstance(n,ast.FunctionDef) and n.name=='select')
    check(ast.dump(ast.Module(body=new_select.body,type_ignores=[]))==ast.dump(ast.parse(textwrap.dedent(source_change['changed_selection']['variant']))),'exact declared adaptive selection')
    new_select.body=old_select.body;new_tree.body[0]=old_tree.body[0]
    for node in ast.walk(new_tree):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='dict':node.keywords=[k for k in node.keywords if k.arg not in ('background_adaptive_refinement_iterations','background_refinement_trigger_eps','background_refinement_roundoff_eps')]
    check(ast.dump(new_tree)==ast.dump(old_tree),'all other V7physics and derivative equations identical')
    sub=json.loads(checked(primary['mixed_suboperator_verification']).read_text());check(sub['status']=='verified' and sub['mixed_zero_right_products_admitted'],'unique-active suboperator prerequisite')
    proof=json.loads(checked(primary['primal_verification']).read_text());native=json.loads(checked(proof['parent']).read_text());native_spec=json.loads(checked(native['specification']).read_text());canonical=next(c for c in native['cases'] if c['label']=='limited-heating')
    check(raw['settings']==native['settings'],'same native physical settings')
    for n in ('runtime','versions','native_extensions','cpu_affinity'):check(raw['provenance'][n]==native['provenance'][n],'compatible runtime '+n)
    calibration=json.loads(checked(native_spec['spectral_oracle_verification']).read_text());cal=json.loads(checked(calibration['specification']).read_text());solver=dict(np=np,LD=LD);functions(cal['solver_helper'],{'matrix','solve','shear_source'},solver);functions(cal['column_helper'],{'bank_flux'},solver);constants={}
    for node in ast.parse(checked(cal['eos']).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),'frozen-EOS','eval'),{},constants)
    transform=json.loads(checked(SPEC['physical_helper_transform']).read_text());text=checked(transform['variant']).read_text()
    for edit in reversed(transform['changes']):check(text.count(edit['variant'])==1,'declared physical-oracle edit');text=text.replace(edit['variant'],edit['original'])
    check(text==checked(transform['original']).read_text(),'all other physical audit equations unchanged')
    physics=dict(np=np,LD=LD,check=check,brentq=brentq,spectral_reference=spectral_reference);functions(transform['variant'],{'audit_pair'},physics)
    base=read(primary['initial_state']);settings=raw['settings'];crit=primary['criteria'];normal=read(raw['normalization']);physical_normal=read(primary['physical_normalization']);check(np.array_equal(normal['energy'],physical_normal['energy']) and np.array_equal(normal['coefficient'],physical_normal['coefficient']) and np.min(normal['energy'])>0 and np.min(normal['coefficient'])>0,'fixed positive physical normalization')
    bank_ref=float(primary['background_reference']);r=(slice(2,4),slice(2,4));h=base['dzt'].astype(LD);width=base['dzw'].astype(LD).copy();width[-1]/=2;wv=base['area_t'][r].astype(LD)[...,None]*width;volume=base['area_t'][r].astype(LD)[...,None]*h;rho=LD(settings['rho_0']);g=LD(settings['grav']);bt=LD(constants['betaT']);bs=LD(constants['betaS']);energy=normal['energy'].astype(LD)
    def control(a,z):
        check(a.keys()==base.keys() and all(np.array_equal(a[n],base[n]) for n in base if n!='research_background_energy'),'only declared bank input changed')
        expected=base['research_background_energy']+bank_ref*np.broadcast_to(np.r_[np.asarray(z,dtype=float),0.],a['research_background_energy'].shape)*a['maskW'];check(np.array_equal(a['research_background_energy'],expected),'independent linear interface-funding map')
    def physical(a,b,z,zero,first=True):
        if first:control(a,z)
        empty=np.flatnonzero(a['research_background_energy'][2,2,:3]==0);check(len(empty)<=1,'at most one depleted internal bank');trial=dict(label='limited-mixed',background_pattern=a['research_background_energy'][2,2].tolist(),surface_temperature_flux=float(a['forc_temp_surface'][2,2]));metric=physics['audit_pair'](a,b,settings,trial,primary['physical_criteria'],solver,constants);result['physical_pairs']+=1
        if zero is not None:check(metric['active_background_interfaces']==[zero]*4,'same unique active interface along tested ray')
        observer=features(a,b,normal,settings);check(observer.shape==(208,) and np.isfinite(observer).all(),'independent full208feature observer');return metric,observer
    all_fd=True;all_tangent=True;case_reports=[]
    for row in raw['cases']:
        a,m,b=read(row['initial']),read(row['middle']),read(row['endpoint']);z=np.asarray(row['point']);first_metric,_=physical(a,m,z,row['zero_interface']);metric,baseline=physical(m,b,z,row['zero_interface'],False);last_metric=dict(metric);metric['PE_change_J']+=first_metric['PE_change_J'];check(np.allclose(read(row['baseline_features'])['values'],baseline,rtol=1e-12,atol=1e-11),'independent baseline observer')
        if row['zero_interface'] is None:
            for item,actual in ((primary['initial_state'],a),(primary['retained_middle'],m),(primary['retained_endpoint'],b)):
                expected=read(item);check(actual.keys()==expected.keys() and len(actual)==150 and all(np.array_equal(actual[n],expected[n]) for n in actual),'exact150field positive-control replay')
        jvps=[x for x in row['products'] if x['kind']=='JVP'];dirs=np.asarray([x['direction'] for x in jvps]);columns=[]
        for product in jvps:
            x=read(product['arrays']);check(np.allclose(x['primal'],baseline,rtol=1e-10,atol=1e-9) and np.isfinite(x['tangent']).all(),'complete JVP primal replay');columns.append(x['tangent'])
        jac=np.stack(columns,axis=1).astype(LD);depleted=b['research_background_energy'][2:4,2:4].ravel()==0;depleted_bound=500*LD(np.finfo(float).eps)*max(1,float(np.max(abs(jac[156:172]))));check(np.all(jac[156:172][depleted]>=-depleted_bound),'final depleted-bank tangents feasible');reverse=next(x for x in row['products'] if x['kind']=='VJP');rev=read(reverse['arrays']);check(np.array_equal(rev['directions'],dirs) and np.array_equal(rev['tangents'],jac.T.astype(float)),'bound forward directions in reverse report');check(np.allclose(dirs@rev['gradient'],rev['seed'].astype(LD)@jac,rtol=crit['transpose_rtol'],atol=crit['transpose_atol']),'independent complete checkpoint contraction')
        endpoint=read(reverse['endpoint']);check(endpoint.keys()==b.keys() and all(np.array_equal(endpoint[n],b[n]) for n in b),'full150field checkpoint endpoint replay');check(all(reverse['statistics'][n]==v for n,v in primary['reverse']['required_statistics'].items()) and reverse['statistics']['reverse_compiler_options']==primary['reverse']['compiler_options'],'one-step checkpoint counts/options')
        carry=read(reverse['carry_gradient']);floating={n for n,v in a.items() if np.issubdtype(v.dtype,np.floating)};check(carry.keys()==floating and all(np.isfinite(v).all() for v in carry.values()),'all floating carry cotangents finite')
        composed=np.asarray([np.sum(carry['research_background_energy'][...,j].astype(LD)*a['maskW'][...,j])*LD(bank_ref) for j in range(3)],dtype=LD);check(np.allclose(composed,rev['gradient'],rtol=crit['transpose_rtol'],atol=crit['transpose_atol']),'independent three-interface carry pullback')
        count=jac.shape[1];pe=rho*g*np.sum((-bt*jac[:16].reshape(2,2,4,count)+bs*jac[16:32].reshape(2,2,4,count))*(volume*a['zt'].astype(LD))[...,None],axis=(0,1,2));summed=lambda lo,hi:rho*np.sum(jac[lo:hi].reshape(2,2,4,count)*(energy*wv)[...,None],axis=(0,1,2));source,total_work,heat=[summed(lo,hi) for lo,hi in ((92,108),(108,124),(124,140))];remaining=rho*LD('1e-6')*np.sum(jac[32:48].reshape(2,2,4,count)*wv[...,None],axis=(0,1,2));bg_work=rho*LD(bank_ref)*np.sum(jac[184:200].reshape(2,2,4,count)*wv[...,None],axis=(0,1,2));bg_remaining=rho*LD(bank_ref)*np.sum(jac[156:172].reshape(2,2,4,count)*wv[...,None],axis=(0,1,2));imported=jac[140:156].reshape(2,2,4,count)*(rho*energy*wv)[...,None];check(np.all(abs(imported.sum((0,1,2)))<=500*np.finfo(float).eps*np.sum(abs(imported),axis=(0,1,2))),'physical transport derivative globally conservative');empty_import=imported[:,:,1].sum((0,1));initial_bank=LD(metric['initial_TKE_J']);allocation=np.stack((pe,source,heat,remaining,empty_import,total_work-bg_work,bg_work,bg_remaining))/initial_bank
        if row['zero_interface'] is not None:
            empty=jac[156:172].reshape(4,4,count)[:,row['zero_interface']];bound=500*LD(np.finfo(float).eps)*np.maximum(1,np.max(abs(jac[156:200])));feasible=bool(np.all(empty>=-bound));all_tangent &= feasible;minimum=float(np.min(empty))
        else:feasible=None;minimum=None
        entries=[]
        for index,p in enumerate(dirs):
            for epsilon in primary['FD_scales']:
                pair={};metrics={}
                for sign in ([-1,1] if row['central'] else [1]):
                    item=next(e for e in row['evaluations'] if e['direction']==index and e['epsilon']==epsilon and e['sign']==sign);saved=read(item['arrays']);controls=z+sign*epsilon*p;aa,mid,bb=read(item['initial']),read(item['middle']),read(item['endpoint']);mm1,_=physical(aa,mid,controls,row['zero_interface']);mm,observed=physical(mid,bb,controls,row['zero_interface'],False);mm['PE_change_J']+=mm1['PE_change_J'];check(np.array_equal(saved['controls'],controls) and np.allclose(saved['features'],observed,rtol=1e-12,atol=1e-11),'independent ordinary controls and observer');pair[sign]=observed;metrics[sign]=mm
                if row['central']:fd=(pair[1]-pair[-1])/(2*LD(epsilon));metric_fd=(np.asarray([metrics[1][n] for n in SPEC['allocation_metrics']],dtype=LD)-np.asarray([metrics[-1][n] for n in SPEC['allocation_metrics']],dtype=LD))/(2*LD(epsilon)*initial_bank)
                else:fd=(pair[1]-baseline)/LD(epsilon);metric_fd=(np.asarray([metrics[1][n] for n in SPEC['allocation_metrics']],dtype=LD)-np.asarray([metric[n] for n in SPEC['allocation_metrics']],dtype=LD))/(LD(epsilon)*initial_bank)
                errors=[float(np.linalg.norm(fd[lo:hi]-jac[lo:hi,index])) for _,lo,hi in primary['feature_groups']];norms=[float(np.linalg.norm(jac[lo:hi,index])) for _,lo,hi in primary['feature_groups']];passed=[e<=crit['FD_absolute']+crit['FD_relative']*n for e,n in zip(errors,norms)];alloc_error=abs(metric_fd-allocation[:,index]);alloc_pass=alloc_error<=LD(str(crit['FD_absolute']))+LD(str(crit['FD_relative']))*abs(allocation[:,index]);all_fd=all_fd and all(passed) and bool(np.all(alloc_pass));entries.append(dict(direction=p.tolist(),epsilon=epsilon,groups_pass=passed,errors=errors,allocation_pass=alloc_pass.tolist(),allocation_errors_per_initial_physical_bank=alloc_error.astype(float).tolist()))
        case_reports.append(dict(label=row['label'],zero_interface=row['zero_interface'],first_step_physics=first_metric,last_step_physics=last_metric,baseline_allocation_metrics=metric,window_energy_residual_J=first_metric['energy_residual_J']+last_metric['energy_residual_J'],FD=entries,minimum_depleted_bank_derivative=minimum,depleted_bank_tangents_feasible=feasible,checkpoint_statistics=reverse['statistics'],maximum_transpose_error=float(np.max(abs(dirs@rev['gradient']-rev['seed'].astype(LD)@jac))),maximum_carry_composition_error=float(np.max(abs(composed-rev['gradient'])))))
    check(result['physical_pairs']==14,'all14ordinary physical pairs independently reconstructed');admit=bool(all_fd and all_tangent);result.update(status='verified',exact_depletion_products_admitted=admit,all_original_scale_feature_and_allocation_groups_pass=bool(all_fd),all_depleted_bank_tangents_feasible=bool(all_tangent),cases=case_reports,feature_group_checks=90,derived_allocation_checks=48,decision='Admit only tested local two-step V9 inward funding products across actual zero depletion and complete checkpoint contraction. The prior20step derivative is excluded; no hour/global/all-zero/multiple-empty claim.' if admit else 'Preserve the coupled product/physical failure and localize before further composition; suboperator success does not clear the complete native gate.')
try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START,scope='Local28.125sV9map from retainedstep20 through exact depletion atstep21 and post-depletionstep22. Independent inward funding increments; no differentiation of prior20steps. Independent14physicalpairs and208finalstepfeatures. PE allocation is whole-window PE change; work, source, heat and transport allocations observe the last step; reservoirs observe final time. No cumulative-work derivative, longer-window or physical-source claim.')
    OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','exact_depletion_products_admitted','physical_pairs','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
