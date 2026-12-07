"""Independent reconstruction of the weak-background-response precision diagnostic."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback
import zipfile

import numpy as np
from native_wbank_spectral_audit_v1 import spectral_reference
from scipy.optimize import brentq

ROOT=Path(__file__).resolve().parent
SP=ROOT/'native-background-weak-response-saved-v3-specification.json'
SPEC=json.loads(SP.read_text());OUT=ROOT/'native-background-weak-response-saved-v3.json'
assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,physical_pairs_checked=0,new_model_steps=0,AD_calls=0,FD=[])


def ref(path):
    path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as data:return {n:data[n] for n in data.files}


def check(value,name):
    result['checks']+=1;assert bool(value),name


def functions(item,names,scope):
    p=checked(item);nodes=[n for n in ast.walk(ast.parse(p.read_text())) if isinstance(n,ast.FunctionDef) and n.name in names]
    check(len(nodes)==len(names),'frozen independent functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),scope)


def features(state):
    t=int(state['tau']);old=int(state['taum1']);r=(slice(2,4),slice(2,4));sl=(*r,slice(None),t)
    nmid=(state['Nsqr'][2:4,2:4,:,old].astype(LD)+state['Nsqr'][2:4,2:4,:,t].astype(LD))/2
    gamma=LD(settings['c_eps'])*np.sqrt(nmid/2)
    mean=state['tke_diss'][r].astype(LD)/gamma
    k=state['kappaM'][r].astype(LD);h=state['dzt'].astype(LD)
    width=state['dzw'].astype(LD).copy();width[-1]/=2
    imported=np.zeros_like(mean)
    for i in range(3):
        flux=LD(settings['alpha_tke'])*(k[...,i]+k[...,i+1])*(mean[...,i+1]-mean[...,i])/(2*h[i+1])
        imported[...,i]+=flux/width[i];imported[...,i+1]-=flux/width[i+1]
    dt=LD(settings['dt_tracer'])
    return np.concatenate((state['temp'][sl].astype(LD).ravel(),(state['salt'][sl].astype(LD)-35).ravel(),
        (state['tke'][sl].astype(LD)/LD('1e-6')).ravel(),(state['kappaH'][r][...,:-1].astype(LD)/coefficient_reference[...,:-1]).ravel(),
        state['u'][sl].astype(LD).ravel(),state['v'][sl].astype(LD).ravel(),
        (dt*state['K_diss_v'][r].astype(LD)/energy_reference).ravel(),(dt*state['P_diss_v'][r].astype(LD)/energy_reference).ravel(),
        (dt*state['tke_diss'][r].astype(LD)/energy_reference).ravel(),(dt*imported/energy_reference).ravel(),
        (state['research_background_energy'][r].astype(LD)/background_reference).ravel(),
        (state['research_background_kappa'][r][...,:-1].astype(LD)/LD('2e-5')).ravel(),
        (dt*state['research_background_work'][r].astype(LD)/background_reference).ravel(),
        state['research_background_factor'][r].astype(LD).ravel(),
        (state['research_boundary_pe_flux'][r].astype(LD)/boundary_reference).ravel())).astype(float)


def observer_product(state,tangent):
    t=int(state['tau']);old=int(state['taum1']);r=(slice(2,4),slice(2,4));sl=(*r,slice(None),t)
    check(np.all(tangent['dzt']==0) and np.all(tangent['dzw']==0),'fixed observer geometry direction')
    nmid=(state['Nsqr'][2:4,2:4,:,old].astype(LD)+state['Nsqr'][2:4,2:4,:,t].astype(LD))/2
    dnmid=(tangent['Nsqr'][2:4,2:4,:,old].astype(LD)+tangent['Nsqr'][2:4,2:4,:,t].astype(LD))/2
    gamma=LD(settings['c_eps'])*np.sqrt(nmid/2)
    mean=state['tke_diss'][r].astype(LD)/gamma
    dmean=tangent['tke_diss'][r].astype(LD)/gamma-mean*dnmid/(2*nmid)
    k=state['kappaM'][r].astype(LD);dk=tangent['kappaM'][r].astype(LD)
    h=state['dzt'].astype(LD);width=state['dzw'].astype(LD).copy();width[-1]/=2
    derivative=np.zeros_like(mean)
    for i in range(3):
        dflux=LD(settings['alpha_tke'])*((dk[...,i]+dk[...,i+1])*(mean[...,i+1]-mean[...,i])+(k[...,i]+k[...,i+1])*(dmean[...,i+1]-dmean[...,i]))/(2*h[i+1])
        derivative[...,i]+=dflux/width[i];derivative[...,i+1]-=dflux/width[i+1]
    dt=LD(settings['dt_tracer'])
    return np.concatenate((tangent['temp'][sl].astype(LD).ravel(),tangent['salt'][sl].astype(LD).ravel(),
        (tangent['tke'][sl].astype(LD)/LD('1e-6')).ravel(),(tangent['kappaH'][r][...,:-1].astype(LD)/coefficient_reference[...,:-1]).ravel(),
        tangent['u'][sl].astype(LD).ravel(),tangent['v'][sl].astype(LD).ravel(),
        (dt*tangent['K_diss_v'][r].astype(LD)/energy_reference).ravel(),(dt*tangent['P_diss_v'][r].astype(LD)/energy_reference).ravel(),
        (dt*tangent['tke_diss'][r].astype(LD)/energy_reference).ravel(),(dt*derivative/energy_reference).ravel(),
        (tangent['research_background_energy'][r].astype(LD)/background_reference).ravel(),
        (tangent['research_background_kappa'][r][...,:-1].astype(LD)/LD('2e-5')).ravel(),
        (dt*tangent['research_background_work'][r].astype(LD)/background_reference).ravel(),
        tangent['research_background_factor'][r].astype(LD).ravel(),
        (tangent['research_boundary_pe_flux'][r].astype(LD)/boundary_reference).ravel())).astype(float)


def allocation_derivatives(initial,final,jacobian,settings,constants):
    rho,g,bt,bs=(LD(settings['rho_0']),LD(settings['grav']),LD(constants['betaT']),LD(constants['betaS']))
    h=initial['dzt'].astype(LD);width=initial['dzw'].astype(LD).copy();width[-1]/=2
    volume=initial['area_t'][2:4,2:4,None].astype(LD)*h;wvolume=initial['area_t'][2:4,2:4,None].astype(LD)*width
    t0,t1=int(initial['tau']),int(final['tau']);temp0=initial['temp'][2:4,2:4,:,t0].astype(LD)
    dt0=np.zeros((2,2,4,4),dtype=LD);dt0[...,1]=temp0-np.sum(temp0*h,axis=-1,keepdims=True)/np.sum(h)
    jt=jacobian[:16].reshape(2,2,4,4).astype(LD);js=jacobian[16:32].reshape(2,2,4,4).astype(LD);je=LD('1e-6')*jacobian[32:48].reshape(2,2,4,4).astype(LD)
    pe=g*LD(constants['rho0'])*np.sum((-bt*(jt-dt0)+bs*js)*(volume*initial['zt'].astype(LD))[...,None],axis=(0,1,2))
    bank=rho*np.sum(initial['tke'][2:4,2:4,:,t0].astype(LD)*wvolume)
    e0=np.array([bank,0,0,0],dtype=LD);e1=rho*np.sum(je*wvolume[...,None],axis=(0,1,2))
    bg0=np.zeros(4,dtype=LD);bg0[3]=rho*np.sum(initial['research_background_energy'][2:4,2:4].astype(LD)*wvolume)
    bg1=rho*background_reference*np.sum(jacobian[156:172].reshape(2,2,4,4).astype(LD)*wvolume[...,None],axis=(0,1,2));bgwork=bg0-bg1
    ke0=np.zeros(4,dtype=LD);ke1=np.zeros(4,dtype=LD)
    for name,grid,lo,hi in (('u','U',60,76),('v','V',76,92)):
        weight=initial['area_'+name][2:4,2:4,None].astype(LD)*h*initial['mask'+grid][2:4,2:4]
        old=initial[name][2:4,2:4,:,t0].astype(LD);new=final[name][2:4,2:4,:,t1].astype(LD)
        if name=='u':ke0[2]=rho*np.sum(old**2*weight)
        ke1+=rho*np.sum(new[...,None]*jacobian[lo:hi].reshape(2,2,4,4).astype(LD)*weight[...,None],axis=(0,1,2))
    source=ke0-ke1;physical_work=pe-bgwork;heat=e0+source-physical_work-e1
    return np.stack((pe,source,heat,e1,physical_work,bgwork,bg1))/bank,bank


def dot(first,second):
    check(first.keys()==second.keys(),'complete floating carry contraction schema')
    return float(sum(np.sum(first[n].astype(LD)*second[n].astype(LD),dtype=LD) for n in first))


def run():
    global settings,energy_reference,coefficient_reference,background_reference,boundary_reference
    parent=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(parent['specification']).read_text())
    check(parent['status']=='measured' and parent['ordinary_FD_steps']==512 and parent['ordinary_FD_responses']==2,'complete two-trajectory diagnostic')
    checked(primary['producer']);check(parent['producer']==primary['producer'],'frozen diagnostic producer')
    guard=json.loads(checked(SPEC['parent_guard']).read_text());check('status' not in guard and 'stop_reason' not in guard,'clean resource guard')
    for item in primary['native_sources']:checked(item)
    for name in ('policy','primitive','simulation_helper','response_helper','control_family_helper','physical_helper'):checked(primary[name])
    original_proof=json.loads(checked(primary['hour_product_verification']).read_text())
    check(original_proof['status']=='verified' and not original_proof['complete_hour_derivative_gate_passes'],'original failed gate retained')
    original=json.loads(checked(original_proof['parent']).read_text());initial=read(original['initial']);settings=parent['settings']
    check(settings==original['settings'],'unchanged physics settings')
    check(all(parent['provenance'][k]==v for k,v in original['provenance'].items() if k!='source_snapshot'),'unchanged runtime and source hashes')
    archives=[]
    for provenance in (parent['provenance'],original['provenance']):
        with zipfile.ZipFile(provenance['source_snapshot']) as archive:archives.append({name:hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()})
    check(archives[0]==archives[1] and len(archives[0])==142,'identical142source archive member contents')
    normalization=read(parent['normalization']);check(parent['normalization']==original['normalization'],'unchanged observer scales')
    energy_reference=normalization['energy'].astype(LD);coefficient_reference=normalization['coefficient'].astype(LD)
    background_reference=LD(normalization['background']);boundary_reference=normalization['boundary'].astype(LD)
    products=read(original['native_products']);jacobian=products['jacobian']
    calibration=json.loads(checked(primary['oracle_verification']).read_text());check(calibration['status']=='verified','independent physics oracle')
    cal_spec=json.loads(checked(calibration['specification']).read_text());solver=dict(np=np,LD=LD)
    functions(cal_spec['solver_helper'],{'matrix','solve','shear_source'},solver);functions(cal_spec['column_helper'],{'bank_flux'},solver)
    constants={}
    eos=cal_spec['eos']
    for node in ast.parse(checked(eos).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),eos['path'],'eval'),{},constants)
    physics_scope=dict(np=np,LD=LD,check=check,brentq=brentq,spectral_reference=spectral_reference)
    functions(primary['physical_helper'],{'audit_pair'},physics_scope)
    control_scope=dict(np=np,LD=LD,constants=constants,baseline_a=initial,check=check)
    functions(primary['control_family_helper'],{'controlled_family'},control_scope)
    sample=parent['FD'][0];check(sample['control']==3 and sample['epsilon']==.01 and len(parent['FD'])==1,'single declared diagnostic scale')
    observations=[];allocations=[]
    bank=LD(settings['rho_0'])*np.sum(initial['tke'][2:4,2:4,:,int(initial['tau'])].astype(LD)*initial['area_t'][2:4,2:4,None].astype(LD)*np.r_[initial['dzw'][:-1],initial['dzw'][-1]/2].astype(LD))
    for response in sample['responses']:
        a=read(response['initial']);last=response['initial'];sums=np.zeros(5,dtype=LD)
        control_scope['controlled_family'](a,np.eye(4)[3]*.01*response['sign'])
        rows=[json.loads(line) for line in checked(response['journal']).read_text().splitlines()]
        check(len(rows)==256,'complete diagnostic journal')
        for index,row in enumerate(rows):
            check(row['step']==index+1 and row['input']==last,'ordered diagnostic chain');b=read(row['endpoint'])
            p=physics_scope['audit_pair'](a,b,settings,dict(label='hour-response',surface_temperature_flux=float(a['forc_temp_surface'][2,2])),primary['physical_criteria'],solver,constants)
            for name,value in row['physical'].items():
                if isinstance(value,(int,float)):check(np.allclose(value,p[name],rtol=1e-12,atol=1e-6),'independent physical metric '+name)
                else:check(value==p[name],'independent physical metadata '+name)
            sums+=np.array([p['PE_change_J']-p['boundary_PE_input_J'],p['physical_shear_J'],p['heat_J'],p['physical_work_J'],p['background_work_J']],dtype=LD)
            result['physical_pairs_checked']+=1;a=b;last=row['endpoint']
        check(last==response['endpoint'],'exact diagnostic endpoint')
        obs=features(a);check(np.allclose(obs,response['features'],rtol=1e-12,atol=1e-11),'independent diagnostic features')
        observations.append(obs);allocations.append(np.array([sums[0],sums[1],sums[2],p['remaining_TKE_J'],sums[3],sums[4],p['remaining_background_J']],dtype=LD)/bank)
    fd=(observations[0]-observations[1])/.02;bounds=[(lo,hi) for _,lo,hi in primary['feature_groups']]
    errors=[float(np.linalg.norm(fd[lo:hi]-jacobian[lo:hi,3])) for lo,hi in bounds];norms=[float(np.linalg.norm(jacobian[lo:hi,3])) for lo,hi in bounds]
    passes=[error<=1e-8+.002*norm for error,norm in zip(errors,norms)]
    check(passes==sample['groups_pass'],'independent diagnostic decisions')
    allocation_fd=(allocations[0]-allocations[1])/LD('.02');allocation_ad=np.array(original_proof['allocation_derivatives_per_initial_bank'],dtype=LD)[:,3]
    allocation_errors=abs(allocation_fd-allocation_ad);allocation_pass=allocation_errors<=LD('1e-8')+LD('.002')*abs(allocation_ad)
    old=[r for r in original['FD'] if r['control']==3];check(len(old)==2 and all(not r['groups_pass'][2] for r in old),'both original TKE failures unchanged')
    diagnostic=passes[2] and all(errors[2]<.5*r['errors'][2] for r in old)
    check(result['physical_pairs_checked']==512,'all512diagnostic physical pairs')
    result.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],original_gate_passes=False,
                  diagnostic_supports_precision_limitation=diagnostic,errors=errors,norms=norms,groups_pass=passes,
                  allocation_FD_per_initial_bank=np.asarray(allocation_fd,dtype=float).tolist(),allocation_errors_per_initial_bank=np.asarray(allocation_errors,dtype=float).tolist(),allocation_pass=allocation_pass.tolist(),
                  original_TKE_errors=[dict(epsilon=r['epsilon'],error=r['errors'][2],budget=1e-8+.002*r['norms'][2]) for r in old],
                  diagnostic_TKE_error=errors[2],diagnostic_TKE_relative_error=errors[2]/norms[2],error_ratio_to_originals=[errors[2]/r['errors'][2] for r in old],
                  decision=('The separately declared1percent diagnostic reduces weak TKE disagreement below the unchanged numerical budget and below half both original errors, supporting precision-limited ordinary differences. It does not establish the exact error source or clear the original two-scale gate.' if diagnostic else 'The diagnostic does not support the declared precision-limitation discriminator; independent tangent/solver analysis remains needed. Original gate remains failed.'))


try:
    run()
except Exception as error:
    result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START
OUT.write_text(json.dumps(result,indent=2,default=lambda value:value.item())+'\n')
print(json.dumps({k:result.get(k) for k in ('status','physical_pairs_checked','seconds','error')}),flush=True)
if result['status']!='verified':raise SystemExit(1)
