"""Independent column equations for the one-substep K33 intervention."""
import hashlib,json,time,traceback
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'annual-prescribed-salt-wind3-neutral-counterfactual-saved-v1-specification.json';S=json.loads(SP.read_text())
OUT=B/'annual-prescribed-salt-wind3-neutral-counterfactual-saved-v1.json';assert not OUT.exists();LD=np.longdouble;EPS=np.finfo(LD).eps;START=time.perf_counter()
report=dict(status='running',model_calls=0,neutral_tracer_calls=0,AD_calls=0,GPU_calls=0,checks=0,equations=[],summaries={})
def ref(p):
    p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(i):
    assert ref(i['path'])==i;return Path(i['path'])
def load(i):
    with np.load(checked(i),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(c,n):
    report['checks']+=1;assert bool(c),n
def norm(a):return np.sqrt(np.sum(a*a,dtype=LD))
def even(a):return ((a[1]-a[0])+(a[2]-a[0]))/2
try:
    p=json.loads(checked(S['parent']).read_text());spec=json.loads(checked(p['specification']).read_text());checked(spec['producer']);check(p['status']=='measured_counterfactual' and p['neutral_tracer_calls']==10,'ten completed neutral substeps')
    guard=json.loads(checked(S['parent_guard']).read_text());check('status' not in guard and 'stop_reason' not in guard,'clean substep guard')
    replay=json.loads(checked(spec['replay']).read_text());native=json.loads(checked(spec['native']).read_text());settings=native['settings'];dt=LD(settings['dt_tracer'])
    caps=[load(next(r['stages'] for r in c['days'] if r['day']==255)) for c in replay['cases']]
    incoming=[load(next(r['arrays'] for r in c['checkpoints'] if r['day']==254)) for c in replay['cases']]
    a=incoming[0];wet=a['maskT'][2:-2,2:-2];bottom=a['kbot'][2:-2,2:-2]-1;indices=np.arange(settings['nz'])[None,None,:]
    check(np.array_equal(wet,(bottom[...,None]>=0)&(indices>=bottom[...,None])),'independent column water support')
    south=(a['yt'][2:-2]>-65)&(a['yt'][2:-2]<-30);weight=a['area_t'][2:-2,2:-2,None]*a['dzt']*wet*south[None,:,None];den=np.maximum(np.sum(weight,axis=(0,1),dtype=LD),1)
    def profile(v):return np.asarray([np.dot(v[2:-2,2:-2,k].ravel(),weight[:,:,k].ravel())/den[k] for k in range(settings['nz'])],dtype=LD)
    growth=json.loads(checked(spec['localization']).read_text());g=load(growth['evidence_arrays']);direction=g['temperature_even_K'][-1,1];direction=direction/norm(direction)
    inputs=[c['after_advection'] for c in caps];even_input=even(np.stack(inputs));outputs={v:[] for v in ('actual','frozen_K33','frozen_all')};saved={};sample_count=0;max_sample_error=LD(0)
    for e in p['evaluations']:
        ci=['baseline','plus','minus'].index(e['case']);variant=e['variant'];out=load(e['output']);saved[(ci,variant)]=out
        check(all(v.dtype==np.dtype(LD) and np.isfinite(v).all() for v in out.values()),'finite full extended equation data')
        T=even_input if variant=='even_input' else inputs[ci]
        K=caps[0]['neutral_K_33'] if variant!='actual' else caps[ci]['neutral_K_33']
        fx,fy,fz=(out[n] for n in ('flux_east','flux_north','flux_top'))
        divergence=np.zeros_like(T)
        divergence[2:-2,2:-2]=wet*((fx[2:-2,2:-2]-fx[1:-3,2:-2])/(a['cost'][None,2:-2,None]*a['dxt'][2:-2,None,None])+(fy[2:-2,2:-2]-fy[2:-2,1:-3])/(a['cost'][None,2:-2,None]*a['dyt'][None,2:-2,None]))
        divergence[:,:,0]+=a['maskT'][:,:,0]*fz[:,:,0]/a['dzt'][0]
        divergence[:,:,1:]+=a['maskT'][:,:,1:]*(fz[:,:,1:]-fz[:,:,:-1])/a['dzt'][None,None,1:]
        rhs=(T+dt*divergence)[2:-2,2:-2]
        delta=np.zeros_like(rhs);delta[:,:,:-1]=dt/a['dzw'][None,None,:-1]*K[2:-2,2:-2,:-1]
        lower=np.zeros_like(rhs);upper=np.zeros_like(rhs)
        lower[:,:,1:]=-delta[:,:,:-1]/a['dzt'][None,None,1:];upper[:,:,:-1]=-delta[:,:,:-1]/a['dzt'][None,None,:-1]
        lower=np.where(indices==bottom[...,None],LD(0),lower);diagonal=1-lower-upper
        x=out['temperature_after'][2:-2,2:-2];action=diagonal*x;scale=abs(diagonal*x)+abs(rhs)
        action[:,:,1:]+=lower[:,:,1:]*x[:,:,:-1];action[:,:,:-1]+=upper[:,:,:-1]*x[:,:,1:]
        scale[:,:,1:]+=abs(lower[:,:,1:]*x[:,:,:-1]);scale[:,:,:-1]+=abs(upper[:,:,:-1]*x[:,:,1:])
        residual=action-rhs;backward=np.max(abs(residual[wet])/np.maximum(scale[wet],np.finfo(LD).tiny))
        check(backward<=128*EPS,'independent full-column implicit residual')
        check(np.all(diagonal[wet]>0) and np.all(lower[wet]<=0) and np.all(upper[wet]<=0),'positive diagonally dominant diffusion equations')
        check(np.all(abs(diagonal[wet]+lower[wet]+upper[wet]-1)<=16*EPS*diagonal[wet]),'unit row excess for unique column solve')
        check(np.array_equal(out['temperature_after'][2:-2,2:-2][~wet],rhs[~wet]),'dry cells unchanged')
        report['equations'].append(dict(case=e['case'],variant=variant,complete_wet_values=int(wet.sum()),backward_error=float(backward)))
        if variant=='actual':check(np.array_equal(out['temperature_after'],caps[ci]['after_isopycnal']),'exact recorded actual substep')
        if variant!='even_input':outputs[variant].append(out['temperature_after'])
        for sample in e['selected_linear_samples']:
            v=load(sample['arrays']);x,rhs1=v['solution'],v['rhs'];res=np.sum(v['matrix']*x[None,:],axis=1,dtype=LD)-rhs1;scale1=np.sum(abs(v['matrix'])*abs(x)[None,:],axis=1,dtype=LD)+abs(rhs1)
            err=np.max(abs(res)/np.maximum(scale1,np.finfo(LD).tiny));check(err<=128*EPS,'independent sampled TDMA');sample_count+=1;max_sample_error=max(max_sample_error,err)
    for ci in range(3):
        for n in ('flux_east','flux_north','flux_top'):
            check(np.array_equal(saved[(ci,'actual')][n],saved[(ci,'frozen_K33')][n]),'same explicit flux/RHS under K33-only intervention')
    for variant,values in outputs.items():
        response=even(np.stack(values));increment=profile(response-even_input);signed=np.dot(increment,direction)
        report['summaries'][variant]=dict(even_increment_norm_K=str(norm(increment)),signed_increment_K=str(signed))
        expected=LD(p['summaries'][variant]['projected_increment_K']);check(abs(signed-expected)<=LD('1e-12')*(abs(expected)+LD('1e-20')),'independent signed increment')
    linear=saved[(0,'even_input')]['temperature_after'];fixed=even(np.stack(outputs['frozen_all']))
    owned=a['maskT'].copy();owned[:2]=owned[-2:]=False;owned[:,:2]=owned[:,-2:]=False
    bound=500*EPS*(sum(abs(v) for v in outputs['frozen_all'])+1)
    check(np.all(abs(linear[owned]-fixed[owned])<=bound[owned]),'full fixed-operator even-input identity')
    actual=LD(report['summaries']['actual']['signed_increment_K']);fixed=LD(report['summaries']['frozen_K33']['signed_increment_K']);fraction=fixed/actual
    report.update(status='verified_counterfactual',producer=ref(__file__),specification=ref(SP),parent=S['parent'],
                  selected_TDMA_systems=sample_count,maximum_selected_TDMA_backward_error=float(max_sample_error),
                  frozen_K33_signed_increment_remaining_fraction=str(fraction),absolute_signed_increment_removed_fraction=str(1-abs(fraction)),
                  same_explicit_fluxes_and_RHS=True,full_fixed_operator_linearity_pass=True,
                  scope='Independent finite-volume flux divergence and complete wet-column matrix action for all ten tracer evaluations, positive diffusion row-excess checks, sampled TDMA residuals and exact actual-output reproduction. K33-only intervention has identical explicit fluxes/RHS, isolating the state dependence of the implicit vertical tensor coefficient at this saved substep. It includes coefficient variation and tracer-coefficient interactions; it does not prove a globally quadratic law or quantify every contribution to the final annual remainder. No physical operator change or inference adoption.')
except Exception as error:report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({n:report.get(n) for n in ('status','seconds','summaries','frozen_K33_signed_increment_remaining_fraction','error')}),flush=True)
if report['status']!='verified_counterfactual':raise SystemExit(1)
