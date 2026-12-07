"""One independent full-input tangent comparison, no new model or AD calls."""
from pathlib import Path
import hashlib,json,time,traceback,sys
import numpy as np
sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps')
import mpmath as mp
from eos5_fullinput_variation_reference_v1 import reference
B=Path(__file__).resolve().parent;SP=B/'eos5-fullinput-reference-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-fullinput-reference-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',checks=[],MP_variational_references=0,JAX_calls=0,AD_calls=0,CN_solves=0,EOS_calls=0,root_evaluations=0,native_steps=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def arrays(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
try:
 checked(SPEC['producer']);checked(SPEC['reference']);dependency=load(SPEC['dependency']);check(mp.__version__==dependency['version'] and all(hashlib.sha256((Path(dependency['root'])/n).read_bytes()).hexdigest()==h for n,h in dependency['source_sha256'].items()),'frozen80digitdependency');accepted=load(SPEC['accepted_reverse']);check(accepted['continuous_event_reverse_interface_verified'],'acceptedreversecase');rspec=load(accepted['specification']);parent=load(rspec['compiled_primal']);args=arrays(parent['compiled_inputs']);derivative=load(rspec['accepted_derivative']);primal=arrays(derivative['primal']);actual=arrays(accepted['tangent']);reverse=arrays(accepted['reverse']);report['MP_variational_references']=1;save();expected=reference(args,rspec['direction_coefficients'],primal);p=OUT/'reference.npz';np.savez_compressed(p,**expected);report['fields']=ref(p);comparisons=[]
 for key in ('end','mean','mean_mu','mean_kh','heat'):
  exact=[mp.mpf(str(x)) for x in expected[key]];error=[abs(mp.mpf(float(actual[key][j]))-exact[j]) for j in range(len(exact))];tolerance=[mp.mpf('1e-16')+mp.mpf('1e-11')*abs(x) for x in exact];comparisons.append(dict(moment=key,passed=all(x<=y for x,y in zip(error,tolerance)),maximum_absolute_error=float(max(error)),maximum_original_tolerance_fraction=float(max(x/y for x,y in zip(error,tolerance)))))
 report['original_moment_comparisons']=comparisons;save();check(all(x['passed'] for x in comparisons),'originalindependentfullinputtangentmoments');source_spec=load(parent['specification']);coarse=load(source_spec['coarse_result']);base=arrays(coarse['accepted_root']);profile=arrays(coarse['selected_column']['profiles']);settings=load(source_spec['historical_parent'])['response_settings'];L=np.longdouble;width=base['d'].astype(L).copy();width[-1]/=2;weight=np.asarray(L(settings['rho_0'])*L(profile['area_t'])*width*L(float(args['total']*args['ratio']))*args['N'].astype(L),dtype=float);workref=sum(mp.mpf(str(x))*mp.mpf(float(w)) for x,w in zip(expected['mean_kh'],weight));names=('N','Q','M','bg','fraction','ratio','energy','previous','h','eke_rate','total','ck','ce','mxl_min','mu_floor','mu_max');workreverse=sum(sum(mp.mpf(float(g))*mp.mpf(float(v))*mp.mpf(float(c)) for g,v in zip(reverse[k].ravel(),args[k].ravel())) for k,c in zip(names,rspec['direction_coefficients']));report.update(independent_work_J=float(workref),reverse_work_error_J=float(workreverse-workref));save();check(abs(workreverse-workref)<=mp.mpf('.01'),'originalindependentfullinputreverseworkprecision');report.update(status='verified',independent_fullinput_variation_verified=True,scope='Oneunchangedmixedpreparedinputdirection. Independent80digitaugmentedlinearvariationalequationswithmanualnativecoefficientchainrules;noJAX/ADorfinitedifferenceoracle. Endpointandfourmomentfamilyderivativespassoriginalmomentcriteria;reverseworkwithin.01J. Observedraw>epsilonbranchesonly,eventsassumedcontinuous/transverseaspreviouslychecked. Nocoupledroot/EOS/carry/globalorinferenceclaim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','independent_fullinput_variation_verified','reverse_work_error_J','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
