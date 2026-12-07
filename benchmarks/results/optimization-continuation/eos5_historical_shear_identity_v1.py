"""Interpret stored friction against the independent preceding CN shear."""
from pathlib import Path
import json,hashlib,time,traceback,sys,ast
import numpy as np
sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps')
import mpmath as mp
from eos5_column_reference_v2 import exact
mp.mp.dps=80
B=Path(__file__).resolve().parent;SP=B/'eos5-historical-shear-identity-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-historical-shear-identity-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',checks=[],comparisons=[],new_roots=0,new_native_calls=0,new_trajectories=0,new_AD=0,new_pressure_integrals=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def arrays(v):
 with np.load(checked(v),allow_pickle=False) as z:return {k:z[k] for k in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def snapshot(name,values):p=OUT/(name+'.npz');np.savez_compressed(p,**values);return ref(p)
try:
 checked(SPEC['producer'])
 for v in SPEC['sources']:checked(v)
 initial=load(SPEC['initial_interpretation']);endpoints=load(SPEC['endpoint_comparison']);root=load(SPEC['candidate_root']);check(initial['historical_shear_interpretation_verified'] and endpoints['historical_shear_interval_comparison_verified'] and not endpoints['historical_shear_changes_mixing_on_saved_interval'],'completedpointwiseinterpretation');host=arrays(root['inputs']);out=arrays(root['accepted']);event=arrays(root['accepted_event']);count=int(event['segment_count']);n=len(host['h']);check(int(event['status'])==0 and bool(event['continuous_branch_certified']) and count==3 and n==14,'certifiedsavedcandidateinterval');M=[mp.mpf(str(x)) for x in arrays(initial['historical_shear'])['shear']];Pr=[max(1,min(10,exact(6.6)*exact(out['N'][j])/max(M[j],exact(1e-12)))) for j in range(n)];check(all(x in (1,10) for x in Pr),'historicalPrandtlisonclampedbranches');rows=event['segment_Pr'][:count];constant=all(exact(rows[i,j])==Pr[j] for i in range(count) for j in range(n));report['historical_Pr']=list(map(float,Pr));report['recorded_segment_Pr']=rows.tolist();report['same_clamped_branch_every_segment']=bool(constant)
 def symbol(p,name):return ast.dump(next(x for x in ast.parse(Path(p).read_text()).body if isinstance(x,ast.FunctionDef) and x.name==name))
 before=SPEC['legacy_propagation_source'];live=SPEC['live_propagation_source'];check(symbol(checked(before),'_propagate')==symbol(checked(live),'_propagate'),'propagationbodyunchangedforcertificatereuse');candidate=checked(SPEC['candidate_event_source']).read_text();check('no_upward' in candidate and 'lower_resolved' in candidate and 'continuous_branch_certified=status == 0' in candidate,'recordedcertificateownsbranchconfinement');check(root['physical']['relative_mapping_error']<=1e-13 and root['physical']['event_gap']<=1e-13 and root['full_law_ODEs']==2,'independentphysicaleventandfulllawreferences')
 if constant:
  report.update(status='verified',stage='complete',historical_shear_interval_identity_verified=True,identity_argument='On each interval the saved certificate confines every energy coordinate to its recorded constitutive branch, up to the retained event tolerance. The recorded Prandtl branch is 1 or 10 and equals the independently reconstructed historical-shear Prandtl number at every node. Thus both laws use the same raw-viscosity/Prandtl thermal function throughout each visited branch. Background funding applies the same function to that identical raw thermal rate. Viscosity, heat, transport, supplied power and incoming energy are unchanged. The piecewise affine energy equations and all integrated moments coincide on the accepted interval. This uses the existing independent event and full-law checks; no second physical integration is needed.',physical_interpretation='The current-viscosity diagnostic is not an exact reconstruction of preceding shear in this active-column state. Its thermal mixing nevertheless agrees with use of the recorded preceding shear because Prandtl limits suppress that distinction throughout the verified interval.',decision='No changed-law physical root is needed for this interval. Retain the surrogate interpretation; broader adoption needs evidence where this clipping equivalence is absent.',scope='Oneacceptedactive-columnconditional900s43200sintervalwithfrozenpreparedcoefficientsandactualincominghistory. Thisdoesnotassertcontinuous-shearrecovery,identityforotherstates/controls,higherresolutionorbroaderphysicaladoption.')
 else:report.update(status='verified',stage='complete',historical_shear_interval_identity_verified=False,decision='Some visited branch is not the identical historical clamp; pointwise agreement is insufficient. Admit one fixed-state historical-shear conditional comparison before extending interpretation.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','historical_shear_interval_identity_verified','same_clamped_branch_every_segment','historical_Pr','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
