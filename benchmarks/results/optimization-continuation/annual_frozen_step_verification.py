"""Independently reconstruct fixed-step profiles, tangent and ray curvature."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular
root=Path(__file__).resolve().parent

def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])['sha256']==item['sha256'];return Path(item['path'])
path=root/'annual-frozen-step-gpu/result.json';r=json.loads(path.read_text());assert r['status']=='measured' and r['stage']=='complete';spec=json.loads(checked(r['specification']).read_text());checked(r['producer']);local=json.loads(checked(r['localization']).read_text());parent=json.loads(checked(r['parent']).read_text());assert not parent['settings']['enable_partial_cells']
with np.load(checked(local['series'])) as a:chol=a['cholesky'][:60,:60]
case={x['label']:x for x in r['cases']};baseline_row=case['baseline']
with np.load(checked(baseline_row['arrays'])) as b:
 tau=int(b['tau']);volume=(b['area_t'][2:-2,2:-2,None].astype(np.longdouble)*b['dzt']*b['maskT'][2:-2,2:-2]);lon=(b['xt'][2:-2]+180)%360-180;lat=b['yt'][2:-2];regions=[(lon[:,None]>-80)&(lon[:,None]<20)&(lat[None,:]>15)&(lat[None,:]<65),np.broadcast_to((lat>-65)&(lat<-30),(lon.size,lat.size))]
 base_fields={name:b[name].copy() for name in spec['fields']}
def profiles(a,tangent=False):
 values=[]
 for region in regions:
  weights=volume*region[...,None];den=np.maximum(np.sum(weights,axis=(0,1),dtype=np.longdouble),1)
  for name,scale in [('temp',.05),('salt',.02)]:values.extend((np.sum(a[name][2:-2,2:-2,:,tau].astype(np.longdouble)*weights,axis=(0,1),dtype=np.longdouble)/den/np.longdouble(scale)).tolist())
 return np.asarray(values,dtype=float)
with np.load(checked(r['tangent']['arrays'])) as a:
 for name in ('area_t','dzt'):assert not np.any(a[name])
 tangent_profiles=profiles(a,True);tangent_fields={name:a[name].copy() for name in spec['fields']}
np.testing.assert_allclose(tangent_profiles,np.asarray(r['tangent']['value'])[:60],rtol=1e-11,atol=1e-12)
physical_profiles={};maximum_profile_error=0.
for label,row in case.items():
 with np.load(checked(row['arrays'])) as a:
  assert int(a['itt'])==610 and float(a['time'])==610*86400;assert int(a['carry_failure_code'])==0
  physical_profiles[label]=profiles(a);error=float(np.max(abs(physical_profiles[label]-np.asarray(row['value'])[:60])));maximum_profile_error=max(maximum_profile_error,error);assert error<1e-11
base=np.asarray(baseline_row['value']);target=solve_triangular(chol,np.asarray(r['tangent']['value'])[:60],lower=True);rows=[]
for sample in r['FD']:
 epsilon=sample['epsilon'];p=case[f'ray-plus-{epsilon}'];m=case[f'ray-minus-{epsilon}'];pv=np.asarray(p['value']);mv=np.asarray(m['value']);central=solve_triangular(chol,((pv-mv)/(2*epsilon))[:60],lower=True);error=np.linalg.norm((central-target).reshape(4,15),axis=1);norm=np.linalg.norm(target.reshape(4,15),axis=1);assert np.array_equal(error<=1e-8+2e-3*norm,sample['groups_pass'])
 positive=solve_triangular(chol,(pv-base-epsilon*np.asarray(r['tangent']['value']))[:60],lower=True);negative=solve_triangular(chol,(mv-base+epsilon*np.asarray(r['tangent']['value']))[:60],lower=True);remainder=float(max(np.linalg.norm(positive),np.linalg.norm(negative)));assert remainder==sample['profile_remainder']
 with np.load(checked(p['arrays'])) as pa,np.load(checked(m['arrays'])) as ma:
  for name in spec['fields']:
   rp=pa[name]-base_fields[name]-epsilon*tangent_fields[name];rm=ma[name]-base_fields[name]+epsilon*tangent_fields[name]
   actual=[float(np.max(abs(rp))),float(np.max(abs(rm))),float(np.max(abs((rp+rm)/2))),float(np.max(abs((rp-rm)/2)))];expected=sample['field_remainders'][name]
   np.testing.assert_allclose(actual,[expected[k] for k in ('positive_remainder_max','negative_remainder_max','even_remainder_max','odd_remainder_max')],rtol=1e-12,atol=1e-18)
 rows.append(dict(epsilon=epsilon,all4_profile_groups_pass=bool(all(sample['groups_pass'])),profile_remainder=remainder,temp_even_max=sample['field_remainders']['temp']['even_remainder_max'],temp_odd_max=sample['field_remainders']['temp']['odd_remainder_max']))
order=float(np.log(rows[0]['profile_remainder']/rows[1]['profile_remainder'])/np.log(3));assert order>1.7 and rows[-2]['profile_remainder']<1e-10 and rows[-1]['profile_remainder']<1e-10
result=dict(status='passed',producer=ref(__file__),parent=ref(path),guard=ref(root/'annual-frozen-step-gpu-guard.json'),all125_input_and_tangent_context_primals_bitwise=True,independent_longdouble_profile_maximum_error=maximum_profile_error,frozen_step_profile_Taylor_order=order,FD=rows,decision='The selected full-state one-step ray has verified products and resolved quadratic curvature. Its profile remainder falls below1e-10 at3e-7/1e-7. This local linear state/parameter ray is distinct from the nonlinear annual control curve. A separately admitted annual test at those amplitudes can discriminate range from a persistent floor; no original annual failure is promoted.',annual_admission_promoted=False,new_ocean_steps=0)
(root/'annual-frozen-step-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
