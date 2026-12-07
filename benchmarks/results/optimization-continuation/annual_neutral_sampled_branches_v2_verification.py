"""Reconstruct packed active sets and bound the fixed horizontal diffusion arm."""
import ast,copy,hashlib,json,math
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent

def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])['sha256']==item['sha256'];return Path(item['path'])
p=root/'annual-neutral-sampled-branches-cpu/result.json';r=json.loads(p.read_text());assert r['status']=='measured' and r['source_neutral_evaluations']==9;checked(r['producer']);spec=json.loads(checked(r['specification']).read_text());local=json.loads(checked(r['localization']).read_text());parent=json.loads(checked(local['parent']).read_text());sources=[checked(x) for x in r['sources']]
original=next(x for x in ast.parse(sources[1].read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='isoneutral_diffusion_pre');observer=next(x for x in ast.parse(sources[2].read_text()).body if isinstance(x,ast.FunctionDef) and x.name==original.name)
class Restore(ast.NodeTransformer):
 def visit_Call(self,node):
  if isinstance(node.func,ast.Name) and node.func.id in ('capture_slope','capture_maximum'):
   node.func=ast.Name(id='neutral_slope',ctx=ast.Load()) if node.func.id=='capture_slope' else ast.Attribute(value=ast.Name(id='npx',ctx=ast.Load()),attr='maximum',ctx=ast.Load());node.keywords=[x for x in node.keywords if x.arg!='wet']
  return self.generic_visit(node)
restored=Restore().visit(copy.deepcopy(observer));restored.decorator_list=original.decorator_list;assert ast.dump(restored)==ast.dump(original)
rows=[]
for frame in r['frames']:
 with np.load(checked(frame['arrays'])) as a:
  ns=int(a['slope_count']);nm=int(a['maximum_count']);assert ns==sum(np.prod(x) for x in a['slope_shapes']) and nm==sum(np.prod(x) for x in a['maximum_shapes'])
  def mask(label,name,count):return np.unpackbits(a[label+'_'+name],count=count).astype(bool)
  base={name:mask('baseline',name,ns) for name in ('wet','stable','horizontal_positive','horizontal_negative','horizontal_zero')};bmax=mask('baseline','maximum_wet',nm);barm=mask('baseline','maximum_floor_arm',nm)
  for sample in frame['comparisons']:
   label=sample['label'];wet=mask(label,'wet',ns);stable=mask(label,'stable',ns);sign=[mask(label,key,ns) for key in ('horizontal_negative','horizontal_zero','horizontal_positive')];assert np.all(np.sum(np.stack(sign),axis=0)==1)
   bsign=base['horizontal_positive'].astype(int)-base['horizontal_negative'].astype(int);current=sign[2].astype(int)-sign[0].astype(int);changed=(current!=bsign)&wet&base['wet']&stable&base['stable'];assert changed.sum()==sample['wet_stable_horizontal_sign_changes']==0
   mwet=mask(label,'maximum_wet',nm);arms=[mask(label,key,nm) for key in ('maximum_floor_arm','maximum_tapered_arm','maximum_tie')];assert np.all(np.sum(np.stack(arms),axis=0)==1);assert np.sum((arms[0]!=barm)&mwet&bmax)==sample['wet_maximum_arm_changes']==0
   counts=[int(np.sum(x&mwet)) for x in arms];assert counts==[209002,0,0];assert counts==[sample['wet_maximum_'+x+'_count'] for x in ('floor','tapered','tie')]
  rows.append(dict(input_step=frame['input_step'],wet_maximum_stencils=209002,all_perturbed_sign_and_arm_changes=0))
settings=parent['settings'];assert not settings['enable_eke'];assert settings['K_iso_0']==settings['K_iso_steep']==1000.;assert settings['iso_slopec']==.001 and settings['iso_dslope']==.004
# Bound follows directly from monotonic tanh and abs(s)>=0. It holds at
# every finite slope, including horizontal-sign changes, in this exact model.
taper_max=.5*(1+math.tanh(settings['iso_slopec']/settings['iso_dslope']));maximum_tapered=settings['K_iso_0']*taper_max;assert maximum_tapered<settings['K_iso_steep']
eke=Path('veros/core/eke.py');assert ref(eke)['sha256']==parent['provenance']['source_sha256'][str(eke)];tree=ast.parse(eke.read_text());function=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='set_eke_diffusivities_kernel');assert "vs.get('control_K_iso_0', settings.K_iso_0)" in ast.unparse(function)
for frame in local['snapshots']:
 with np.load(checked(frame['arrays'])) as a:
  for label in ('baseline','plus','minus'):assert float(a[label+'_parameter_K_iso_0'])==1000 and np.all(a[label+'_K_iso']==1000)
result=dict(status='passed',producer=ref(__file__),parent=ref(p),guard=ref(root/'annual-neutral-sampled-branches-cpu-guard.json'),restored_original_numerical_AST_identical=True,samples=rows,analytic_bound=dict(maximum_taper=taper_max,maximum_tapered_diffusivity_m2_s=maximum_tapered,constant_floor_m2_s=1000.,strict_margin_m2_s=1000-maximum_tapered,source=ref(eke),scope='EKE disabled and vertical-only control with unchanged K_iso_0=1000. Native assignment fills K_iso at every step. For every finite slope taper<=taper(0), so both K11/K22 maximum arms are globally fixed in this response. This does not cover larger isopycnal controls or infer native coefficient identity.'),horizontal_sign_scope='Only the three archived inputs. No whole-year sign exclusion.',model_steps=0,AD_calls=0,annual_admission_promoted=False,decision='The sampled omitted sign switches are absent, and a separate analytic bound excludes the K11/K22 maximum-arm switch throughout this exact vertical-control response. The annual Taylor failure remains unresolved; no additional branch-schedule integration is justified by these masks.')
(root/'annual-neutral-sampled-branches-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
