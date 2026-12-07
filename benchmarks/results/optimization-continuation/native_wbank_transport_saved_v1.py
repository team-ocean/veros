"""Independent full-native reconstruction of transported energy funding."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.integrate import solve_ivp

B=Path(__file__).resolve().parent
SP=B/'native-wbank-transport-saved-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'native-wbank-transport-saved-v1.json'
assert not OUT.exists()
START=time.perf_counter()
LD=np.longdouble
result=dict(status='running',checks=0,cases=[],native_pairs_checked=0,column_checks=0,linear_rhs_calls=0,native_steps=0,AD_calls=0)


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']
    return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as data:return {n:data[n] for n in data.files}


def check(value,name):
    result['checks']+=1
    assert bool(value),name


def functions(item,names,scope):
    path=checked(item)
    nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    check(len(nodes)==len(names),'frozen independent functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)


def run():
    parent=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(parent['specification']).read_text())
    checked(parent['producer']);check(parent['producer']==primary['producer'] and parent['status']=='measured' and parent['stage']=='complete' and parent['native_steps']==3 and parent['AD_calls']==0,'complete frozen native batch')
    guard=json.loads(checked(SPEC['parent_guard']).read_text());check('stop_reason' not in guard and 'status' not in guard,'clean native resource guard')
    for name in ('policy','primitive','simulation_helper','carry_helper','physical_helper'):checked(primary[name])
    for item in primary['native_sources']:checked(item)
    column_proof=json.loads(checked(primary['column_verification']).read_text());check(column_proof['status']=='verified' and column_proof['native_binding_admitted'],'independent column admission')
    column=json.loads(checked(column_proof['parent']).read_text());data=read(column['arrays'])
    column_primary=json.loads(checked(column['specification']).read_text())
    reference=json.loads(checked(primary['native_reference']).read_text());original=read(reference['initial'])
    native_audit=dict(np=np,LD=LD,check=check,checked=checked)
    functions(primary['physical_helper'],{'audit_native'},native_audit)
    column_audit=dict(np=np,LD=LD,check=check,solve_ivp=solve_ivp,result=result,SPEC=SPEC)
    functions(column_proof['producer'],{'bank_flux','audit'},column_audit)
    solver_proof=json.loads(checked(primary['solver_verification']).read_text());solver=dict(np=np,LD=LD)
    functions(solver_proof['producer'],{'matrix','solve','shear_source'},solver)
    constants={};eos=checked(column_primary['eos'])
    for node in ast.parse(eos.read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),str(eos),'eval'),{},constants)
    for label,case in zip(primary['cases'],parent['cases'],strict=True):
        check(label==case['label'],'declared case order')
        expected=next(c for c in column['cases'] if c['label']==label)
        settings=case['settings']
        check(settings['alpha_tke']==expected['alpha_tke'] and settings['dt_mom']==settings['dt_tracer']==expected['dt_seconds'],'declared native transport and clock')
        for n,v in settings.items():
            if n!='alpha_tke':check(v==reference['settings'][n],'unchanged native setting '+n)
        for key in ('runtime','versions','native_extensions','cpu_affinity'):check(case['provenance'][key]==reference['provenance'][key],'compatible runtime '+key)
        for n,digest in reference['provenance']['source_sha256'].items():check(case['provenance']['source_sha256'][n]==digest,'unchanged native source '+n)
        a,b=read(case['initial']),read(case['endpoint'])
        check(a.keys()==original.keys() and len(a)==145,'complete native input')
        ratio=data[label+'-before'][4]/data['original'][4]
        for name in a:
            expected_input=original[name]*ratio[None,None,:,None] if name=='tke' else original[name]
            check(np.array_equal(a[name],expected_input),'exact native control '+name)
        per_column=[]
        def adapter(before,after,aux,dt,geometry,settings,constants,solver,pe_bound):
            h,d,z,limit,area=geometry
            width=d.copy();width[-1]/=2
            import_rate=column_audit['bank_flux'](aux[3],aux[0],settings['alpha_tke'],h,width)
            expanded=np.vstack((aux,import_rate))
            metric=column_audit['audit'](before,after,expanded,settings['alpha_tke'],dt,h,d,z,limit,width,area,settings,constants,solver,pe_bound)
            metric['BE_heat_J']=0.
            per_column.append(metric);result['column_checks']+=1
            return metric
        summary=native_audit['audit_native'](a,b,settings,b['K_diss_v'],solver,solver['shear_source'],adapter,constants,LD(primary['PE_recovery_bound_J']))
        tau=int(b['tau'])
        errors={}
        for i,name in enumerate(('temp','salt','u','v','tke','Nsqr')):
            atol=1e-15 if name=='tke' else 1e-14 if name=='Nsqr' else 1e-11
            actual=b[name][2:4,2:4,:,tau];expected_value=data[label+'-after'][i]
            check(np.allclose(actual,expected_value,rtol=1e-11,atol=atol),'native and independent column physical state '+name)
            errors[name]=float(np.max(abs(actual-expected_value)))
        check(np.allclose(b['kappaM'][2:4,2:4],data[label+'-aux'][0],rtol=1e-11,atol=1e-15),'all four native mean Wcoefficients')
        imported=sum(LD(m['per_interface_import_J'][1]) for m in per_column)
        empty_work=sum(LD(m['per_interface_work_J'][1]) for m in per_column)
        if label=='empty-coupled':
            check(np.all(a['tke'][2:4,2:4,1,int(a['tau'])]==0) and np.all(b['tke'][2:4,2:4,1,tau]>0) and imported>0 and empty_work>0,'native imported bank funds actual empty-interface mixing')
            check(np.isclose(imported,column_proof['empty_interface_import_J'],rtol=1e-11) and np.isclose(empty_work,column_proof['empty_interface_work_J'],rtol=1e-11),'native imported funding and work match independent column')
        if label=='all-zero':check(all(np.array_equal(a[n][...,int(a['tau'])],b[n][...,tau]) for n in ('temp','salt','u','v','tke','Nsqr')) and np.all(b['kappaM']==0),'exact native all-zero absorbing control')
        result['native_pairs_checked']+=1
        result['cases'].append(dict(label=label,summary=summary,empty_interface_import_J=float(imported),empty_interface_work_J=float(empty_work),maximum_column_errors=errors))
    check(result['native_pairs_checked']==3 and result['column_checks']==12,'all native pairs and physical columns independently checked')
    result.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],
        scope='Three14.0625sfull145field native mechanism cases: mixed-empty transported bank, original no-transport and allzero. Actual Wstencil and all4mean coefficients coupled. No original native full-hour temporal gate, transported-bank AD or global adoption claim.',
        decision='Native imported energy funds the actual empty-interface mixing flux with unchanged source/root/dense/PE/complete-energy criteria. Independent column parity and zero/no-transport controls pass. Admit only a separately budgeted original-resolution native common-hour accuracy experiment, with short compiled timing admission first.')


try:
    run()
except Exception as error:
    result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START
OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:result.get(k) for k in ('status','checks','native_pairs_checked','column_checks','seconds','error')}),flush=True)
