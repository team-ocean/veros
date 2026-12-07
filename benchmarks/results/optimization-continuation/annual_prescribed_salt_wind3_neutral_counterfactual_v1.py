"""Isolate coefficient dependence in one saved isopycnal temperature substep."""
import ast,copy,hashlib,json,os,time,traceback,zipfile
from pathlib import Path
try:
    import mpi4py
except ImportError:
    pass
else:
    mpi4py.rc.initialize=False
os.environ.update(VEROS_BACKEND='numpy',VEROS_DEVICE='cpu',VEROS_FLOAT_TYPE='float64')
import numpy as np
from annual_extended_native_reference_v2 import ReferenceSolvers,restore_model,install_extended_solvers,LD
B=Path(__file__).resolve().parent;R=B.parents[2];SP=B/'annual-prescribed-salt-wind3-neutral-counterfactual-v1-specification.json';S=json.loads(SP.read_text())
OUT=B/'annual-prescribed-salt-wind3-neutral-counterfactual-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter()
report=dict(status='running',stage='admission',native_calls_requested=0,native_calls_completed=0,neutral_tracer_calls=0,AD_calls=0,GPU_calls=0,saved_bytes=0,checks=0,evaluations=[])
boilerplate=Path(S['boilerplate']['path']);assert hashlib.sha256(boilerplate.read_bytes()).hexdigest()==S['boilerplate']['sha256']
names={'ref','checked','check','scalar','save','arrays','load','payload','functions'}
nodes=[copy.deepcopy(n) for n in ast.parse(boilerplate.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
assert len(nodes)==len(names)
exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(boilerplate),'exec'),globals())
report.update(producer=ref(__file__),specification=ref(SP));save()
try:
    proof=json.loads(checked(S['verification']).read_text());check(proof['status']=='verified_burst','verified actual stages/neutral operands')
    replay=json.loads(checked(S['replay']).read_text());native=json.loads(checked(S['native']).read_text())
    original=json.loads(checked(S['annual_parent']).read_text());template=json.loads(checked(S['template']).read_text())
    settings,config,frame=native['settings'],original['config'],template['original_day_one_frame']
    for n,h in original['provenance']['source_sha256'].items():
        if n.startswith('veros/'):
            check(ref(R/n)['sha256']==h,'same core '+n)
    checked(S['helper'])
    from importlib import metadata
    versions={n:metadata.version(n) for n in ('jax','jaxlib','numpy','scipy')}
    check(versions==native['runtime']['versions'],'same numerical versions')
    from veros import runtime_settings
    runtime_settings.update(backend='numpy',device='cpu',float_type='float64',linear_solver='scipy',diskless_mode=True,mpi_comm=None)
    from veros.core.isoneutral.diffusion import isoneutral_diffusion_tracer
    coefficient_names=('K_11','K_22','K_33','Ai_ez','Ai_nz','Ai_bx','Ai_by')
    captures=[load(next(x['stages'] for x in c['days'] if x['day']==255)) for c in replay['cases']]
    incoming=[load(next(x['arrays'] for x in c['checkpoints'] if x['day']==254)) for c in replay['cases']]
    tr_inputs=[]
    for a,cap in zip(incoming,captures):
        tr=a['temp'].copy();tr[...,int(a['taup1'])]=cap['after_advection'];tr_inputs.append(tr)
        check(np.array_equal(tr[...,int(a['tau'])],cap['before']),'exact incoming current tracer')
    even_input=((tr_inputs[1]-tr_inputs[0])+(tr_inputs[2]-tr_inputs[0]))/2
    geometry=incoming[0];volume=geometry['area_t'][2:-2,2:-2,None]*geometry['dzt']*geometry['maskT'][2:-2,2:-2]
    lat=geometry['yt'][2:-2];south=(lat>-65)&(lat<-30);weights=volume*south[None,:,None];den=np.maximum(np.sum(weights,axis=(0,1),dtype=LD),1)
    def project(a):return np.sum(a[2:-2,2:-2]*weights,axis=(0,1),dtype=LD)/den
    def norm(a):return np.sqrt(np.sum(a*a,dtype=LD))
    growth=json.loads(checked(S['localization']).read_text());g=load(growth['evidence_arrays']);direction=g['temperature_even_K'][-1,1];direction=direction/norm(direction)
    outputs={variant:[] for variant in ('actual','frozen_K33','frozen_all')}
    even_output=None
    for ci,(case,a,cap,tr) in enumerate(zip(replay['cases'],incoming,captures,tr_inputs)):
        solvers=ReferenceSolvers(checked(S['GPU_operator']));island=install_extended_solvers(solvers)
        model,observer,callback=restore_model(checked(frame['arrays']),'baseline',frame,settings,config,solvers,LD);state=model.state
        check(payload(state).keys()==a.keys() and len(a)==172,'full incoming schema')
        with state.variables.unlock():
            state.variables.update({n:a[n].copy() for n in state.variables.fields()})
        for name,d in state.diagnostics.items():
            if name!='snapshot' and getattr(d,'variables',None) is not None:
                with d.variables.unlock():d.variables.update({n:a['diagnostic_'+name+'_'+n].copy() for n in d.variables.fields()})
        for n in ('failure_code','failed_iteration'):setattr(state,'_reference_'+n,a['carry_'+n].copy())
        check(all(np.array_equal(np.asarray(v),a[n]) and np.asarray(v).dtype==a[n].dtype for n,v in payload(state).items()),'lossless full restart')
        state._settings=state.settings._with_parameters({n:v.astype(LD) for n,v in load(case['parameters']).items()})
        for variant in ('actual','frozen_K33','frozen_all')+ (('even_input',) if ci==0 else ()):
            coefficients={n:(captures[0] if variant in ('frozen_all','even_input') or (variant=='frozen_K33' and n=='K_33') else cap)['neutral_'+n] for n in coefficient_names}
            with state.variables.unlock():
                state.variables.update(coefficients)
            supplied=even_input if variant=='even_input' else tr
            check(report['neutral_tracer_calls']<10,'ten neutral substep call cap')
            result=isoneutral_diffusion_tracer(state,supplied,np.zeros_like(state.variables.dtemp_iso),iso=True,skew=False)
            report['neutral_tracer_calls']+=1
            after=np.asarray(result[0])[...,int(state.variables.taup1)]
            check(after.dtype==np.dtype(LD) and np.isfinite(after).all(),'finite extended counterfactual')
            if variant=='actual':
                check(np.array_equal(after,cap['after_isopycnal']),'exact numerical actual isopycnal reproduction')
            if variant=='even_input':even_output=after.copy()
            else:outputs[variant].append(after.copy())
            samples=[]
            for i,v in enumerate(solvers.samples):
                check(v['kind']=='TDMA','only tracer TDMA used')
                samples.append(dict(kind=v['kind'],arrays=arrays(case['label']+'-'+variant+'-linear-'+str(i),{n:x for n,x in v.items() if n!='kind'})))
            check(len(solvers.records)==1 and solvers.records[0]['kind']=='TDMA','one implicit TDMA per tracer substep')
            monitor=solvers.records[0];check(monitor['minimum_pivot']>0 and monitor['componentwise_backward_error']<=128*np.finfo(LD).eps,'full TDMA runtime backward bound')
            evaluation=dict(case=case['label'],variant=variant,output=arrays(case['label']+'-'+variant,dict(temperature_after=after,flux_east=result[2],flux_north=result[3],flux_top=result[4])),solver_monitors=copy.deepcopy(solvers.records),selected_linear_samples=samples)
            report['evaluations'].append(evaluation);save();solvers.records.clear();solvers.samples.clear()
    input_even=((captures[1]['after_advection']-captures[0]['after_advection'])+(captures[2]['after_advection']-captures[0]['after_advection']))/2
    summaries={};profile_arrays={'incoming':project(input_even),'linear_even_output':project(even_output)}
    for variant,values in outputs.items():
        response=((values[1]-values[0])+(values[2]-values[0]))/2
        increment=project(response-input_even);profile_arrays[variant]=project(response);profile_arrays[variant+'_increment']=increment
        summaries[variant]=dict(southern_even_output_norm_K=str(norm(project(response))),southern_even_increment_norm_K=str(norm(increment)),projected_increment_K=str(np.sum(increment*direction,dtype=LD)))
        if variant=='frozen_all':
            bound=500*np.finfo(LD).eps*(sum(abs(v) for v in values)+1)
            owned=geometry['maskT'].copy();owned[:2]=owned[-2:]=False;owned[:,:2]=owned[:,-2:]=False
            check(np.all(abs(response[owned]-even_output[owned])<=bound[owned]),'independent fixed-operator linear even-input identity')
    actual=LD(summaries['actual']['projected_increment_K']);fixed=LD(summaries['frozen_K33']['projected_increment_K'])
    report.update(status='measured_counterfactual',stage='coefficient_interventions_complete',summaries=summaries,
                  frozen_K33_signed_increment_remaining_fraction=str(fixed/actual),
                  profiles=arrays('southern-profile-counterfactuals',profile_arrays),
                  scope='One saved day255 isopycnal temperature substep on three incoming paths. Actual output reproduces numerically exactly. Freeze K33 alone or all seven neutral tensor/coefficient fields at their baseline values while retaining each original tracer input; directly apply the baseline operator to the even tracer input. Ten pure neutral-tracer evaluations and zero full-model, forcing, AD or GPU calls. Diagnostic interventions are not changed physical trajectories or an adopted closure. Independent saved oracle required; unchanged annual Taylor and inference stops remain.')
except Exception as error:report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:save()
print(json.dumps({n:report.get(n) for n in ('status','seconds','neutral_tracer_calls','summaries','frozen_K33_signed_increment_remaining_fraction','error')}),flush=True)
if report['status']!='measured_counterfactual':raise SystemExit(1)
