"""Compensated physical-column response along the saved 37-step native history."""
from pathlib import Path
from decimal import Decimal as D, getcontext
import ast
import hashlib
import json
import time
import traceback
import numpy as np
import scipy
from scipy.linalg import expm

B=Path(__file__).resolve().parent
SP=B/'native-background-compensated-history-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'native-background-compensated-history-v1.json'
assert not OUT.exists()
START=time.perf_counter();getcontext().prec=90
result=dict(status='running',stage='source',checks=0,primitive_calls=0,root_solves=0,new_native_steps=0,AD_calls=0,trajectories=[])
ACTIVE=np.array([1.,1.,1.,0.])
FIELDS=['temp','salt','u','v','energy','Nsqr','bank']


def ref(p):
    p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']
    return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as z:
        return {n:z[n] for n in z.files}


def check(okay,name):
    result['checks']+=1;assert bool(okay),name


def save():
    result['seconds']=time.perf_counter()-START
    OUT.write_text(json.dumps(result,indent=2)+'\n')


def state(a):
    tau=int(a['tau'])
    value={n:a[s][2,2,:,tau] for n,s in [('temp','temp'),('salt','salt'),('u','u'),('v','v'),('energy','tke'),('Nsqr','Nsqr')]}
    value['bank']=a['research_background_energy'][2,2]
    return value


class Column:
    def __init__(self,a,b,settings,dt):
        self.dt=dt;self.old=state(a);self.end=state(b)
        self.h=a['dzt'];self.d=a['dzw'];self.width=self.d.copy();self.width[-1]/=2
        self.mass=settings['rho_0']*np.sum(a['area_t'][2:4,2:4])
        self.g=settings['grav'];self.bt=1.67e-4;self.bs=.78e-3
        self.ck=settings['c_k'];self.ce=settings['c_eps'];self.alpha=settings['alpha_tke']
        self.background=2e-5
        self.k=b['kappaM'][2,2];self.f=float(b['research_background_factor'][2,2])
        self.branch='ample' if self.f==1 else ('empty' if self.f==0 else 'limited')
        self.mid=(self.old['Nsqr']+self.end['Nsqr'])/2
        self.rate=self.ck*np.sqrt(2/self.mid);self.gamma=self.ce*np.sqrt(self.mid/2)
        self.grad_u=np.diff((self.old['u']+self.end['u'])/2)/self.d[:3]
        self.grad_v=np.diff((self.old['v']+self.end['v'])/2)/self.d[:3]
        self.source=np.r_[self.k[:3]*(self.grad_u**2+self.grad_v**2),0.]
        self.q=self.transport(self.k)
        self.G=self.generator(self.q-np.diag(self.gamma+ACTIVE*self.rate*self.mid),self.source)
        self.initial=np.r_[self.old['energy'],np.zeros(4),1.]
        base=expm(self.G)@self.initial
        self.mean=base[4:8]
        self.moment_endpoint=base[:4]

    def matrix_action(self,kappa,vector):
        action=np.zeros(4)
        for i in range(3):
            flux=self.dt*kappa[i]*(vector[i]-vector[i+1])/(2*self.d[i])
            action[i]+=flux/self.h[i];action[i+1]-=flux/self.h[i+1]
        return action

    def cn_matrix(self,kappa):
        matrix=np.eye(4)
        for i in range(3):
            c=self.dt*kappa[i]/(2*self.d[i])
            matrix[i,i]+=c/self.h[i];matrix[i,i+1]-=c/self.h[i]
            matrix[i+1,i+1]+=c/self.h[i+1];matrix[i+1,i]-=c/self.h[i+1]
        return matrix

    def cn_change(self,name,total,delta_total,incoming):
        old,end=self.old[name],self.end[name]
        if name=='salt':
            old,end=old-old[0],end-old[0]
        kp=total+delta_total
        rhs=incoming-self.matrix_action(kp,incoming)-self.matrix_action(delta_total,old+end)
        return np.linalg.solve(self.cn_matrix(kp),rhs)

    def transport(self,kappa):
        matrix=np.zeros((4,4))
        for i in range(3):
            c=self.alpha*(kappa[i]+kappa[i+1])/(2*self.h[i+1])
            matrix[i,i]-=c/self.width[i];matrix[i,i+1]+=c/self.width[i]
            matrix[i+1,i]+=c/self.width[i+1];matrix[i+1,i+1]-=c/self.width[i+1]
        return matrix

    def generator(self,matrix,source):
        augmented=np.zeros((9,9));augmented[:4,:4]=self.dt*matrix
        augmented[:4,8]=self.dt*source;augmented[4:8,:4]=np.eye(4)
        return augmented

    def response(self,incoming,dk,relative_fraction):
        result['primitive_calls']+=1
        check(result['primitive_calls']<=SPEC['budget']['maximum_primitive_calls'],'primitive cap')
        df=self.f*relative_fraction
        kp=self.k+dk
        total=self.k+self.background*self.f*ACTIVE
        delta_total=dk+self.background*df*ACTIVE
        delta={n:self.cn_change(n,total if n in ('temp','salt') else self.k,
            delta_total if n in ('temp','salt') else dk,incoming[n]) for n in ('temp','salt','u','v')}
        delta_N=self.g*(self.bt*np.diff(delta['temp'])-self.bs*np.diff(delta['salt']))/self.d[:3]
        delta['Nsqr']=np.r_[delta_N,delta_N[-1]]
        dm=(incoming['Nsqr']+delta['Nsqr'])/2
        rb,rp=np.sqrt(self.mid),np.sqrt(self.mid+dm)
        da=-self.rate*dm/(rp*(rp+rb))
        dg=self.gamma*dm/(rb*(rp+rb))
        loss=dg+ACTIVE*(da*self.mid+(self.rate+da)*dm)
        du=np.diff((incoming['u']+delta['u'])/2)/self.d[:3]
        dv=np.diff((incoming['v']+delta['v'])/2)/self.d[:3]
        source=np.r_[dk[:3]*(self.grad_u**2+self.grad_v**2)
            +kp[:3]*(2*self.grad_u*du+du**2+2*self.grad_v*dv+dv**2),0.]
        dq=self.transport(dk)
        dG=self.generator(dq-np.diag(loss),source);dG[4:8,:4]=0
        block=np.zeros((18,18));block[:9,:9]=self.G;block[9:,:9]=dG;block[9:,9:]=self.G+dG
        change=(expm(block)@np.r_[self.initial,incoming['energy'],np.zeros(5)])[9:]
        delta['energy'],dmean=change[:4],change[4:8]
        work=self.dt*(dk*self.mid+kp*dm)*ACTIVE
        heat=self.dt*(dg*self.mean+(self.gamma+dg)*dmean)
        imports=self.dt*(dq@self.mean+(self.q+dq)@dmean)
        balance=incoming['energy']+self.dt*source+imports-delta['energy']-work-heat
        bgwork=self.dt*self.background*self.f*(relative_fraction*self.mid+(1+relative_fraction)*dm)*ACTIVE
        delta['bank']=incoming['bank']-bgwork
        energy_residual=dk-(da*self.mean+(self.rate+da)*dmean)
        return delta,dict(delta_mid=dm,delta_mean=dmean,delta_rate=da,delta_production=source,
            delta_work=work,delta_heat=heat,delta_import=imports,delta_background_work=bgwork,
            energy_residual=energy_residual,physical_work_change_J=self.mass*np.dot(work,self.width),
            maximum_balance_specific=np.max(abs(balance)),transport_global_specific=np.dot(imports,self.width),
            temperature_inventory_change=np.dot(delta['temp']-incoming['temp'],self.h),
            salt_inventory_change=np.dot(delta['salt']-incoming['salt'],self.h))

    def solve(self,incoming,tangent,sigma):
        result['root_solves']+=1
        check(result['root_solves']<=SPEC['budget']['maximum_roots'],'root cap')
        if all(np.all(incoming[n]==0) for n in FIELDS if n!='bank') and self.branch=='ample':
            delta,diagnostic=self.response(incoming,np.zeros(4),0.)
            return delta,diagnostic,np.zeros(4),0.,0.,0
        guess=tangent['kappaM'][2,2]*sigma
        check(np.all(guess!=0),'nonzero native physical tangent seed')
        scale=abs(guess)
        if self.branch=='limited':
            target=0. if incoming['bank'][2]==0 else incoming['bank'][2]/(self.dt*self.background*self.f*self.mid[2])
            qguess=(tangent['research_background_factor'][2,2]/self.f)*sigma
            qscale=max(abs(qguess),abs(target),float(np.max(abs(incoming['Nsqr']/self.mid))))
            check(qscale>0,'nonzero relative fraction scale')
            scale=np.r_[scale,qscale];guess=np.r_[guess,qguess]
        else:target=0.
        z=guess/scale
        def evaluate(z):
            dx=z*scale;q=dx[4] if len(dx)==5 else 0.
            delta,diagnostic=self.response(incoming,dx[:4],q)
            residual=diagnostic['energy_residual']/scale[:4]
            if self.branch=='limited':
                funding=q+(1+q)*diagnostic['delta_mid'][2]/self.mid[2]-target
                residual=np.r_[residual,funding/scale[4]]
            return residual,delta,diagnostic
        for iteration in range(8):
            residual,delta,diagnostic=evaluate(z);error=np.max(abs(residual))
            if error<2e-15:break
            jac=np.zeros((len(z),len(z)))
            for j in range(len(z)):
                shift=np.zeros(len(z));shift[j]=1e-4
                rp,_,_=evaluate(z+shift);rm,_,_=evaluate(z-shift)
                jac[:,j]=(rp-rm)/(2e-4)
            z+=np.linalg.solve(jac,-residual)
        else:raise AssertionError('scaled full-history increment root convergence')
        dx=z*scale;q=dx[4] if len(dx)==5 else 0.
        transfer=0.
        if self.branch=='limited':
            transfer=delta['bank'][2]
            # The solved equality defines zero change of the native retained reserve.
            delta['bank'][2]=0.
        diagnostic['constraint_transfer_correction']=transfer
        check(np.min(self.k+dx[:4])>0 and self.f*(1+q)>=0 and self.f*(1+q)<=1,'fixed native branch range')
        return delta,diagnostic,dx[:4],q,error,iteration


def row_payload(delta,diagnostic,dk,q,error,iteration,step,column):
    return dict(step=step,branch=column.branch,delta={n:v.tolist() for n,v in delta.items()},
        delta_kappa=dk.tolist(),relative_fraction_change=float(q),scaled_residual=float(error),iterations=iteration,
        diagnostics={n:np.asarray(v).tolist() for n,v in diagnostic.items()})


def run():
    checked(SPEC['producer'])
    local=json.loads(checked(SPEC['local_verification']).read_text())
    check(local['coupled_increment_root_admitted'],'independent local roots admitted')
    local_raw=json.loads(checked(local['parent']).read_text())
    raw=json.loads(checked(SPEC['native_report']).read_text())
    native_proof=json.loads(checked(SPEC['native_verification']).read_text())
    check(native_proof['candidate_forward_products_admitted'] and not native_proof['candidate_positive_Taylor_gate_passed'],'native forward and failed Taylor frozen')
    reference=json.loads(checked(SPEC['reference']).read_text())
    base=read(raw['baseline']['initial']);states=[read(v) for v in raw['baseline']['states']]
    tangents=[read(v['tangent']) for v in raw['streamed_products'][2]['steps']]
    settings=raw['settings'];fine=raw['prefix_settings'];columns=[]
    for i,b in enumerate(states):
        a=base if i==0 else states[i-1]
        columns.append(Column(a,b,settings,fine['dt_mom'] if i<16 else settings['dt_mom']))
    check(len(columns)==37 and sum(c.dt for c in columns)==309.375,'selected horizon')
    result['branches']=[c.branch for c in columns]
    zero={n:np.zeros(4) for n in FIELDS}
    for c in columns:
        delta,diagnostic=c.response(zero,np.zeros(4),0.)
        check(all(np.all(v==0) for v in delta.values()),'all-step exact zero field response')
        check(diagnostic['physical_work_change_J']==0,'all-step exact zero work')
    result['stage']='local-parity';preflight=[]
    for row in local_raw['roots']:
        if row['family']!='ideal':continue
        incoming={n:np.zeros(4) for n in FIELDS};incoming['bank'][2]=row['delta_bank']
        delta,diagnostic,dk,q,error,iteration=columns[2].solve(incoming,tangents[2],row['epsilon']*row['sign'])
        curvature=D(str(row['remainder_J']))
        difference=abs(D.from_float(float(diagnostic['physical_work_change_J']))-D.from_float(float(row['physical_work_change_J'])))
        check(difference<curvature*D('.01'),'stored-baseline generalized response matches local root')
        preflight.append(dict(epsilon=row['epsilon'],sign=row['sign'],work_difference_J=float(difference)))
    result['local_parity']=preflight;save()
    for family in ('ideal','actual_input'):
        for epsilon in (.001,.0003):
            for sign in (-1,1):
                sigma=epsilon*sign;incoming={n:np.zeros(4) for n in FIELDS}
                if family=='ideal':incoming['bank'][2]=float(D(str(epsilon))*D(sign)*D.from_float(1e-8))
                else:
                    fd=next(v for v in raw['FD_trajectories'] if v['direction']==2 and v['epsilon']==epsilon and v['sign']==sign)
                    actual=read(fd['initial'])['research_background_energy'][2,2]
                    incoming['bank']=np.array([float(D.from_float(float(p))-D.from_float(float(b))) for p,b in zip(actual,state(base)['bank'],strict=True)])
                initial={n:v.tolist() for n,v in incoming.items()};rows=[];total=[]
                for i,c in enumerate(columns):
                    result['stage']=family+'-'+str(epsilon)+'-'+str(sign)+'-step-'+str(i+1)
                    delta,diagnostic,dk,q,error,iteration=c.solve(incoming,tangents[i],sigma)
                    check(diagnostic['maximum_balance_specific']<1e-23,'full finite physical energy balance')
                    check(abs(diagnostic['transport_global_specific'])<1e-23,'full finite transport conservation')
                    check(abs(diagnostic['temperature_inventory_change'])<1e-20,'full finite temperature inventory')
                    check(abs(diagnostic['salt_inventory_change'])<1e-20 and np.all(delta['salt']==0),'constant salt invariant')
                    check(np.min(c.end['energy']+delta['energy'])>=0,'positive physical energy')
                    check(np.min(c.end['bank']+delta['bank'])>=0,'nonnegative finite background banks')
                    check(abs(diagnostic.get('constraint_transfer_correction',0))<1e-25,'finite active-constraint transfer residual')
                    rows.append(row_payload(delta,diagnostic,dk,q,error,iteration,i+1,c))
                    total.append(diagnostic['physical_work_change_J']);incoming=delta
                change=float(np.sum(np.array(total),dtype=np.longdouble))
                prediction=sigma*reference['native_derivative_J']
                result['trajectories'].append(dict(family=family,epsilon=epsilon,sign=sign,initial=initial,steps=rows,
                    physical_work_change_J=change,prediction_J=prediction,remainder_J=abs(change-prediction)))
                save()
    orders=[]
    for family in ('ideal','actual_input'):
        for sign in (-1,1):
            first=next(r for r in result['trajectories'] if r['family']==family and r['sign']==sign and r['epsilon']==.001)
            second=next(r for r in result['trajectories'] if r['family']==family and r['sign']==sign and r['epsilon']==.0003)
            order=np.log(second['remainder_J']/first['remainder_J'])/np.log(.0003/.001)
            check(order>=1.8,'original full-horizon Taylor order')
            orders.append(dict(family=family,sign=sign,order=float(order)))
    result.update(status='measured',stage='complete',Taylor_orders=orders,
        scope='Residual-preserving compensated physical-column response along the exact saved native baseline. All physical state, CN, EOS, moment, root and bank baseline residuals held fixed. Limiting bank increment transferred as exact zero with correction recorded. Not an ordinary native finite-bisection/state rounding replay; no150field/features/reverse/adoption claim.',
        original_native_full37step_Taylor_gate_cleared=False)


try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),runtime=dict(numpy=np.__version__,scipy=scipy.__version__))
    save()
print(json.dumps({n:result.get(n) for n in ('status','stage','primitive_calls','root_solves','Taylor_orders','seconds','error')}))
if result['status']!='measured':raise SystemExit(1)
