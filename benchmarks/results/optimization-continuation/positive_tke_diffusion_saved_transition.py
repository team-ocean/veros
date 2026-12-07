"""Reconstruct the current implicit TKE transition and its derivative budget."""

from pathlib import Path
import hashlib
import json
import time
import numpy as np
from consistent_tke_column_reference import damped_column, column_tangent
from positive_tke_diffusion_reference import solve as positive_solve, tangent as positive_tangent

root=Path(__file__).resolve().parent
parent=root/"consistent-tke-pressure-fixed-column-growth/result.json"
growth=json.loads(parent.read_text())
assert growth["status"]=="measured" and growth["trigger_day"]==847
prior=json.loads(Path(growth["parent"]["path"]).read_text())
settings=prior["response_settings"]
assert not settings["enable_tke_hor_diffusion"] and not settings["enable_idemix"]
assert settings["enable_eke"] and not settings["enable_store_cabbeling_heat"]
output=root/"positive-tke-diffusion-saved-transition.json"
assert not output.exists()
started=time.perf_counter()
records=[];data={}
for label in ("base","plus","minus"):
    record=next(row for row in growth["snapshots"] if row["day"]==847 and row["case"]==label)
    assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest()==record["sha256"]
    records.append(record)
    with np.load(record["path"]) as archive:data[label]={name:archive[name] for name in archive.files}
i,j,level=74,14,11
dt=settings["dt_mom"];dt_adv=settings["dt_tracer"];ab=settings["AB_eps"]
width=data["base"]["dzw"].copy();width[-1]*=.5
bottom=int(data["base"]["kbot"][i,j])-1
nz=len(width)
sources=(("K_diss_v",1),("P_diss_v",-1),("P_diss_adv",-1),("P_diss_nonlin",-1),
         ("eke_diss_tke",1),("eke_diss_iw",1),("K_diss_bot",1))


def diffusion(viscosity):
    delta=dt/data["base"]["dzt"][1:]*settings["alpha_tke"]*.5*(viscosity[:-1]+viscosity[1:])
    matrix=np.eye(nz)
    for k in range(bottom,nz):
        if k>bottom:matrix[k,k]+=delta[k-1]/width[k];matrix[k,k-1]=-delta[k-1]/width[k]
        if k<nz-1:matrix[k,k]+=delta[k]/width[k];matrix[k,k+1]=-delta[k]/width[k]
    return matrix


results={};budgets=[]
for label,state in data.items():
    new,old,older=(int(state[name]) for name in ("tau","taum1","taup1"))
    native_rate=settings["c_eps"]*state["sqrttke"][i,j]/state["mxl"][i,j]
    buoyancy_rate=settings["c_eps"]*np.sqrt(np.maximum(1e-12,state["Nsqr"][i,j,:,old]))/np.sqrt(2.)
    rate=np.maximum(native_rate,buoyancy_rate)
    rate[:bottom]=0
    matrix=diffusion(state["kappaM"][i,j])
    source=sum(sign*state[name][i,j] for name,sign in sources)
    rhs=state["tke"][i,j,:,old]+dt*source
    rhs[-1]+=dt*state["forc_tke_surface"][i,j]/width[-1]
    rhs[:bottom]=0
    raw,correction,info=damped_column(matrix,dt*rate,rhs)
    adv=dt_adv*((1.5+ab)*state["dtke"][i,j,:,old]-(.5+ab)*state["dtke"][i,j,:,older])
    predicted=raw+adv
    np.testing.assert_allclose(predicted[bottom:],state["tke"][i,j,bottom:,new],rtol=1e-11,atol=1e-18)
    np.testing.assert_allclose(rate*np.maximum(raw,0),state["tke_diss"][i,j],rtol=1e-10,atol=1e-20)
    np.testing.assert_allclose(correction*width[-1]/dt,state["tke_surf_corr"][i,j],rtol=1e-10,atol=1e-20)
    positive_diffusion=-(matrix-np.eye(nz))@np.maximum(raw,0)
    negative_diffusion=-(matrix-np.eye(nz))@np.minimum(raw,0)
    changes=dict(forcing=float(dt*source[level]),positive_energy_diffusion=float(positive_diffusion[level]),
                 negative_energy_diffusion=float(negative_diffusion[level]),damping=float(-dt*rate[level]*max(raw[level],0)),advection=float(adv[level]))
    np.testing.assert_allclose(sum(changes.values()),predicted[level]-state["tke"][i,j,level,old],rtol=1e-11,atol=1e-18)
    budgets.append(dict(case=label,old_energy=float(state["tke"][i,j,level,old]),implicit_energy=float(raw[level]),
        final_energy=float(predicted[level]),changes=changes,sources={name:float(sign*dt*state[name][i,j,level]) for name,sign in sources},
        primal_error_max=float(np.max(abs(predicted[bottom:]-state["tke"][i,j,bottom:,new]))),
        negative_neighbor_energies={str(k):float(raw[k]) for k in (level-1,level+1) if raw[k]<0}))
    results[label]=dict(matrix=matrix,rate=rate,rhs=rhs,raw=raw,advection=adv,new=predicted,info=info,native_rate=native_rate,buoyancy_rate=buoyancy_rate)
state=data["base"];result=results["base"]
new,old,older=(int(state[name]) for name in ("tau","taum1","taup1"))
d_native=settings["c_eps"]*(state["tangent_sqrttke"][i,j]/state["mxl"][i,j]-state["sqrttke"][i,j]*state["tangent_mxl"][i,j]/state["mxl"][i,j]**2)
stability=state["Nsqr"][i,j,:,old]
d_buoyancy=settings["c_eps"]*.5/np.sqrt(2.)/np.sqrt(np.maximum(stability,1e-12))*np.where(stability>1e-12,state["tangent_Nsqr"][i,j,:,old],0.)
drate=np.where(result["native_rate"]>result["buoyancy_rate"],d_native,np.where(result["native_rate"]<result["buoyancy_rate"],d_buoyancy,.5*(d_native+d_buoyancy)))
drate[:bottom]=0
dmatrix=diffusion(state["tangent_kappaM"][i,j])-np.eye(nz)
dsource=sum(sign*state["tangent_"+name][i,j] for name,sign in sources)
drhs=state["tangent_tke"][i,j,:,old]+dt*dsource
drhs[-1]+=dt*state["tangent_forc_tke_surface"][i,j]/width[-1]
drhs[:bottom]=0
_,_,draw,_=column_tangent(result["matrix"],dt*result["rate"],result["rhs"],dmatrix,dt*drate,drhs)
dadv=dt_adv*((1.5+ab)*state["tangent_dtke"][i,j,:,old]-(.5+ab)*state["tangent_dtke"][i,j,:,older])
predicted_tangent=draw+dadv
native_tangent=state["tangent_tke"][i,j,:,new]
np.testing.assert_allclose(predicted_tangent[bottom:],native_tangent[bottom:],rtol=1e-9,atol=1e-11)
coefficient_terms={}
for group,mask in (("positive_implicit_energy",result["raw"]>0),("negative_implicit_energy",result["raw"]<0)):
    contribution=np.linalg.solve(result["info"]["operator"],-dmatrix@np.where(mask,result["raw"],0))
    coefficient_terms[group]=float(contribution[level])
epsilon=growth["epsilon"]
secant=float((results["plus"]["new"][level]-results["minus"]["new"][level])/(2*epsilon))
helper=root/"consistent_tke_column_reference.py"
report=dict(status="passed",producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),snapshots=records,
    helper=dict(path=str(helper),sha256=hashlib.sha256(helper.read_bytes()).hexdigest()),
    interior_column=[72,12],level=level,dt_mom=dt,dt_advection=dt_adv,budgets=budgets,
    native_tangent=float(native_tangent[level]),secant=secant,
    tangent_error_max=float(np.max(abs(predicted_tangent[bottom:]-native_tangent[bottom:]))),
    viscosity_coefficient_tangent_terms=coefficient_terms,ocean_steps=0,seconds=time.perf_counter()-started,
    scope="Independent active-set column reconstruction for the current coupled prototype at day 846-to-847. "
    "Exact level budget separates forcing, diffusion through positive/negative implicit energies, damping "
    "and actual stored Adams-Bashforth advection. Linearized reconstruction checks native AD; selected "
    "coefficient terms do not attribute the complete nonlinear finite-difference defect.")
counterfactual=[]
new_values={}
for label,result in results.items():
    energy,correction,info=positive_solve(result["matrix"],dt*result["rate"],result["rhs"])
    final=energy+result["advection"]
    balance=float(width@(energy-result["rhs"])+width@(dt*result["rate"]*info["positive"])-width[-1]*correction)
    assert abs(balance)<1e-16
    new_values[label]=final
    counterfactual.append(dict(case=label,implicit_energy=float(energy[level]),final_energy=float(final[level]),
        original_final_energy=budgets[("base","plus","minus").index(label)]["final_energy"],
        policy_iterations=info["iterations"],budget_residual=balance,surface_correction=float(correction)))
_,_,derivative,_,_=positive_tangent(results["base"]["matrix"],dt*results["base"]["rate"],results["base"]["rhs"],dmatrix,dt*drate,drhs)
new_ad=float((derivative+dadv)[level])
new_fd=float((new_values["plus"][level]-new_values["minus"][level])/(2*epsilon))
positive_helper=root/"positive_tke_diffusion_reference.py"
report.update(adopted=False,positive_diffusion_counterfactual=counterfactual,
    positive_diffusion_helper=dict(path=str(positive_helper),sha256=hashlib.sha256(positive_helper.read_bytes()).hexdigest()),
    counterfactual_tangent=new_ad,counterfactual_secant=new_fd,
    scope="Original native transition is independently reconstructed. A separate signed-budget-conservative "
    "counterfactual diffuses only positive updated TKE, with all saved incoming states, sources, mixing "
    "coefficients and advection fixed. Its tangent differentiates the new column equations. This changes "
    "the forward model, does not recompute upstream thermodynamics, and establishes no ocean remedy.")
output.write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(dict(status=report["status"],budgets=budgets,native_tangent=report["native_tangent"],secant=secant,coefficient_terms=coefficient_terms,seconds=report["seconds"])))

print(json.dumps(dict(counterfactual=counterfactual,tangent=new_ad,secant=new_fd)))
