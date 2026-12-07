"""Quantify forward changes between the two frozen coupled-TKE prototypes."""

from pathlib import Path
import hashlib
import json
import time
import numpy as np

root=Path(__file__).resolve().parent
output=root/"positive-tke-diffusion-forward-comparison.json"
assert not output.exists()
started=time.perf_counter()
old_path=root/"consistent-tke-pressure-fixed-annual-gpu/result.json"
new_path=root/"positive-tke-diffusion-annual-resume/result.json"
old,new=(json.loads(path.read_text()) for path in (old_path,new_path))
assert old["status"]==new["status"]=="completed"
assert old["config"]==new["config"] and old["response_settings"]==new["response_settings"]
old_sources=old["provenance"]["source_sha256"];new_sources=new["provenance"]["source_sha256"]
changes=[name for name in sorted(set(old_sources)|set(new_sources)) if name.startswith("veros/") and old_sources.get(name)!=new_sources.get(name)]
assert changes==["veros/core/positive_tke_diffusion.py","veros/core/tke.py"],changes
records=[];states=[]
for report in (old,new):
    record=next(row for row in report["state_snapshots"] if row["case"]=="base" and row["step"]==360)
    assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest()==record["sha256"]
    records.append(record)
    with np.load(record["path"]) as archive:states.append({name:archive[name] for name in archive.files if not name.startswith("tangent_")})
old_state,new_state=states
for name in ("area_t","dzt","dzw","maskT","maskU","maskV","maskW","xt","yt","dxu","dyu","cost","cosu","kbot"):
    np.testing.assert_array_equal(old_state[name],new_state[name])
for name in old_state:
    if name.startswith("parameter_") or name.startswith("research_") and name not in ("research_heat_input","research_salt_input"):
        np.testing.assert_array_equal(old_state[name],new_state[name])
volume=old_state["area_t"][2:-2,2:-2,None]*old_state["dzt"]*old_state["maskT"][2:-2,2:-2]
w_width=old_state["dzw"].copy();w_width[-1]*=.5
w_volume=old_state["area_t"][2:-2,2:-2,None]*w_width*old_state["maskW"][2:-2,2:-2]
tracers={}
for name in ("temp","salt"):
    before=old_state[name][2:-2,2:-2,:,int(old_state["tau"])]
    after=new_state[name][2:-2,2:-2,:,int(new_state["tau"])]
    delta=after-before
    tracers[name]=dict(volume_rms_difference=float(np.sqrt(np.sum(volume*delta**2)/np.sum(volume))),
                       maximum_absolute_wet_difference=float(np.max(abs(delta)[volume>0])))
energy={}
for name in ("tke","eke"):
    energy[name]={}
    for label,state in (("old",old_state),("new",new_state)):
        values=state[name][2:-2,2:-2,:,int(state["tau"])]
        energy[name][label]=dict(minimum_wet_value=float(np.min(values[w_volume>0])),maximum_wet_value=float(np.max(values[w_volume>0])),
            negative_volume_fraction=float(np.sum(w_volume*(values<0))/np.sum(w_volume)),
            signed_volume_mean=float(np.sum(w_volume*values)/np.sum(w_volume)),
            positive_part_volume_mean=float(np.sum(w_volume*np.maximum(values,0))/np.sum(w_volume)),
            negative_magnitude_volume_mean=float(np.sum(w_volume*np.maximum(-values,0))/np.sum(w_volume)))
observations={}
for name in ("heat","amoc"):
    first=old["measurements"][-1][name+"_value"];second=new["measurements"][-1][name+"_value"]
    observations[name]=dict(old=first,new=second,difference=second-first,relative_difference=(second-first)/first)
report=dict(status="measured",producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in (old_path,new_path)],
    states=records,changed_physical_sources=changes,config=old["config"],tracers=tracers,energies=energy,observations=observations,
    adopted=False,ocean_steps=0,seconds=time.perf_counter()-started,
    scope="Matched fresh 360-day preparation plus annual zero-control response in two unadopted coupled-TKE models. "
    "Verify identical settings, geometry and controls; quantify the additional positive-diffusion change. "
    "This is a forward-model comparison, not physical validation, a stock-model comparison or proof of nonnegative TKE/EKE.")
output.write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(dict(status=report["status"],tracers=tracers,energies=energy,observations=observations,seconds=report["seconds"])))
