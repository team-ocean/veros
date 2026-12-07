"""Compare validated checkpoint schedules without another ocean evaluation."""

from pathlib import Path
import hashlib
import json
import time
from benchmarks.ad_demos.baseline import configure

configure('cpu')
from veros.checkpointing import BinomialSchedule, PeriodicDiskSchedule, validate_schedule

root=Path(__file__).resolve().parent
parent=root/'positive-tke-diffusion-ten-year-adjoint/result.json'
previous=json.loads(parent.read_text())
assert previous['status']=='passed'
source=Path('veros/checkpointing.py')
assert hashlib.sha256(source.read_bytes()).hexdigest()==previous['provenance']['source_sha256']['veros/checkpointing.py']
output=root/'ten-year-checkpoint-cost-audit.json'
assert not output.exists()
started=time.perf_counter()
state_bytes=previous['checkpoint_statistics'][0]['state_bytes']
measured=json.loads((root/'positive-tke-diffusion-ten-year-adjoint-guard.json').read_text())['resource_budget']
rows=[]
schedules=[('binomial',BinomialSchedule(1200,ram_checkpoints=n)) for n in (8,16,32,64,96)]
schedules += [('periodic_disk',PeriodicDiskSchedule(1200,disk_interval=n,ram_checkpoints=16)) for n in (120,60,30)]
for kind,schedule in schedules:
    statistics=validate_schedule(schedule)
    stored={};counts=dict(ram=0,disk=0);peaks=dict(ram=0,disk=0)
    operations={tier:dict(saves=0,restores=0) for tier in counts}
    for action in schedule.actions():
        if action.kind=='save':
            stored[action.index]=action.storage
            counts[action.storage]+=1;operations[action.storage]['saves']+=1
            peaks[action.storage]=max(peaks[action.storage],counts[action.storage])
        elif action.kind=='restore':operations[stored[action.index]]['restores']+=1
        elif action.kind=='drop':counts[stored.pop(action.index)]-=1
    row=dict(kind=kind,ram_capacity=schedule.ram_checkpoints,disk_interval=getattr(schedule,'disk_interval',None),
             statistics=statistics,peak_slots=peaks,operations=operations,
             ten_year_recomputed_steps=3*statistics['recomputed_steps'],
             peak_ram_payload_mib=peaks['ram']*state_bytes/2**20,
             peak_disk_payload_mib=peaks['disk']*state_bytes/2**20,
             disk_saved_payload_mib=3*operations['disk']['saves']*state_bytes/2**20,
             disk_restored_payload_mib=3*operations['disk']['restores']*state_bytes/2**20)
    if kind=='binomial':
        row['estimated_process_peak_mib']=measured['sampled_peak_process_tree_mib']+(peaks['ram']-16)*state_bytes/2**20
    rows.append(row)
original=next(r for r in rows if r['kind']=='binomial' and r['ram_capacity']==16)
assert original['statistics']['recomputed_steps']==4275 and original['peak_slots']['ram']==16
report=dict(status='measured',producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
            parent=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
            checkpoint_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            state_bytes=state_bytes,rows=rows,ocean_steps=0,seconds=time.perf_counter()-started,
            scope='Validated schedule actions and exact raw checkpoint payloads for three 1200-day reverse segments. '
                  'Process peak estimates add payload changes to the measured 16-slot worker and are not native memory measurements. '
                  'No wall-time speedup, disk bandwidth or forward-Jacobian advantage is assumed.')
output.write_text(json.dumps(report,indent=2)+'\n')
for row in rows:print(row['kind'],row['ram_capacity'],row['disk_interval'],row['ten_year_recomputed_steps'],round(row['peak_ram_payload_mib']),round(row.get('estimated_process_peak_mib',0)))
