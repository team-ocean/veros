import sys,hashlib,datetime
from pathlib import Path
from veros.ocean_response import OceanMap
from veros.checkpointing import BinomialSchedule

def reverse_segment(self,initial,parameters,length,seed):
    result=self.driver.value_and_grad(initial,parameters=parameters,n_steps=length,terminal_cotangent=seed,schedule=BinomialSchedule(length,ram_checkpoints=64))
    statistics=self.checkpoint_statistics
    statistics['evaluations']+=1
    for name in ('forward_steps','recomputed_steps','reverse_steps'):statistics[name]+=result.statistics[name]
    for name in ('peak_ram_bytes','peak_disk_bytes'):statistics[name]=max(statistics[name],result.statistics[name])
    return result.gradient,result.parameter_gradient
OceanMap.reverse_segment=reverse_segment
for frame in sys._current_frames().values():
    while frame:
        globals_=frame.f_globals
        if globals_.get('__file__')=='/tmp/veros_m2_periodic_precision.py':
            report=globals_['report']
            report.setdefault('runtime_interventions',[]).append(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope='Subsequent annual adjoint segments in this probe only; active segment retains its original schedule.',ram_checkpoints=64,source_snapshot='benchmarks/results/optimization-m2/periodic-precision/checkpoint-policy-intervention.py',source_sha256=hashlib.sha256(Path('/tmp/veros_periodic_checkpoint_policy.py').read_bytes()).hexdigest()))
            globals_['save']()
            break
        frame=frame.f_back
