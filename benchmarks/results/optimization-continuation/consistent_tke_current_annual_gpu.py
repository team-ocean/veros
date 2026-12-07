"""Gate a fresh current-physics preparation and one-year GPU response."""

from pathlib import Path
import hashlib
import json
import sys

root = Path(__file__).resolve().parent
parent = root / "consistent-tke-current-energy/result.json"
proof = json.loads(parent.read_text())
assert proof["status"] == "passed"
gpu_parent = root / "consistent-tke-full-step-gpu/result.json"
assert json.loads(gpu_parent.read_text())["status"] == "passed"
physics = parent.parent / "physics"
for name, digest in proof["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest, name
directory = root / "consistent-tke-current-annual-gpu"
assert not directory.exists()
directory.mkdir()
source = Path("benchmarks/results/optimization-m1/derivative-path/native-long-gpu-probe.py")
program = source.read_text()
changes = {
    "variant = 'native-gpu'": "variant = 'consistent-current-annual-gpu'",
    "steps=3600,spinup_steps=360": "steps=360,spinup_steps=360",
    "root=Path('benchmarks/results/optimization-m1/derivative-path')": "root=Path(" + repr(str(directory)) + ")",
    "path=root/'long-native-gpu.json'": "path=root/'result.json'",
    "probe_source_snapshot=str(root/'native-long-gpu-probe.py')": "probe_source_snapshot=str(Path(__file__).resolve())",
    "altered=dict(config,spinup_steps=0)": "altered=dict(config)",
    "for step in range(1,3601)": "for step in range(1,361)",
    "epsilons=(1e-5,3e-6,1e-6,3e-7)": "epsilons=(1e-5,3e-6,1e-6)",
    "(1200,2400,3600)": "(120,240,360)",
    "for name,mask in [('temp','maskT'),('salt','maskT'),('tke','maskW')]": "for name,mask in [('temp','maskT'),('salt','maskT'),('tke','maskW'),('eke','maskW')]",
    "Native 360-day prepared carry restored from the complete saved state for the native GPU response.": "Fresh 360-day native preparation on the frozen current coupled TKE physics, followed by the GPU response.",
}
for old, new in changes.items():
    assert program.count(old) == (2 if old == "(1200,2400,3600)" else 1), old
    program = program.replace(old, new)
start = program.index("snapshot=root/'native-prepared-initial.npz'")
end = program.index("report.update(response_settings=", start)
program = program[:start] + """
snapshot=root/'prepared-initial.npz'
np.savez_compressed(snapshot,**{name:np.asarray(value) for name,value in ocean.initial.variables.items()},
                    failure_code=np.asarray(ocean.initial.failure_code),failed_iteration=np.asarray(ocean.initial.failed_iteration))
report['preparation_seconds']=time.perf_counter()-start
report['prepared_time_seconds']=float(ocean.initial.variables.time)
report['stage']='response'
save()
""" + program[end:]
reference = dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
marker = "report=dict(status='running',config=config,"
assert program.count(marker) == 1
program = program.replace(
    marker,
    "report=dict(status='running',config=config,stage='preparation',adopted=False,physics_parent="
    + repr(reference)
    + ",scope='Fresh 360-day preparation and one-year GPU derivative diagnostic on current "
    "frozen physics with experimental continuous work allocation and damping. "
    "Preserve original rtol=2e-3/atol=1e-8 scalar gates; this is not a full perturbation case.',",
)
marker = " report['measurements'].append(row);save();print(variant,step,row['heat_jvp'],[r['heat'] for r in row['finite_differences']],flush=True)"
assert program.count(marker) == 1
program = program.replace(
    marker,
    marker + """
 if step==1:
  forward_times=[];tangent_times=[]
  for repeat in range(5):
   tick=time.perf_counter();trial,_=ocean.prepared.step(base,parameters=p);jax.block_until_ready(trial);forward_times.append(time.perf_counter()-tick)
   tick=time.perf_counter();trial,derivative=provider.tangent_step(base,p,dc,dp);jax.block_until_ready((trial,derivative));tangent_times.append(time.perf_counter()-tick)
  report['warm_throughput']=dict(forward_seconds=forward_times,tangent_step_seconds=tangent_times,
      median_forward_seconds=float(np.median(forward_times)),median_tangent_step_seconds=float(np.median(tangent_times)),
      estimated_three_pair_day_seconds=float(np.median(tangent_times)+7*np.median(forward_times)),
      scope='Repeated warm calls at one fixed carry; projected trajectory cost, not a measured end-to-end speedup.')
  save()
 if step in (120,240):
  matched={name:sum(bool(np.isclose(r[name],row[name+'_jvp'],rtol=2e-3,atol=1e-8)) for r in row['finite_differences']) for name in ('heat','amoc')}
  if min(matched.values())<2:
   report.update(status='stopped_derivative_gate',stop_day=step,matching_finite_differences=matched);save();raise SystemExit(0)
""",
)
program = """import os
os.environ.update(JAX_PLATFORMS="cuda,cpu",XLA_PYTHON_CLIENT_PREALLOCATE="false",JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
""" + program
generated = root / "consistent_tke_current_annual_gpu_program.py"
assert not generated.exists()
generated.write_text(program)
sys.path.insert(0, str(physics))
exec(compile(program, str(generated), "exec"), dict(__file__=str(generated), __name__="__main__"))
