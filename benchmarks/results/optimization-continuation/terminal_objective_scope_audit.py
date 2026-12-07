"""Bind the exact trajectory objective and distinguish auxiliary derivative evidence."""
from pathlib import Path
import ast
import hashlib
import json
import time

root=Path(__file__).resolve().parent
source=Path('benchmarks/ad_demos/research.py')
tree=ast.parse(source.read_text())
feature=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='mean_feature')
trajectory=next(node for node in feature.body if isinstance(node,ast.If) and ast.unparse(node.test)=="kind == 'trajectory'")
assert ast.unparse(trajectory.body[0])=='return values[-1, index]'
aux_path=root/'positive-tke-diffusion-ten-year-adjoint/result.json'
long_path=root/'positive-tke-diffusion-long-completion/result.json'
aux,long=(json.loads(p.read_text()) for p in (aux_path,long_path))
assert aux['status']=='passed' and long['status']=='completed'
output=root/'terminal-objective-scope-audit.json';assert not output.exists()
started=time.perf_counter()
terminal=long['measurements'][-1]['heat_jvp']
assert terminal!=aux['streamed_tangent']
report=dict(status='measured',producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
 source=dict(path=str(source.resolve()),sha256=hashlib.sha256(source.read_bytes()).hexdigest()),
 parents=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in (aux_path,long_path)],
 trajectory_feature='last observation',terminal_heat_tangent=terminal,auxiliary_three_boundary_average_tangent=aux['streamed_tangent'],
 auxiliary_checkpoint_passes=len(aux['checks']),auxiliary_checkpoint_verifies_terminal_case_gradient=False,
 required_next_gate='Public terminal heat objective, original four controls, full 3600-step response and independent derivative checks.',
 ocean_steps=0,seconds=time.perf_counter()-started,
 scope='The trajectory mean_feature implementation selects the terminal observation. The retained three-boundary average checkpoint test is valid auxiliary AD evidence and cannot certify the terminal case gradient. Intermediate per-observation gates are diagnostic gates, not the original terminal objective criterion.')
output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report[k] for k in ('trajectory_feature','terminal_heat_tangent','auxiliary_three_boundary_average_tangent')}))
