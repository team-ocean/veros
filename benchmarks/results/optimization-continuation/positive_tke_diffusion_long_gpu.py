"""Continue the fresh new-model annual states with unchanged derivative gates."""

from pathlib import Path
import hashlib
import json

root=Path(__file__).resolve().parent
parent=root/"positive-tke-diffusion-annual-resume/result.json"
annual=json.loads(parent.read_text())
assert annual["status"]=="completed" and annual["measurements"][-1]["step"]==360
for name in ("heat","amoc"):
    assert sum(row["passed"] for row in annual["terminal_products"][name]["finite_differences"])>=2
source=root/"consistent_tke_pressure_fixed_long_gpu_program.py"
program=source.read_text()
changes={
    'parent = root / "consistent-tke-pressure-fixed-annual-gpu/result.json"':'parent = root / "positive-tke-diffusion-annual-resume/result.json"',
    'pilot_path = root / "pressure-failure-step-replay/result.json"':'pilot_path = root / "positive-tke-diffusion-stage/result.json"',
    'directory = root / "consistent-tke-pressure-fixed-long-gpu"':'directory = root / "positive-tke-diffusion-long-gpu"',
    'Current-source continuous-allocation/damping prototype':'Positive-updated-TKE diffusion prototype',
    'if failed or step in (1200, 2400, 3600):':'if failed or step % 360 == 0:',
    'or years 3.33, 6.67, 10.':'or every complete response year.',
}
for old,new in changes.items():
    assert program.count(old)==1,(old,program.count(old))
    program=program.replace(old,new)
old='    epsilons = tuple(row["epsilon"] for row in annual["terminal_products"]["heat"]["finite_differences"])'
assert program.count(old)==1
program=program.replace(old,'''    retained_scales=[(index,row["epsilon"]) for index,row in enumerate(annual["terminal_products"]["heat"]["finite_differences"]) if row["epsilon"]<=3e-6]
    epsilons=tuple(epsilon for _,epsilon in retained_scales)
    assert epsilons==(3e-6,1e-6,3e-7)
    report["retained_epsilons"]=list(epsilons)
    report["scale_selection"]="Retain the three finer annual scales, preserving the original two-match criterion. The coarser 1e-5 evidence remains in the parent; this saves two ordinary forward steps per response day."
''')
old='    for index, epsilon in enumerate(epsilons):'
assert program.count(old)==1
program=program.replace(old,'    for index, epsilon in retained_scales:')
generated=root/"positive_tke_diffusion_long_gpu_program.py"
assert not generated.exists()
generated.write_text(program)
compile(program,str(generated),"exec")
exec(compile(program,str(generated),"exec"),dict(__file__=str(generated),__name__="__main__"))
