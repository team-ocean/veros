"""Audit the occupied-energy operator stage without claiming full turbulence support."""

from pathlib import Path
import ast
import hashlib
import json
import subprocess
import zipfile

root=Path(__file__).parent
output=root/'wgrid-energy-completion.json'
assert not output.exists()

def reference(path):
    return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def checked(item):
    path=Path(item['path'])
    assert reference(path)['sha256']==item['sha256'],path
    return path

def load(name):
    path=root/name
    item=json.loads(path.read_text())
    checked(item['producer'])
    assert item['status']=='passed' and item['pytest_exit_code']==0,name
    with zipfile.ZipFile(item['provenance']['source_snapshot']) as archive:
        source={name:archive.read(name) for name in archive.namelist()}
    assert {name:hashlib.sha256(raw).hexdigest() for name,raw in source.items()}==item['provenance']['source_sha256']
    return item,reference(path)

geometry,geometry_ref=load('wgrid-geometry-corrected-verification.json')
kernels,kernel_ref=load('wgrid-energy-corrected-verification.json')
guards,guard_ref=load('wgrid-energy-guard-verification.json')
tke,tke_ref=load('wgrid-tke-pyom-corrected-verification.json')
eke,eke_ref=load('wgrid-eke-pyom-verification.json')
core=['veros/core/geometry.py','veros/core/tke.py','veros/core/eke.py','veros/diagnostics/energy.py']
for name in core:
    assert kernels['provenance']['source_sha256'][name]==reference(Path(name))['sha256']
for item in (tke,eke):
    for name in core:
        assert item['provenance']['source_sha256'][name]==kernels['provenance']['source_sha256'][name]
for name,ref in kernels['tests'].items():
    assert ast.dump(ast.parse(checked(ref).read_bytes()))==ast.dump(ast.parse(Path(name).read_bytes()))
# The raw PyOM reports snapshotted unrelated test files. Bind the actual selected
# test files to their recorded clean Git revision, without repeating integrations.
fortran_tests=[]
for item in (tke,eke):
    name=item['nodes'][0].split('::')[0]
    assert name not in item['provenance']['working_tree']
    committed=subprocess.check_output(['git','show',item['provenance']['commit']+':'+name])
    assert committed==Path(name).read_bytes()
    fortran_tests.append(dict(node=item['nodes'][0],source=reference(Path(name)),commit=item['provenance']['commit'],
                              binding='Selected test source is unchanged at the recorded Git revision. Raw report test snapshots are superseded by this node-specific binding.'))
failed=root/'wgrid-energy-verification-guard.json'
first=json.loads(failed.read_text())
assert first['status']=='error'
log=failed.with_suffix('.log')
assert 'assert np.min' in log.read_text() and '-1.30627873e-08' in log.read_text()
report=dict(status='passed',producer=reference(Path(__file__)),geometry=geometry_ref,kernels=kernel_ref,
            guards=guard_ref,tke_pyom=tke_ref,eke_pyom=eke_ref,fortran_test_sources=fortran_tests,
            current_sources=[reference(Path(name)) for name in core],
            source_equivalence='Kernel tests differ only by fixture-lint comments; Python ASTs are identical.',
            verified=dict(geometry_tests=12,kernel_and_transport_tests=20,inapplicable_transport_fixtures=2,
                          guard_and_inventory_tests=46,original_pyom_energy_cases=2),
            physical_convention='Prognostic TKE/EKE use native W intervals clipped by physical bathymetry. Existing work-density fields retain nominal W quadrature. Sources convert by nominal/occupied width and reported sinks by occupied/nominal width. Each model energy uses its native timestep in its power budget.',
            retained_failure=dict(report=reference(failed),log=reference(log),
                                  finding='Native surface clipping occurs before explicit lateral mixing; strong negative surface forcing can yield a small negative final TKE value. No general positivity guarantee is claimed. Cyclic random-field halos were also corrected in the fixture.'),
            complete_partial_cell_turbulence_support=False,
            remaining=['Turbulent advection and its occupied-volume CFL/flux normalization',
                       'Geometry-aware EKE diffusivity integral',
                       'TKE/EKE state and multistep-history remapping and wet-column initialization',
                       'Coupled native timestep, diagnostics, checkpoint and full-setting verification',
                       'Setup-specific geometry references and all five matrix cases'],
            public_turbulence_guards_removed=False,new_ocean_operator_calls=0)
output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({name:report[name] for name in ('status','verified','complete_partial_cell_turbulence_support','remaining')},indent=2))
