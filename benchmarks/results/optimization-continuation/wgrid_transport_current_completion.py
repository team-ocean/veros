"""Bind the transport fix, physical regressions, PyOM comparison, and early global limit."""

from pathlib import Path
import ast
import hashlib
import json
import zipfile

root = Path(__file__).parent
output = root/'wgrid-transport-current-completion.json'
assert not output.exists()

def reference(path):
    return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def checked(item):
    path=Path(item['path'])
    assert reference(path)['sha256']==item['sha256'],path
    return path

def load(name):
    path=root/name
    return json.loads(path.read_text()),reference(path)

def source_archive(report):
    provenance=report['provenance']
    with zipfile.ZipFile(provenance['source_snapshot']) as archive:
        contents={name:archive.read(name) for name in archive.namelist()}
    assert {name:hashlib.sha256(raw).hexdigest() for name,raw in contents.items()}==provenance['source_sha256']
    return contents

original,original_ref=load('wgrid-transport-preflight-corrected/products.json')
pilot,pilot_ref=load('wgrid-transport-correction-scaled/products.json')
native,native_ref=load('wgrid-transport-current-verification.json')
pyom,pyom_ref=load('wgrid-pyom-runtime-verification.json')
global_case,global_ref=load('wgrid-global-frontier/products.json')
assert original['status']==global_case['status']=='measured'
assert pilot['status']==native['status']==pyom['status']=='passed'
assert native['pytest_exit_code']==pyom['pytest_exit_code']==0
for report in (original,pilot,native,pyom,global_case):
    checked(report['producer'])
    source_archive(report)
for report in (native,pyom):
    for name,ref in report['tests'].items():
        assert checked(ref).read_bytes()==Path(name).read_bytes()
assert native['provenance']['source_sha256']['veros/core/advection.py']==reference(Path('veros/core/advection.py'))['sha256']
assert pyom['provenance']['source_sha256']['veros/core/advection.py']==native['provenance']['source_sha256']['veros/core/advection.py']
assert ast.dump(ast.parse(source_archive(pyom)['veros/pyom_compat.py']))==ast.dump(ast.parse(Path('veros/pyom_compat.py').read_bytes()))
old=source_archive(original)['veros/core/advection.py']
new=source_archive(native)['veros/core/advection.py']
marker=b'@veros_kernel\ndef calculate_velocity_on_wgrid_kernel'
end=b'\n\n@veros_kernel\ndef adv_flux_superbee_wgrid'
def outside(raw):
    a=raw.index(marker);b=raw.index(end,a)
    return raw[:a]+raw[b:]
assert outside(old)==outside(new)
for case in original['cases']:
    constant=[row for row in case['scalars'] if row['field']=='constant']
    assert len(constant)==2 and min(row['maximum_tendency'] for row in constant)>1e-8
for case in pilot['cases']:
    for row in case['scalars']:
        checked(row['snapshot'])
        assert row['flux_relative_inventory_residual']<1e-13
        if row['field']=='constant':assert row['maximum_tendency']<1e-18
    assert case['column_transport']['occupied_u_error']<1e-12
    assert case['column_transport']['occupied_v_error']<1e-12
    assert case['column_transport']['surface_w_maximum']<1e-12
assert global_case['changed_sources']==['veros/core/advection.py']
checked(global_case['parent'])
for item in global_case['frontier_snapshots']:checked(item)
assert global_case['stopped_day']==global_case['diagnostic_trigger']['day']==4
assert global_case['diagnostic_trigger']['tke_relative_error']>0.1
libraries=[Path('env/verification-work/pyom/py_src/pyOM_code.cpython-314-x86_64-linux-gnu.so'),
           Path('env/verification-work/fortran/usr/lib/x86_64-linux-gnu/lapack/liblapack.so.3'),
           Path('env/verification-work/fortran/usr/lib/x86_64-linux-gnu/blas/libblas.so.3'),
           Path('env/verification-work/fortran/usr/lib/x86_64-linux-gnu/libgfortran.so.5')]
report=dict(status='passed',producer=reference(Path(__file__)),original=original_ref,pilot=pilot_ref,native=native_ref,
            pyom=pyom_ref,global_diagnostic=global_ref,production_advection=reference(Path('veros/core/advection.py')),
            pyom_compatibility=reference(Path('veros/pyom_compat.py')),fortran_libraries=[reference(path) for path in libraries],
            pyom_execution=dict(fork_plugin_disabled=True,UCX_TLS='self',surface_reference_velocity_factor=2,
                                reference_grid=[70,60,50],note='Serial self-transport avoids sandbox network/socket initialization; no MPI model decomposition is verified.'),
            native_tests=dict(passed=10,skipped=2,skip_scope='The two geometry-fraction tests apply to the partial-cell fixture.'),
            pyom_tests=dict(passed=3),pyom_source_equivalence='AST identical to the tested source; formatting only.',
            global_early_tke_relative_error=global_case['diagnostic_trigger']['tke_relative_error'],
            new_ocean_operator_calls=0,
            scope='Shared W-grid transport correction and its component verification. Native energy kernels reproduce the baseline constant-field defect and pass after correction. The independent global diagnostic remains unresolved at day four; no ten-year derivative acceptance, current-source global matrix pass, partial-cell turbulence support, or geometry case completion is inferred.')
output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
