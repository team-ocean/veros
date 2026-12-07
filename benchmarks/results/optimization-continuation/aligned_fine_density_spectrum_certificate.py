"""Bind the full represented spectrum to native modes and history checks."""

from pathlib import Path
import hashlib
import json
import time
import zipfile

import numpy as np

root = Path(__file__).parent
output = root / 'aligned-fine-density-spectrum-certificate.json'
assert not output.exists()
started = time.perf_counter()

def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def checked(item):
    path = Path(item['path'])
    assert reference(path)['sha256'] == item['sha256'], path
    return path

def load(name):
    path = root / name
    data = json.loads(path.read_text())
    checked(data['producer'])
    return data, reference(path)

def archive(record):
    p = record['provenance']
    with zipfile.ZipFile(p['source_snapshot']) as source:
        observed = {name: hashlib.sha256(source.read(name)).hexdigest() for name in source.namelist()}
    assert observed == p['source_sha256']
    return observed

matrix, matrix_ref = load('aligned-fine-density-sparse-jacobian/products.json')
spectrum, spectrum_ref = load('aligned-fine-density-dense-spectrum/products.json')
native, native_ref = load('aligned-fine-density-native-verification/products.json')
reduction, reduction_ref = load('aligned-fine-density-reduction/products.json')
assert matrix['status'] == native['status'] == reduction['status'] == 'passed'
assert matrix["root_gate_passed"] and max(matrix["root_residual"], native["root_residual"], reduction["root_residual"]) < 1e-12
assert spectrum['status'] == 'measured' and spectrum['phase'] == 'complete'
assert spectrum['parent'] == native['matrix_parent'] == matrix_ref
assert matrix['coordinate_source'] == native['coordinate_source'] == reduction['reduction_source']
checked(reduction['reduction_source'])
assert matrix['parent'] == native['parent'] == reduction['parent']
assert reduction['reduced_dimension'] == spectrum['dimension'] == matrix['reduced_dimension'] == 20224
assert reduction['full_dimension'] == 76032
assert len(reduction['pressure_history_columns']) == 320
assert max(reduction['pressure_history_columns']) < 1e-12
assert len(reduction['inactive_checks']) == len(reduction['image_checks']) == 3
for row in reduction['inactive_checks']:
    assert len(row['retained_maxima']) == 3 and max(row['retained_maxima']) < 1e-11
    assert row['three_step_norm_ratio'] < 1e-12
assert max(row['relative_kinematic_error'] for row in reduction['image_checks']) < 1e-12
native_sources, reduction_sources = archive(native), archive(reduction)
for name, digest in native_sources.items():
    if name.startswith('veros/core/'):
        assert digest == reduction_sources[name]
for key in ('versions', 'runtime', 'native_extensions'):
    assert native['provenance'][key] == reduction['provenance'][key]
for name in ('local_matrix', 'pressure_insertion', 'pressure_rows', 'layout_snapshot'):
    checked(matrix[name])
assert len(matrix['holdouts']) == 4
assert max(row['relative_error'] for row in matrix['holdouts']) < 1e-10
with np.load(checked(spectrum['snapshot'])) as data:
    values = data['values']
assert values.shape == (20224,) and np.isfinite(values).all()
with np.load(checked(native['snapshot'])) as data:
    native_values = data['values']
    full_vectors, full_images = data['full_vectors'], data['full_images']
assert full_vectors.shape == full_images.shape == (8, 76032)
assert np.isfinite(full_vectors).all() and np.isfinite(full_images).all()
residuals = np.linalg.norm(full_images-native_values[:, None]*full_vectors, axis=1)/np.linalg.norm(full_vectors, axis=1)
assert np.all(residuals < np.minimum(1e-5, abs(1-abs(native_values))))
selected = values[np.argsort(abs(values))[::-1][:4]]
used, matches = set(), []
for value in selected:
    index = next(int(i) for i in np.argsort(abs(native_values-value)) if int(i) not in used)
    used.add(index)
    distance = float(abs(native_values[index]-value))
    assert distance < 1e-8
    matches.append(dict(dense_value=[float(value.real), float(value.imag)],
                        native_value=[float(native_values[index].real), float(native_values[index].imag)],
                        value_difference=distance, original_full_state_residual=float(residuals[index])))
radius = float(np.max(abs(values)))
assert radius == spectrum['spectral_radius']
report = dict(status='passed', producer=reference(Path(__file__)), matrix=matrix_ref, spectrum=spectrum_ref,
              native=native_ref, reduction=reduction_ref, full_dimension=76032, represented_dimension=20224,
              finite_eigenvalues=int(values.size), spectral_radius=radius,
              eigenvalues_on_or_outside_unit_circle=int(np.sum(abs(values)>=1)), dominant_matches=matches,
              original_inverse_residual=native['full_inverse_original_equation_residual'],
              source_archives_verified=True, new_ocean_operator_calls=0, seconds=time.perf_counter()-started,
              history_argument='The native image satisfies current-w continuity. On this image space the retained coordinates and omitted histories form a triangular decomposition: omitted histories have no retained feedback and are nilpotent after three steps. Current T/S/u/v, previous AB tendencies, and current surface pressure supply the represented block. Source dependency structure plus the recorded native probes support this reduction; the probes alone are not an exhaustive full-Jacobian assembly.',
              scope='Numerical stability certificate for the recorded saved basin root. All represented eigenvalues are computed, their largest-modulus values match original full-state eigenpairs, and omitted-history structure is separately checked. Reuse at a fresh root still requires independently verified native operator products. This does not certify a fitted coarse branch, closure transfer, or a completed matrix case.')
output.write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report, indent=2))
