"""Verify the changed native execution caused by observing Redi sums."""

from pathlib import Path
import ast
import copy
import hashlib
import json
import time

import numpy as np

root = Path(__file__).resolve().parent
output = root / "geometry-redi-observer-verification.json"
assert not output.exists()
started = time.perf_counter()


def ref(path):
    path = Path(path)
    with path.open("rb") as stream:
        return dict(path=str(path), sha256=hashlib.file_digest(stream, "sha256").hexdigest())


def verify(item):
    assert ref(item["path"])["sha256"] == item["sha256"]


paths = [root / name for name in ("geometry-native-step-redi-observer-gpu/result.json",
         "geometry-native-step-redi-observer-gpu-guard.json", "geometry-native-step-backend-opt0-reverse-released-gpu/result.json",
         "geometry-native-step-backend-opt0-jvp-gpu/result.json", "geometry-native-mixing-reduction-gpu/result.json",
         "geometry-coefficient-replay-reconstruction.json")]
observed, guard, good, forward, reduction, reconstruction = [json.loads(path.read_text()) for path in paths]
assert observed["status"] == "measured" and observed["observation_replay_accepted"] is False
assert "status" not in guard and "stop_reason" not in guard
assert reconstruction["status"] == "passed"
verify(observed["producer"])
for key in ("original_source", "generated_source"):
    verify(observed["redi_override"][key])
source = Path(observed["redi_override"]["original_source"]["path"])
function = next(node for node in ast.parse(source.read_text()).body if isinstance(node, ast.FunctionDef) and node.name == "isoneutral_diffusion_pre")
expected = copy.deepcopy(function)
index = next(i for i, node in enumerate(expected.body) if isinstance(node, ast.Return))
expected.body.insert(index, ast.parse("jax.debug.callback(observe_redi, vs.K_33, sumx, sumy, ordered=True)").body[0])
actual = ast.parse(Path(observed["redi_override"]["generated_source"]["path"]).read_text())
assert ast.dump(ast.Module(body=[expected], type_ignores=[])) == ast.dump(actual)
verify(observed["modes"][0]["gradient"])
verify(good["modes"][0]["gradient"])
with np.load(observed["modes"][0]["gradient"]["path"]) as a, np.load(good["modes"][0]["gradient"]["path"]) as b:
    assert set(a.files) == set(b.files) and len(a.files) == 124
    assert all(a[name].tobytes() == b[name].tobytes() for name in a.files)
verify(forward["ordinary"])
assert len(observed["redi_records"]) == 2
with np.load(forward["ordinary"]["path"]) as ordinary:
    for item in observed["redi_records"]:
        verify(item)
        assert item["phase"] == "checkpoint"
        with np.load(item["path"]) as record:
            assert record["coefficient"].tobytes() == ordinary["K_33"].tobytes()
verify(reduction["input_arrays"])
with np.load(reduction["input_arrays"]["path"]) as arrays:
    a, b, c = [arrays[f"coefficient_{index}"] for index in range(3)]
    transpose = (np.concatenate((np.zeros_like(c[..., :1]), c[..., :-1]), axis=-1), b,
                 np.concatenate((a[..., 1:], np.zeros_like(a[..., :1])), axis=-1))
errors = []
for index in (4, 5):
    item = observed["transpose_records"][index]
    verify(item)
    with np.load(item["path"]) as arrays:
        error = max(float(np.max(abs(arrays[name] - expected))) for name, expected in zip(("lower", "diagonal", "upper"), transpose))
        assert error < 1e-14
        errors.append(error)
assert np.isclose(observed["modes"][0]["contraction"], observed["jvp_contraction"], rtol=1e-5, atol=1e-9)
result = dict(status="passed", producer=ref(__file__), parents=[ref(path) for path in paths],
              exact_observer_ast_verified=True, original_execution_observation_rejected=True,
              all_124_gradient_fields_bitwise_backend_opt0=True, redi_coefficient_bitwise_ordinary=True,
              redi_transpose_matrix_maximum_errors=errors,
              native_jvp=observed["jvp_contraction"], observed_adjoint=observed["modes"][0]["contraction"],
              resource_budget=guard["resource_budget"], new_ocean_steps=0, completed_case=False,
              seconds=time.perf_counter() - started,
              scope="Observing K33 and its directional sums changes the native reverse to the agreeing backend-opt0 gradient bitwise, returns the ordinary K33 field bitwise, and restores the ordinary Redi transpose matrices. Because the gradient changes, these observations cannot identify the K33 value in the original failing execution. They motivate a separate callback-free sum-boundary experiment, without establishing that remedy or a unique compiler pass.")
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key: result[key] for key in ("status", "original_execution_observation_rejected", "all_124_gradient_fields_bitwise_backend_opt0", "seconds")}))
