"""Independent ordinary suffix differences for native multistep history inputs."""

from pathlib import Path
import ctypes
import functools
import gc
import hashlib
import json
import time
import traceback
from types import SimpleNamespace

import numpy as np

root = Path(__file__).resolve().parent
directory = root / "geometry-numpy-history-preparation-profile"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()


def ref(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(path=str(path), sha256=digest)


def read(name):
    path = root / name
    return json.loads(path.read_text()), ref(path)


local, local_ref = read("geometry-inverse-transpose-localization-gpu/result.json")
capture, capture_ref = read("geometry-native-post-momentum-capture-gpu/result.json")
good, good_ref = read("geometry-native-step-backend-opt0-reverse-released-gpu/result.json")
bad, bad_ref = read("geometry-native-step-checkpoint-reverse-reserve-gpu/result.json")
forward, forward_ref = read("geometry-native-step-backend-opt0-jvp-gpu/result.json")
assert all(row["status"] == "measured" for row in (local, capture, good, bad, forward))
assert capture["selected_prefix_identity_verified"] and capture["baseline_endpoint_bitwise_equal"]
for name, digest in local["provenance"]["source_sha256"].items():
    if not name.endswith("/triage.py"):
        assert ref(name)["sha256"] == digest, name
snapshot = next(row["arrays"] for row in capture["snapshots"] if row["label"] == "baseline")
seed = next(row["arrays"] for row in local["windows"] if row["start"] == 0)
for item in (snapshot, seed, forward["ordinary"], good["modes"][0]["gradient"], bad["modes"][0]["gradient"]):
    assert ref(item["path"])["sha256"] == item["sha256"]
report = dict(status="running", producer=ref(__file__), parents=[local_ref, capture_ref, good_ref, bad_ref, forward_ref],
              snapshots=snapshot, terminal_seed=seed, baseline_comparisons=[], samples=[], suffix_calls=0,
              scope="Ordinary NumPy execution of the source-verified post-momentum suffix at the saved GPU counterexample. Check cross-backend primal compatibility before finite differences on additional multistep history rays. This does not validate a GPU checkpoint workaround or establish a production remedy.")


def save():
    report["seconds"] = time.perf_counter() - started
    output.write_text(json.dumps(report, indent=2) + "\n")


save()
try:
    from veros import runtime_settings
    runtime_settings.backend = "numpy"
    runtime_settings.diskless_mode = True
    runtime_settings.mpi_comm = None
    from veros.setups.global_4deg import GlobalFourDegreeSetup
    from veros.variables import Variable
    from benchmarks.ad_demos.geometry_setup import add_reference_variables
    from benchmarks.ad_demos.provenance import collect
    from thermodynamic_suffix_override import install

    model = GlobalFourDegreeSetup()
    state = model.state
    with state.settings.unlock():
        model.set_parameter(state)
        state.settings.enable_partial_cells = True
        state.settings.enable_streamfunction = False
        state.settings.enable_neutral_nonstable_zero_slope = True
    for name in ("heat_mean", "heat_seasonal", "wind_mean", "wind_seasonal", "salt_mean", "salt_seasonal"):
        state.var_meta["research_" + name] = Variable(name, ("xt", "yt"))
    for name in ("heat_input", "salt_input", "closure_scale", "closure_state"):
        state.var_meta["research_" + name] = Variable(name, None)
    add_reference_variables(state)
    state.initialize_variables()
    wrapper = SimpleNamespace(_step_dynamics=model._step_dynamics)
    report["suffix"] = install(wrapper, directory)
    model._step_dynamics = wrapper._step_dynamics
    model._setup_done = True
    report["settings"] = dict(state.settings.items())
    import resource, sys
    import psutil
    report.update(status="profiled", phase="before_provenance_collection", rss_mib=psutil.Process().memory_info().rss/2**20, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, jax_imported="jax" in sys.modules, jax_numpy_imported="jax.numpy" in sys.modules, variables_bytes=sum(value.nbytes for value in state.variables.values()))
    save()
    print(json.dumps({key:report[key] for key in ("status", "rss_mib", "peak_rss_mib", "jax_imported", "variables_bytes")}))
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
