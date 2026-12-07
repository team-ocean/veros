"""Recheck native inverse composition with optimization zero confined to reverse executables."""

from pathlib import Path
import ast
import copy
import hashlib
import importlib.metadata
import json
import os
import time
import traceback
import zipfile

root = Path(__file__).resolve().parent
parent_path = root / "geometry-trajectory-deterministic-gpu-serial-compile/result.json"
parent = json.loads(parent_path.read_text())
assert parent["status"] == "error" and len(parent["checks"]) == 7
assert [check["name"] for check in parent["checks"] if not check["passed"]] == ["forward/reverse directional derivative"]
metadata_path = root / "geometry-history-probe-verification.json"
metadata_proof = json.loads(metadata_path.read_text())
assert metadata_proof["status"] == "passed"
assert hashlib.sha256(Path(metadata_proof["producer"]["path"]).read_bytes()).hexdigest() == metadata_proof["producer"]["sha256"]
metadata_name = "benchmarks/ad_demos/provenance.py"
metadata = metadata_proof["metadata_compatibility"]
assert metadata["before_sha256"] == parent["provenance"]["source_sha256"][metadata_name]
assert metadata["after_sha256"] == hashlib.sha256(Path(metadata_name).read_bytes()).hexdigest()
assert metadata["matches_controlled_function_ast"]
for name, digest in parent["provenance"]["source_sha256"].items():
    if name not in (metadata_name, "benchmarks/ad_demos/triage.py"):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
local_path = root / "geometry-inverse-transpose-localization-gpu/result.json"
local = json.loads(local_path.read_text())
assert local["status"] == "measured"
proof_path = root / "geometry-backend-execution-verification.json"
proof = json.loads(proof_path.read_text())
assert proof["status"] == "passed" and all(row["passes"] for row in proof["field_comparisons"])
assert proof["projected_and_restricted_salt_bitwise_equal"]
assert hashlib.sha256(Path(proof["producer"]["path"]).read_bytes()).hexdigest() == proof["producer"]["sha256"]
for item in proof["parents"]:
    assert hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest() == item["sha256"]
for name, version in parent["provenance"]["versions"].items():
    assert importlib.metadata.version(name) == version, name
for name, digest in parent["provenance"]["native_extensions"].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
for asset in parent["provenance"]["assets"].values():
    if asset.get("present"):
        assert hashlib.sha256(Path(asset["path"]).read_bytes()).hexdigest() == asset["sha256"]
os.environ["XLA_FLAGS"] = parent["config"]["xla_flags"]
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  XLA_PYTHON_CLIENT_MEM_FRACTION="0.90", JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
from benchmarks.ad_demos.baseline import configure
configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos import finite_response, research
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from veros.checkpointing import CheckpointedIntegrator

directory = root / "geometry-inverse-selective-backend-opt0-composition-gpu"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()
config = dict(parent["config"], artifact_directory=str(directory), xla_flags=os.environ["XLA_FLAGS"], execution_variant=parent["config"]["execution_variant"] + "_reverse_backend_opt0")
report = dict(
    status="running", config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=directory / "sources"), tangents=[], windows=[], completed_case=False,
    metadata_source_compatibility=dict(path=str(metadata_path), sha256=hashlib.sha256(metadata_path.read_bytes()).hexdigest()),
    execution_proof=dict(path=str(proof_path), sha256=hashlib.sha256(proof_path.read_bytes()).hexdigest()),
    scope="Recompute the original failed thirty-day inverse composition at zero controls with only backend optimization disabled. Preserve physical equations, native full-state checkpoint pullbacks, observation boundaries, objective, controls, deterministic execution and original tolerances. Save all boundary products and verify every ten-step transpose identity as well as the complete objective. This tests a scoped execution workaround, not a unique compiler cause or full geometry optimization.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def ref(path):
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def write_carries(path, **carries):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for prefix, carry in carries.items():
            for name, value in carry.variables.items():
                if value.dtype == jax.dtypes.float0 or not np.issubdtype(value.dtype, np.floating):
                    continue
                with archive.open(prefix + "_" + name + ".npy", "w", force_zip64=True) as stream:
                    np.lib.format.write_array(stream, np.asarray(value), allow_pickle=False)


def capture_tangent(boundary, carry, tangent):
    path = directory / f"tangent-{boundary}.npz"
    write_carries(path, value=carry, tangent=tangent)
    report["tangents"].append(dict(boundary=int(boundary), arrays=ref(path)))
    save()


def capture_initial_cotangent(adjoint, parameter_gradient):
    assert report["windows"][-1]["start"] == 0
    report["initial_cotangent"] = report["windows"][-1]["arrays"]
    report["initial_parameter_cotangent"] = {name: float(value) for name, value in parameter_gradient.items()}
    save()


save()
try:
    original_init = CheckpointedIntegrator.__init__
    def reverse_opt0_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._reverse = jax.jit(self._reverse.__wrapped__, compiler_options={"xla_backend_optimization_level": 0})
    CheckpointedIntegrator.__init__ = reverse_opt0_init
    report["reverse_compiler_options"] = {"xla_backend_optimization_level": 0}
    report["scope"] = "Original process-wide XLA flags, ordinary and tangent execution, with backend optimization zero confined to each native one-step checkpoint reverse executable. Recheck all three original checkpoint windows and the thirty-day inverse transpose, preserving original boundaries and criteria. This tests a selective compilation remedy and does not complete the geometry program."
    save()
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    response = Response(ocean, jnp.asarray([12, 13, 14, 15]), config)
    audit = parent["metrics"]["gradient_audits"][0]
    direction = jnp.asarray(audit["direction"])
    tree = ast.parse(Path("benchmarks/ad_demos/research.py").read_text())
    prefix = copy.deepcopy(next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "fit_controls"))
    index = next(index for index, node in enumerate(prefix.body) if isinstance(node, ast.Assign)
                 and any(isinstance(item, ast.Name) and item.id == "initial_gradient" for target in node.targets for item in ast.walk(target)))
    prefix.body = prefix.body[:index] + [ast.Return(value=ast.Tuple(elts=[ast.Name(id="loss", ctx=ast.Load()), ast.Name(id="point", ctx=ast.Load())], ctx=ast.Load()))]
    namespace = dict(vars(research))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[prefix], type_ignores=[])), "inverse-prefix", "exec"), namespace)
    loss, point = namespace["fit_controls"](response, Checks(), geometry=True)
    assert np.array_equal(point, audit["point"])
    source = ast.parse(Path("benchmarks/ad_demos/finite_response.py").read_text())
    cls = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "FiniteResponse")
    methods = {node.name: copy.deepcopy(node) for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in ("jvp", "vjp")}
    for method in methods.values():
        method.decorator_list = []
    phase = next(node for node in methods["jvp"].body if isinstance(node, ast.For))
    index = next(index for index, node in enumerate(phase.body) if isinstance(node, ast.Assign) and ast.unparse(node) == "previous = 0")
    phase.body.insert(index + 1, ast.parse("capture_tangent(0, carry, dc)").body[0])
    boundaries = next(node for node in phase.body if isinstance(node, ast.For))
    boundaries.body.insert(1, ast.parse("capture_tangent(boundary, carry, dc)").body[0])
    phase = next(node for node in methods["vjp"].body if isinstance(node, ast.For))
    index = next(index for index, node in enumerate(phase.body) if isinstance(node, ast.Assign)
                 and any(isinstance(item, ast.Name) and item.id == "pullback" for target in node.targets for item in ast.walk(target)))
    phase.body.insert(index, ast.parse("capture_initial_cotangent(adjoint, parameter_gradient)").body[0])
    namespace = dict(vars(finite_response), capture_tangent=capture_tangent, capture_initial_cotangent=capture_initial_cotangent)
    exec(compile(ast.fix_missing_locations(ast.Module(body=list(methods.values()), type_ignores=[])), "observed-native-products", "exec"), namespace)
    finite_response.FiniteResponse.jvp, finite_response.FiniteResponse.vjp = namespace["jvp"], namespace["vjp"]
    original_checkpoint = CheckpointedIntegrator.value_and_grad

    def checkpoint(self, initial, **kwargs):
        start = round(float(initial.variables.time) / ocean.dt)
        end = start + kwargs["n_steps"]
        result = original_checkpoint(self, initial, **kwargs)
        path = directory / f"adjoint-{start}-{end}.npz"
        write_carries(path, gradient=result.gradient, terminal=kwargs["terminal_cotangent"])
        row = dict(start=start, end=end, arrays=ref(path), endpoint_comparisons=[])
        tangent = next(item for item in report["tangents"] if item["boundary"] == end)
        with np.load(tangent["arrays"]["path"]) as ordinary:
            for name, value in result.final.variables.items():
                if not np.issubdtype(value.dtype, np.floating):
                    continue
                actual, expected = np.asarray(value), ordinary["value_" + name]
                row["endpoint_comparisons"].append(dict(field=name, bitwise_equal=bool(np.array_equal(actual, expected)),
                    maximum_relative_error=float(np.max(abs(actual - expected))) / max(1, float(np.max(abs(expected))))))
        row["parameter_gradient"] = {name: float(value) for name, value in result.parameter_gradient.items()}
        initial_tangent = next(item for item in report["tangents"] if item["boundary"] == start)
        with np.load(initial_tangent["arrays"]["path"]) as before, np.load(tangent["arrays"]["path"]) as after:
            def dot(carry, arrays):
                return float(np.sum([np.sum(np.asarray(value, dtype=np.longdouble) * arrays["tangent_" + name].astype(np.longdouble), dtype=np.longdouble) for name, value in carry.variables.items() if np.issubdtype(value.dtype, np.floating)], dtype=np.longdouble))
            row["jvp_contraction"] = dot(kwargs["terminal_cotangent"], after)
            row["adjoint_contraction"] = dot(result.gradient, before)
        row["transpose_matches"] = bool(np.isclose(row["jvp_contraction"], row["adjoint_contraction"], rtol=1e-5, atol=1e-9))
        report["windows"].append(row)
        save()
        return result

    CheckpointedIntegrator.value_and_grad = checkpoint
    report["phase"] = "native_jvp"
    save()
    value, tangent = loss.jvp(point, direction)
    report.update(jvp_value=float(value), jvp=float(tangent))
    report["phase"] = "native_vjp"
    save()
    value, gradient = loss.value_and_grad(point)
    report.update(vjp_value=float(value), gradient=np.asarray(gradient).tolist(),
                  adjoint_contraction=float(jnp.vdot(gradient, direction)), direction=np.asarray(direction).tolist(),
                  status="measured", phase="complete")
    report["original_rtol"], report["original_atol"] = 1e-5, 1e-9
    report["complete_objective_transpose_matches"] = bool(np.isclose(report["jvp"], report["adjoint_contraction"], rtol=1e-5, atol=1e-9))
    report["windows_transpose_match"] = all(row["transpose_matches"] for row in report["windows"])
    report["all_window_primals_bitwise"] = all(check["bitwise_equal"] for row in report["windows"] for check in row["endpoint_comparisons"])
    report["original_jvp_matches"] = bool(np.isclose(report["jvp"], local["jvp"], rtol=1e-5, atol=1e-9))
    report["scoped_composition_passes"] = all(report[name] for name in ("complete_objective_transpose_matches", "windows_transpose_match", "all_window_primals_bitwise", "original_jvp_matches"))
    report["boundary_original_comparisons"] = []
    for actual in report["tangents"]:
        expected = next(row for row in local["tangents"] if row["boundary"] == actual["boundary"])
        assert hashlib.sha256(Path(expected["arrays"]["path"]).read_bytes()).hexdigest() == expected["arrays"]["sha256"]
        with np.load(actual["arrays"]["path"]) as new, np.load(expected["arrays"]["path"]) as old:
            assert set(new.files) == set(old.files)
            report["boundary_original_comparisons"].append(dict(boundary=actual["boundary"], bitwise_fields={name:new[name].tobytes() == old[name].tobytes() for name in new.files}))
    report["all_original_boundaries_bitwise"] = all(all(row["bitwise_fields"].values()) for row in report["boundary_original_comparisons"])
    report["scoped_composition_passes"] &= report["all_original_boundaries_bitwise"]
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
