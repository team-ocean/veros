"""Audit physical coarse/fine domains in the preserved closure references."""

from pathlib import Path
import ast
import hashlib
import json
import zipfile
import numpy as np

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax.numpy as jnp
from veros.core.numerics import u_centered_grid

root = Path(__file__).parent
output = root / "reference-domain-alignment-audit.json"
assert not output.exists()
parents = {
    "closure_local": root.parent / "optimization-m2/analytic-reference-verification/closure_local.json",
    "closure_trajectory": root.parent / "optimization-m2/analytic-reference-verification/closure_trajectory.json",
    "closure_equilibrium": root / "closure-equilibrium-current/result.json",
    "closure_seasonal": root.parent / "optimization-m2/analytic-reference-verification/closure_seasonal.json",
    "closure_statistics": root / "statistics-closure/result.json",
}


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def method(raw, cls, name):
    tree = ast.parse(raw)
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    return ast.dump(next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == name))


def centres(n, width, origin):
    zero = jnp.zeros(n + 4)
    _, centre, face = u_centered_grid(jnp.full(n+4, width), zero, zero, zero)
    return np.asarray(centre + origin - face[2])[2:-2]


report = dict(status="passed", producer=reference(Path(__file__)), cases=[],
              current_numerics=reference(Path("veros/core/numerics.py")),
              current_setup=reference(Path("benchmarks/ad_demos/adjusted_basin.py")),
              criterion="A nested refinement must retain the coarse physical boundary faces. Inventory agreement by array index does not establish spatial alignment.",
              new_ocean_operator_calls=0, new_root_solves=0)
for case, path in parents.items():
    parent = json.loads(path.read_text())
    reference_data = parent["metrics"]["refined_reference"]
    coarse, fine = parent["metrics"]["model_settings"], reference_data["native_fine_settings"]
    assert parent["config"]["setup"] == "adjusted_basin" and parent["config"]["mode"] == "study"
    assert not coarse["coord_degree"] and not fine["coord_degree"] and not coarse["enable_cyclic_x"]
    assert (fine["nx"],fine["ny"],fine["nz"]) == (2*coarse["nx"],2*coarse["ny"],2*coarse["nz"])
    with zipfile.ZipFile(parent["provenance"]["source_snapshot"]) as archive:
        raw = archive.read("benchmarks/ad_demos/adjusted_basin.py")
        assert hashlib.sha256(raw).hexdigest() == parent["provenance"]["source_sha256"]["benchmarks/ad_demos/adjusted_basin.py"]
        assert method(raw,"AdjustedBasinSetup","set_grid") == method(Path("benchmarks/ad_demos/adjusted_basin.py").read_bytes(),"AdjustedBasinSetup","set_grid")
        raw = archive.read("veros/core/numerics.py")
        tree = ast.parse(raw)
        old = ast.dump(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="u_centered_grid"))
        current = ast.parse(Path("veros/core/numerics.py").read_bytes())
        assert old == ast.dump(next(n for n in current.body if isinstance(n,ast.FunctionDef) and n.name=="u_centered_grid"))
    dataset = Path(reference_data["dataset"])
    assert reference(dataset)["sha256"] == reference_data["sha256"]
    row = dict(case=case, parent=reference(path), dataset=reference(dataset), config=parent["config"], axes={},
               recorded_checks_retained=True, same_physical_domain_reference_valid=False)
    with np.load(dataset) as data:
        for axis, span, dimension in (("x",160000.,"nx"),("y",200000.,"ny")):
            nc,nf = coarse[dimension],fine[dimension]
            wc,wf = span/nc,span/nf
            origin_c,origin_f = coarse[axis+"_origin"],fine[axis+"_origin"]
            coarse_centre = centres(nc,wc,origin_c)
            fine_centre = np.asarray(data["fine_"+axis+"t"])
            np.testing.assert_array_equal(fine_centre,centres(nf,wf,origin_f))
            c_bounds = [float(coarse_centre[0]-wc/2),float(coarse_centre[-1]+wc/2)]
            f_bounds = [float(fine_centre[0]-wf/2),float(fine_centre[-1]+wf/2)]
            block_shift = fine_centre.reshape(nc,2).mean(axis=1)-coarse_centre
            np.testing.assert_allclose(block_shift,wc/2,rtol=0,atol=1e-10)
            np.testing.assert_allclose(np.asarray(f_bounds)-c_bounds,wc/2,rtol=0,atol=1e-10)
            corrected_origin = origin_c-wc+wf
            corrected = centres(nf,wf,corrected_origin)
            np.testing.assert_allclose(corrected.reshape(nc,2).mean(axis=1),coarse_centre,rtol=0,atol=1e-10)
            row["axes"][axis] = dict(coarse_boundary_m=c_bounds,fine_boundary_m=f_bounds,
                                    maximum_parent_block_centre_offset_m=float(np.max(abs(block_shift))),
                                    coarse_origin_m=origin_c,recorded_fine_origin_m=origin_f,
                                    aligned_fine_origin_m=corrected_origin)
    report["cases"].append(row)
report["finding"] = "All five saved closure references translate the Cartesian fine domain by 10 km in both axes. Their saved fine coordinates match the native grid convention with unchanged origin; the same-domain origin must instead shift by minus one fine-cell width. Their fitted results, column bounds, roots and spectra remain evidence for their recorded datasets, but do not complete independent same-domain refinement validation. Corrected references and affected case outcomes must be revalidated."
report["reference_validations_reopened"] = list(parents)
output.write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(dict(status=report["status"],reopened=report["reference_validations_reopened"],example=report["cases"][0]["axes"]),indent=2))
