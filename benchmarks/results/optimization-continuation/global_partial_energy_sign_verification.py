"""Verify active energy signs and reconstruct the native first-step TKE column."""

from pathlib import Path
import hashlib
import json
import zipfile
import numpy as np

root = Path(__file__).parent
parent = root / "global-partial-energy-sign/products.json"
output = root / "global-partial-energy-sign-verification.json"
assert not output.exists()
prior = json.loads(parent.read_text())
assert prior["status"] == "measured"


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(ref):
    path = Path(ref["path"])
    assert reference(path)["sha256"] == ref["sha256"]
    return path


checked(prior["producer"])
with zipfile.ZipFile(prior["provenance"]["source_snapshot"]) as archive:
    sources = {name: hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()}
assert sources == prior["provenance"]["source_sha256"]
assert all(reference(Path(name))["sha256"] == digest for name, digest in sources.items() if name.startswith("veros/"))
for ref in prior["snapshots"]:
    checked(ref)
columns = []
for case in ("midpoint_partial_cells", "full_cell_limit"):
    paths = {sign: next(Path(r["path"]) for r in prior["snapshots"] if Path(r["path"]).name == f"{case}-tke-day-1-{sign}.npz") for sign in ("before", "after")}
    with np.load(paths["before"]) as old, np.load(paths["after"]) as current:
        wet = current["maskW"][2:-2, 2:-2].astype(bool)
        before = old["tke"][2:-2, 2:-2, :, int(old["tau"])]
        after = current["tke"][2:-2, 2:-2, :, int(current["tau"])]
        np.testing.assert_array_equal(before[wet], 0)
        first = prior["first_negative"][case + ":tke"]
        assert first["day"] == 1
        assert int(np.sum(after[wet] < -1e-12)) == first["below_minus_1e12_cells"]
        np.testing.assert_equal(float(after[wet].min()), first["minimum"])
        i, j, k = first["minimum_interior_index"]
        i, j = i + 2, j + 2
        bottom = int(current["kbot"][i, j]) - 1
        q = current["tke"][i, j, :, int(current["tau"])].copy()
        width = np.maximum(0, np.append(current["zt"][1:], 0) - np.maximum(current["zt"], -current["ht"][i, j]))
        nominal = current["dzw"].copy()
        nominal[-1] *= 0.5
        momentum_dt, alpha = 1800., 30.
        delta = momentum_dt / current["dzt"][1:] * alpha * .5 * (current["kappaM"][i, j, :-1] + current["kappaM"][i, j, 1:])
        matrix = np.eye(q.size)
        for level in range(bottom, q.size):
            if level > bottom:
                matrix[level, level] += delta[level - 1] / width[level]
                matrix[level, level - 1] = -delta[level - 1] / width[level]
            if level < q.size - 1:
                matrix[level, level] += delta[level] / width[level]
                matrix[level, level + 1] = -delta[level] / width[level]
        terms = (("K_diss_v", 1), ("P_diss_v", -1), ("P_diss_adv", -1), ("P_diss_nonlin", -1),
                 ("eke_diss_iw", 1), ("eke_diss_tke", 1), ("K_diss_bot", 1))
        forcing = sum(current[name][i, j] * sign for name, sign in terms)
        rhs = momentum_dt * forcing * nominal / np.where(width > 0, width, 1)
        rhs[-1] += momentum_dt * current["forc_tke_surface"][i, j] / width[-1]
        # Surface clipping is applied after the implicit solve in the native model.
        q[-1] -= momentum_dt * current["tke_surf_corr"][i, j] / width[-1]
        np.testing.assert_array_equal(current["dtke"][i, j, :, int(old["tau"])], 0)
        solved = np.linalg.solve(matrix[bottom:, bottom:], rhs[bottom:])
        np.testing.assert_allclose(solved, q[bottom:], rtol=1e-13, atol=1e-20)
        assert forcing[k] < 0 and solved[k - bottom] < -1e-5
        columns.append(dict(case=case, index=[i - 2, j - 2, k], bottom_index=bottom,
                            maximum_absolute_solution_error=float(np.max(abs(solved - q[bottom:]))),
                            old_tke=0., net_source=float(forcing[k]), rhs=float(rhs[k]),
                            native_tke=float(q[k]), independently_solved_tke=float(solved[k - bottom]),
                            source_terms={name:float(current[name][i, j, k]) for name, _ in terms}))
report = dict(
    status="passed", producer=reference(Path(__file__)), parent=reference(parent),
    active_wet_tke_signs_verified=True, independent_first_step_columns=columns,
    negative_threshold=-1e-12,
    raw_key_note="The raw below_minus_1e12_cells key counts values below -1e-12; the producer code and this independent recount define the threshold.",
    global_default_energy_positivity_passed=False, full_cell_limit_also_has_negative_energies=True,
    finding="Both matched global runs develop active negative TKE/EKE on day one. The most negative TKE column starts from zero, has a net buoyancy-work sink, zero advective tendency, and is reproduced by an independent implicit column solve to below 7e-21. The result is not solely caused by occupied-volume discretization. Finite primal values and CFL below one do not establish energetic admissibility. A positivity remedy would require an explicit model/initialization or energy-transfer policy and separate validation; no remedy or unique ten-year derivative explanation is asserted.",
    new_ocean_operator_calls=0, geometry_matrix_cases_cleared=0,
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({key: report[key] for key in ("status", "global_default_energy_positivity_passed", "independent_first_step_columns")}, indent=2))
