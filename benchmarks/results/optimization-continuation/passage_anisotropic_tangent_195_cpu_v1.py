"""Run the frozen tangent protocol at 195 m after auditing the ordinary branches."""

import json
from pathlib import Path
import sys

import numpy as np

from passage_anisotropic_tangent_cpu_v1_verify import measure, section_area
from passage_prescribed_density_runtime_v1 import checked


def branches(spec, report):
    depth, cuts = spec["anchor_depth_m"], spec["cuts_m"]
    archived = json.loads(checked(spec["finite_report"]).read_text())
    base, velocity = measure(archived["depths"][str(depth)]["along"], cuts, depth)
    wet = section_area(depth) > 0
    evidence = {}
    for trial, lane in report["ordinary"].items():
        values, u = measure(lane, cuts, float(trial))
        evidence[trial] = dict(paired_selector_changes=((base[:, 2] < 0) != (values[:, 2] < 0)).tolist(),
            wet_velocity_sign_changes=((np.sign(u) != np.sign(velocity)) & wet).sum(axis=(1, 2)).tolist(),
            net_transport_sv=values[:, 2].tolist())
    return evidence


def main():
    _, specification, output = (Path(value).resolve() for value in sys.argv[1:])
    spec = json.loads(specification.read_text())
    source = checked(spec["previous_tangent_worker"])
    text = source.read_text()
    old = '''    report["stage"] = "coupled_155m_tangent"
    save()
    tangent(output / "tangent", parent_spec, spec, report, save)
'''
    assert text.count(old) == 1
    text = text.replace(old, "")
    finish = '    report.update(status="measured", stage="complete")'
    assert text.count(finish) == 1
    text = text.replace(finish, '''    report["ordinary_branch_audit"] = branches(spec, report)
    report["stage"] = "coupled_195m_tangent"
    save()
    tangent(output / "tangent", parent_spec, spec, report, save)
''' + finish)
    variant = output.with_name(output.name + "-worker-variant.py")
    with variant.open("x") as stream:
        stream.write(text)
    namespace = {"__file__": __file__, "__name__": "_aperture_195_worker", "branches": branches}
    exec(compile(text, str(variant), "exec"), namespace)
    namespace["main"]()


if __name__ == "__main__":
    main()
