"""Apply the established tangent verifier and retain any paired branch crossings."""

import json
from pathlib import Path

from passage_prescribed_density_runtime_v1 import checked

ROOT = Path(__file__).resolve().parent
PREFIX = "passage-anisotropic-tangent-195-cpu-v1"


def main():
    report = json.loads((ROOT / PREFIX / "result.json").read_text())
    spec = json.loads(checked(report["specification"]).read_text())
    source = checked(spec["previous_tangent_verifier"])
    text = source.read_text()
    changes = (
        ('PREFIX = "passage-anisotropic-tangent-cpu-v1"',
         'PREFIX = "passage-anisotropic-tangent-195-cpu-v1"'),
        ("endpoints, locked_directions, speed_sign_changes = [], [], []",
         "endpoints, locked_directions, speed_sign_changes, paired_changes = [], [], [], []"),
        ("assert np.array_equal(native[:, 0] < native[:, 1], base[:, 0] < base[:, 1])",
         """selected = ((native[:, 0] < native[:, 1]) != (base[:, 0] < base[:, 1])).tolist()
            paired_changes.append(selected)
            audited = report["ordinary_branch_audit"][str(trial_depth)]
            assert audited["paired_selector_changes"] == selected"""),
        ("speed_sign_changes.append(changed.sum(axis=(1, 2)).tolist())",
         """speed_sign_changes.append(changed.sum(axis=(1, 2)).tolist())
            assert audited["wet_velocity_sign_changes"] == speed_sign_changes[-1]"""),
        ("error_sv_per_m=errors.tolist(), pass_by_section=passed.tolist(), wet_velocity_sign_changes=speed_sign_changes,",
         """error_sv_per_m=errors.tolist(), pass_by_section=passed.tolist(), wet_velocity_sign_changes=speed_sign_changes,
            paired_selector_changes=paired_changes,"""),
        ('passes = all(np.asarray(row["pass_by_section"]).all() for row in comparisons)',
         '''numerical_passes = all(np.asarray(row["pass_by_section"]).all() for row in comparisons)
    selectors_unchanged = all(not np.asarray(row["paired_selector_changes"]).any() for row in comparisons)
    passes = numerical_passes and selectors_unchanged'''),
        ("local_tangent_passes=passes,",
         """local_tangent_passes=passes, finite_difference_tolerances_pass=numerical_passes,
        paired_selectors_unchanged=selectors_unchanged,"""),
    )
    for before, after in changes:
        assert text.count(before) == 1, before
        text = text.replace(before, after)
    namespace = {"__file__": __file__, "__name__": "_aperture_195_verifier"}
    exec(compile(text, str(source), "exec"), namespace)
    namespace["main"]()


if __name__ == "__main__":
    main()
