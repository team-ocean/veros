"""Recompute paired AMOC differences before reduction on saved native fields."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np
from benchmarks.ad_demos.__main__ import write_result

root = Path(__file__).resolve().parent
output = root / "constraint-cost-start-observation-precision.json"
assert not output.exists()
started = time.perf_counter()
fd_path = root / "public-tke-constraint-cost-start-last-scale/result.json"
ad_path = root / "public-tke-constraint-cost-start-tangent/result.json"
fd, ad = [json.loads(path.read_text()) for path in (fd_path, ad_path)]
assert fd["point"] == ad["point"] and fd["direction"] == ad["direction"]
assert ad["status"] == "passed" and fd["status"] == "stopped_derivative_gate"
evidence = []


def bound(record):
    path = Path(record["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
    evidence.append(record)
    return path


for path in (fd_path, ad_path):
    bound(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
with np.load(bound(ad["base_snapshot"])) as base:
    section = int(np.argmin(abs(base["yu"] - 26)))
    tau = int(base["tau"])
    longitude = (base["xt"][2:-2] + 180) % 360 - 180
    atlantic = (longitude > -80) & (longitude < 20)
    mask = base["maskV"][2:-2, section]
    fraction = base["hfacV"][2:-2, section] if "hfacV" in base.files else mask
    thickness = base["dzt"] * fraction
    upper = np.clip(base["zt"] + base["dzt"] / 2 + 1000, 0, thickness) / np.maximum(thickness, 1e-20)
    area = base["dxt"][2:-2, None] * base["cosu"][section]
    v_weight = (area * thickness * (1 - upper) * atlantic[:, None]).astype(np.longdouble) / 1e6
    b_weight = (area * mask * (1 - upper) * atlantic[:, None]).astype(np.longdouble) / 1e6
    base_v = base["v"][2:-2, section, :, tau].astype(np.longdouble)
    base_b = base["B1_gm"][2:-2, section].astype(np.longdouble)


def terms(v, b):
    return -v * v_weight, -np.concatenate((b[:, :1], np.diff(b, axis=-1)), axis=-1) * b_weight


base_parts = terms(base_v, base_b)
base_amoc = sum(np.sum(part, dtype=np.longdouble) for part in base_parts)
with np.load(bound(ad["tangent_snapshot"])) as data:
    v = data["v"][2:-2, section, :, tau].astype(np.longdouble)
    b = data["B1_gm"][2:-2, section].astype(np.longdouble)
tangent_parts = terms(v, b)
tangent_amoc = sum(np.sum(part, dtype=np.longdouble) for part in tangent_parts)
assert np.isclose(-float(tangent_amoc), ad["tangent_derivative"], rtol=1e-10, atol=1e-10)
rows = []
for sample in fd["samples"]:
    records = {row["sign"]: row for row in fd["snapshots"] if row["epsilon"] == sample["epsilon"]}
    with np.load(bound(records["plus"])) as plus, np.load(bound(records["minus"])) as minus:
        assert int(plus["tau"]) == int(minus["tau"]) == tau
        v = (plus["v"][2:-2, section, :, tau].astype(np.longdouble) - minus["v"][2:-2, section, :, tau].astype(np.longdouble)) / (2 * np.longdouble(sample["epsilon"]))
        b = (plus["B1_gm"][2:-2, section].astype(np.longdouble) - minus["B1_gm"][2:-2, section].astype(np.longdouble)) / (2 * np.longdouble(sample["epsilon"]))
    paired = -sum(np.sum(part, dtype=np.longdouble) for part in terms(v, b))
    rows.append(dict(epsilon=sample["epsilon"], native=sample["derivative"], paired=float(paired), native_matched=sample["passed"], paired_matched=bool(np.isclose(paired, fd["derivative"], rtol=2e-3, atol=1e-8))))
write_result(output, dict(
    status="measured", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), evidence=evidence,
    base_amoc=float(base_amoc), tangent_amoc=float(tangent_amoc),
    tangent_signed_component_sums=[float(np.sum(part, dtype=np.longdouble)) for part in tangent_parts],
    tangent_absolute_transport_sum=float(sum(np.sum(abs(part), dtype=np.longdouble) for part in tangent_parts)),
    cancellation_factor=float(sum(np.sum(abs(part), dtype=np.longdouble) for part in tangent_parts) / abs(tangent_amoc)),
    accumulator_mantissa_bits=np.finfo(np.longdouble).nmant,
    measurements=rows, native_matches=sum(row["native_matched"] for row in rows), paired_matches=sum(row["paired_matched"] for row in rows),
    new_ocean_steps=0, completed_case=False,
    scope="Independent linear AMOC reconstruction at fixed geometry. Subtract endpoint v and GM streamfunction fields before reducing with extended-precision accumulation. This diagnoses observation-reduction error without changing the production objective, its gates, or the preserved native failures.",
    seconds=time.perf_counter() - started,
))
