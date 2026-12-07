"""Reconstruct the archived observation derivative at the layer highlighted by the new loss."""

import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

from published_directional_ordinary_v1 import read
from published_directional_v1 import ROOT, sha256


PARENT = "published-inverse-loss-partition-v1.json"
PARENT_SHA256 = "28b1974b14864445c7766a91afb29a20aa1098ff54b5c8637d59e40b3ddc540f"
OLD = "geometry-inverse-public-device-checkpoint-composition-gpu/result.json"


def main(output):
    partition = read(PARENT, PARENT_SHA256)
    parent = read(partition["parent"]["path"], partition["parent"]["sha256"])
    historical = read(OLD, parent["sources"][OLD])
    raw_name = "published-inverse-ordinary-v1/result.json"
    raw = read(raw_name, parent["sources"][raw_name])
    peak = partition["contributions"][0]
    assert peak["group"] == "north_temperature" and peak["day"] == 20
    level = peak["level_bottom_up"]
    provenance = historical["provenance"]
    sources = "veros/variables.py", "veros/integration.py", "benchmarks/ad_demos/research_ocean.py"
    snapshot = Path(provenance["source_snapshot"])
    with ZipFile(snapshot) as archive:
        texts = []
        for name in sources:
            data = archive.read(name)
            assert hashlib.sha256(data).hexdigest() == provenance["source_sha256"][name]
            texts.append(data.decode())
    variables, integration, observer = texts
    assert re.search(r'"tau": Variable\(.*?dtype="int32",\s+initial=1,', variables, re.S)
    assert "vs.taum1, vs.tau, vs.taup1 = vs.tau, vs.taup1, vs.taum1" in integration
    assert "jnp.full(self.nz, 0.05)" in observer
    i = next(i for i, frame in enumerate(raw["paths"]["base"]["boundaries"]) if frame["day"] == peak["day"])
    baseline = raw["paths"]["base"]["boundaries"][i]["field_digests"]
    slot = (1 + peak["day"]) % 3
    assert hashlib.sha256(np.ascontiguousarray(np.int32(slot))).hexdigest() == baseline["tau"]
    frame = next(row["arrays"] for row in historical["tangents"] if row["boundary"] == peak["day"])
    assert sha256(Path(frame["path"])) == frame["sha256"]
    wanted = ("xt", "yt", "zt", "dzt", "area_t", "hfacT", "temp")
    dtype = np.longdouble
    with np.load(frame["path"], allow_pickle=False) as archive:
        a = {name: archive[f"value_{name}"] for name in wanted}
        da = {name: archive[f"tangent_{name}"] for name in wanted}
    for name in wanted[:-1]:
        assert hashlib.sha256(np.ascontiguousarray(a[name])).hexdigest() == baseline[name]
    assert not da["xt"].any() and not da["yt"].any()
    x, y = (a["xt"][2:-2] + 180) % 360 - 180, a["yt"][2:-2]
    north = (x[:, None] > -80) & (x[:, None] < 20) & (y[None, :] > 15) & (y[None, :] < 65)
    cells = (slice(2, -2), slice(2, -2))
    fields = (a, da)
    area, darea = (row["area_t"][cells].astype(dtype) for row in fields)
    width, dwidth = (dtype(row["dzt"][level]) for row in fields)
    fraction, dfraction = (row["hfacT"][cells + (level,)].astype(dtype) for row in fields)
    temp, dtemp = (row["temp"][cells + (level, slot)].astype(dtype) for row in fields)
    volume = north * area * width * fraction
    dvolume = north * (darea * width * fraction + area * dwidth * fraction + area * width * dfraction)
    assert volume.sum() > 0
    average = (volume * temp).sum() / volume.sum()
    tracer = (volume * dtemp).sum() / volume.sum()
    geometry = (dvolume * (temp - average)).sum() / volume.sum()

    def observe(epsilon):
        v = north * (area + epsilon * darea) * (width + epsilon * dwidth) * (fraction + epsilon * dfraction)
        return (v * (temp + epsilon * dtemp)).sum() / v.sum()

    perturbation = dtype("1e-4")
    finite = (observe(perturbation) - observe(-perturbation)) / (2 * perturbation)
    np.testing.assert_allclose(finite, tracer + geometry, rtol=1e-8, atol=1e-11)
    comparison = []
    for row in parent["comparisons"]:
        radius = row["radius"]
        plus, minus = (raw["paths"][format(radius * sign, ".0e")]["boundaries"][i]["reference_observations"][level]
                       for sign in (1, -1))
        value = (dtype(plus) - dtype(minus)) * dtype("0.05") / (2 * dtype(radius))
        comparison.append(dict(radius=radius, published_centered_k=float(value)))
    result = dict(status="verified_historical_layer_tangent", day=peak["day"], level_bottom_up=level,
                  baseline_level_center_m=float(a["zt"][level]), tracer_tangent_k=float(tracer),
                  volume_weight_tangent_k=float(geometry), historical_tangent_k=float(tracer + geometry),
                  comparison=comparison, linearized_observation_oracle_k=float(finite),
                  source_frame=frame, source_sha256={name: provenance["source_sha256"][name] for name in sources},
                  parent=dict(path=PARENT, sha256=PARENT_SHA256),
                  producer_sha256=sha256(Path(__file__)), new_ocean_steps=0, new_ocean_products=0)
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(result)


if __name__ == "__main__":
    main(ROOT / "published-inverse-layer-reference-v1.json")
