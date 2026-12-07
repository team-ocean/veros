"""Compare algebraically identical density anomalies with an 80-digit oracle."""

from pathlib import Path
from decimal import Decimal, localcontext
from fractions import Fraction
from types import SimpleNamespace
import ast
import hashlib
import json
import time

import numpy as np

from benchmarks.ad_demos.baseline import configure

configure("cpu")

from veros import veros_kernel
from veros.core.operators import numpy as npx, safe_sqrt
from veros.core.density import gsw as g
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect


@veros_kernel
def centered_rho(sa, ct, p):
    sa, ct, p = npx.asarray(sa), npx.asarray(ct), npx.asarray(p)
    sqrtsa = safe_sqrt(sa)
    anomaly_numerator = (
        (g.v01 - g.rho0 * g.v21)
        + ct
        * (
            (g.v02 - g.rho0 * g.v22)
            + ct * ((g.v03 - g.rho0 * g.v23) + ct * ((g.v04 - g.rho0 * g.v24) - g.rho0 * g.v25 * ct))
        )
        + sa
        * (
            (g.v05 - g.rho0 * g.v26)
            + ct
            * (
                (g.v06 - g.rho0 * g.v27)
                + ct * ((g.v07 - g.rho0 * g.v28) + ct * (-g.rho0 * g.v29 - g.rho0 * g.v30 * ct))
            )
            - g.rho0 * g.v36 * sa
            + sqrtsa
            * (
                (g.v08 - g.rho0 * g.v31)
                + ct
                * (
                    (g.v09 - g.rho0 * g.v32)
                    + ct * ((g.v10 - g.rho0 * g.v33) + ct * ((g.v11 - g.rho0 * g.v34) - g.rho0 * g.v35 * ct))
                )
            )
        )
        + p
        * (
            (g.v12 - g.rho0 * g.v37)
            + ct * ((g.v13 - g.rho0 * g.v38) + ct * ((g.v14 - g.rho0 * g.v39) - g.rho0 * g.v40 * ct))
            + sa * ((g.v15 - g.rho0 * g.v41) + (g.v16 - g.rho0 * g.v42) * ct)
            + p
            * (
                (g.v17 - g.rho0 * g.v43)
                + ct * ((g.v18 - g.rho0 * g.v44) + (g.v19 - g.rho0 * g.v45) * ct - g.rho0 * g.v46 * sa)
                + g.v20 * sa
                + p * (-g.rho0 * g.v47 - g.rho0 * g.v48 * ct)
            )
        )
    )
    volume_numerator = (
        g.v21
        + ct * (g.v22 + ct * (g.v23 + ct * (g.v24 + g.v25 * ct)))
        + sa
        * (
            g.v26
            + ct * (g.v27 + ct * (g.v28 + ct * (g.v29 + g.v30 * ct)))
            + g.v36 * sa
            + sqrtsa * (g.v31 + ct * (g.v32 + ct * (g.v33 + ct * (g.v34 + g.v35 * ct))))
        )
        + p
        * (
            g.v37
            + ct * (g.v38 + ct * (g.v39 + g.v40 * ct))
            + sa * (g.v41 + g.v42 * ct)
            + p * (g.v43 + ct * (g.v44 + g.v45 * ct + g.v46 * sa) + p * (g.v47 + g.v48 * ct))
        )
    )
    return anomaly_numerator / volume_numerator


class Polynomial:
    """Exact rational coefficients in salinity, temperature, pressure and sqrt(salinity)."""

    def __init__(self, value=0, *, terms=None):
        self.terms = terms if terms is not None else {(0, 0, 0, 0): Fraction(value)}
        self.terms = {key: value for key, value in self.terms.items() if value}

    def __add__(self, other):
        other = other if isinstance(other, Polynomial) else Polynomial(other)
        terms = dict(self.terms)
        for key, value in other.terms.items():
            terms[key] = terms.get(key, 0) + value
        return Polynomial(terms=terms)

    __radd__ = __add__

    def __neg__(self):
        return Polynomial(terms={key: -value for key, value in self.terms.items()})

    def __sub__(self, other):
        return self + -(other if isinstance(other, Polynomial) else Polynomial(other))

    def __rsub__(self, other):
        return Polynomial(other) - self

    def __mul__(self, other):
        other = other if isinstance(other, Polynomial) else Polynomial(other)
        terms = {}
        for a, av in self.terms.items():
            for b, bv in other.terms.items():
                key = tuple(x + y for x, y in zip(a, b))
                terms[key] = terms.get(key, 0) + av * bv
        return Polynomial(terms=terms)

    __rmul__ = __mul__


root = Path(__file__).parent
output = root / "gsw-anomaly-accuracy.json"
assert not output.exists()
started = time.perf_counter()


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def expressions(path, function):
    tree = ast.parse(path.read_text())
    node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == function)
    return {
        node.targets[0].id: compile(ast.Expression(node.value), str(path), "eval")
        for node in node.body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }


native_source = Path("veros/core/density/gsw.py")
native_expr = expressions(native_source, "gsw_rho")
centered_expr = expressions(Path(__file__), "centered_rho")
constants = {name: getattr(g, name) for name in (*[f"v{index:02}" for index in range(1, 49)], "rho0")}
symbols = {
    name: Polynomial(terms={tuple(int(i == index) for i in range(4)): Fraction(1)})
    for index, name in enumerate(("sa", "ct", "p", "sqrtsa"))
}
poly_constants = {name: Polynomial(value) for name, value in constants.items()}
namespace = dict(symbols, **poly_constants, g=SimpleNamespace(**poly_constants))
d = eval(native_expr["v_hat_denominator"], {}, namespace)
n = eval(native_expr["v_hat_numerator"], {}, namespace)
centered = eval(centered_expr["anomaly_numerator"], {}, namespace)
assert centered.terms == (d - poly_constants["rho0"] * n).terms
assert eval(centered_expr["volume_numerator"], {}, namespace).terms == n.terms

parent = root / "aligned-fine-equilibrium-continuity.json"
state_report = json.loads(parent.read_text())
record = state_report["selected"]["snapshot"]
path = Path(record["path"])
assert reference(path)["sha256"] == record["sha256"]
with np.load(path) as data:
    state = data["state"]
layout_report = json.loads((root / "fine-mode-layout/products.json").read_text())
layout = {row["name"]: row for row in layout_report["fields"]}


def field(name):
    row = layout[name]
    return state[row["offset"] : row["offset"] + row["size"]].reshape(-1, 3)[:, 0] * row["scale"]


with np.load(layout_report["layout_snapshot"]["path"]) as data:
    indices = data["indices_temp"].reshape(-1, 3)[:, 0] // 3
levels = np.unravel_index(indices, layout["temp"]["shape"][:-1])[-1]
selected = np.random.default_rng(37).choice(indices.size, size=64, replace=False)
salinity, temperature = field("salt")[selected], field("temp")[selected]
pressure = (1875 - 250 * levels)[selected]
native = np.asarray(g.gsw_rho(salinity, temperature, pressure))
stable = np.asarray(centered_rho(salinity, temperature, pressure))
native_errors, stable_errors = [], []
with localcontext() as context:
    context.prec = 80
    coefficients = {name: Decimal.from_float(value) for name, value in constants.items()}
    for sa, ct, p, before, after in zip(salinity, temperature, pressure, native, stable):
        point = dict(
            coefficients, sa=Decimal.from_float(float(sa)), ct=Decimal.from_float(float(ct)), p=Decimal(int(p))
        )
        point["sqrtsa"] = point["sa"].sqrt()
        exact = eval(native_expr["v_hat_denominator"], {}, point) / eval(native_expr["v_hat_numerator"], {}, point)
        exact -= point["rho0"]
        native_errors.append(float(abs(Decimal.from_float(float(before)) - exact)))
        stable_errors.append(float(abs(Decimal.from_float(float(after)) - exact)))
report = dict(
    status="measured",
    producer=reference(Path(__file__)),
    parent=reference(parent),
    native_source=reference(native_source),
    provenance=collect(
        dict(setup="density_accuracy", device="cpu"), source_directory=root / (output.stem + "-sources")
    ),
    exact_polynomial_identity=True,
    numerator_terms=len(centered.terms),
    samples=len(selected),
    oracle_digits=80,
    native_maximum_error=max(native_errors),
    centered_maximum_error=max(stable_errors),
    native_rms_error=float(np.linalg.norm(native_errors) / np.sqrt(len(selected))),
    centered_rms_error=float(np.linalg.norm(stable_errors) / np.sqrt(len(selected))),
    maximum_native_value_change=float(np.max(abs(stable - native))),
    production_changed=False,
    equilibrium_root_verified=False,
    scope="Exact rational polynomial identity and 80-digit evaluation of the existing binary coefficient "
    "values at 64 saved corrected-basin points. This measures density arithmetic only; native equilibrium "
    "and derivative improvements require separate experiments. Production EOS and running cases are unchanged.",
    seconds=time.perf_counter() - started,
)
write_result(output, report)
print(
    {
        key: report[key]
        for key in ("exact_polynomial_identity", "native_maximum_error", "centered_maximum_error", "seconds")
    }
)
