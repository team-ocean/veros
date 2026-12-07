"""Compare the split EKE step on a single grid and the same grid in two ranks."""
import argparse
import json
from pathlib import Path

from mpi4py import MPI
import numpy as np
from veros import runtime_settings

comm = MPI.COMM_WORLD
runtime_settings.num_proc = (comm.size, 1)
runtime_settings.mpi_comm = comm

from veros.core import eke
from veros.state import get_default_state

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("reference", type=Path)
args = parser.parse_args()
nx, ny, nz = 8, 6, 3
state = get_default_state()
with state.settings.unlock():
    state.settings.update(
        nx=nx,
        ny=ny,
        nz=nz,
        dt_tracer=2,
        enable_eke=True,
        enable_eke_zero_floor=True,
        eke_transport_substeps=3,
        enable_cyclic_x=True,
    )
state.initialize_variables()
vs = state.variables
local_nx = nx // comm.size
x = np.arange(comm.rank * local_nx - 2, (comm.rank + 1) * local_nx + 2)[:, None, None] % nx
y = np.arange(-2, ny + 2)[None, :, None]
z = np.arange(nz)[None, None, :]
wet = (y >= 0) & (y < ny) & (z >= ((x + y) % 4 == 0))
energy = wet * (x + 2 * y + 3 * z + 1) * 1e-5
with vs.unlock():
    vs.maskW = wet
    vs.kbot = ((1 + ((x + y) % 4 == 0)) * wet[..., -1:])[..., 0].astype(np.int32)
    vs.dxt = vs.dxu = np.full(vs.dxt.shape, 100.0)
    vs.dyt = vs.dyu = np.full(vs.dyt.shape, 110.0)
    vs.cost = vs.cosu = np.ones(vs.cost.shape)
    vs.area_t = np.full(vs.area_t.shape, 11000.0)
    vs.dzw = vs.dzt = np.array([3.0, 5.0, 8.0])
    vs.eke = np.repeat(energy[..., None], 3, axis=-1)
    vs.sqrteke = np.sqrt(energy)
    vs.eke_len = np.full(vs.maskW.shape, 150.0)
    vs.K_gm = wet * (10.0 * x + 5.0 * y + 100.0 * z)
    vs.u_wgrid = wet * (0.03 * x - 0.1)
    vs.v_wgrid = wet * (0.02 * y - 0.1)
    vs.w_wgrid = wet * (0.1 * z - 0.08)
    vs.P_diss_iso = np.where((x == 7) & (y == 0), 0.01 * wet, 0)
eke.integrate_eke(state)
cfl = float(vs.eke_transport_cfl)
assert cfl == comm.allreduce(cfl, op=MPI.MAX)
owned = (slice(2, -2), slice(2, -2))
values = {
    "energy": np.asarray(vs.eke[owned][..., vs.taup1]),
    "correction": np.asarray(vs.eke_floor_work[owned]),
}
assembled = {key: comm.gather(value, root=0) for key, value in values.items()}
if comm.rank == 0:
    results = {key: np.concatenate(val, axis=0) for key, val in assembled.items()}
    if comm.size == 1:
        np.savez(args.reference, **results, cfl=cfl)
    else:
        with np.load(args.reference) as serial:
            for key, val in results.items():
                np.testing.assert_array_equal(serial[key], val)
            np.testing.assert_array_equal(serial["cfl"], cfl)
        print(json.dumps({"mpi_ranks": comm.size, "cfl": cfl, "exact_serial_agreement": True,
                          "floor_cells": int(np.count_nonzero(results["correction"]))}))
