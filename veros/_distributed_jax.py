"""Communicator setup and grid assembly for compiled MPI integrations."""

import jax.numpy as jnp
import mpi4jax
from mpi4py import MPI

from veros import runtime_settings as rs

_communicators = {}


def prepare_communicator(comm):
    """Clone a host communicator before tracing numerical traffic."""
    from jax._src import effects
    from mpi4jax._src.utils import OrderedMPIEffect

    # These numerical transfers can be replayed during checkpoint recomputation.
    # All ranks use the same schedule and a communicator separate from host I/O.
    effects.remat_allowed_effects.add_type(OrderedMPIEffect)
    key = MPI._handleof(comm)
    if key not in _communicators:
        _communicators[key] = comm.Dup()
    return _communicators[key]


def numerical_communicator(comm):
    try:
        return _communicators[MPI._handleof(comm)]
    except KeyError:
        raise RuntimeError("MPI communicator must be prepared before tracing an integration") from None


def gather(arr, dimensions, var_grid):
    """Replicate unique local cells through a differentiable linear collective."""
    from veros import runtime_state as rst
    from veros.distributed import get_chunk_slices, proc_rank_to_index, SCATTERED_DIMENSIONS

    if not var_grid:
        return arr
    shape = list(arr.shape)
    axes = []
    for axis, dim in enumerate(var_grid):
        for direction, names in enumerate(SCATTERED_DIMENSIONS):
            if dim in names:
                axes.append(direction)
                shape[axis] = dimensions[dim] + 4
    if not axes:
        return arr
    global_slice, local_slice = get_chunk_slices(dimensions["xt"], dimensions["yt"], var_grid, include_overlap=True)
    rank_index = proc_rank_to_index(rst.proc_rank)
    representative = all(rank_index[direction] == 0 for direction in (0, 1) if direction not in axes)
    padded = jnp.zeros(shape, dtype=arr.dtype)
    if representative:
        padded = padded.at[global_slice].set(arr[local_slice])
    return mpi4jax.allreduce(padded, op=MPI.SUM, comm=numerical_communicator(rs.mpi_comm), sum_cotangents=True)


def local_slice(arr, dimensions, var_grid):
    """Select a local domain, including halos, from a replicated global array."""
    from veros import runtime_state as rst
    from veros.distributed import proc_rank_to_index, SCATTERED_DIMENSIONS

    indices = [slice(None)] * arr.ndim
    rank_index = proc_rank_to_index(rst.proc_rank)
    for axis, dim in enumerate(var_grid or ()):
        for direction, names in enumerate(SCATTERED_DIMENSIONS):
            if dim in names:
                size = dimensions[dim] // rs.num_proc[direction]
                start = size * rank_index[direction]
                indices[axis] = slice(start, start + size + 4)
    return arr[tuple(indices)]
