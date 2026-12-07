"""Viscosity-following source and compensated fully wet continuity research probe."""
from native_midpoint_background_contribution_probe_v6 import install as install_base
from compensated_face_prefix_v2 import continuity
def install():
    metadata=install_base()
    import jax
    from veros import KernelOutput,veros_kernel
    from veros.core import momentum
    from veros.core.operators import at,numpy as npx,update
    @veros_kernel
    def vertical_velocity_kernel(state):
        vs,s=state.variables,state.settings
        assert s.nx==64 and s.ny==2 and s.nz==4 and not s.coord_degree and not s.enable_partial_cells
        value=continuity(npx,vs.u[...,vs.taup1],vs.v[...,vs.taup1],vs.dzt,vs.dxt,vs.dyt,vs.cost,vs.cosu,vs.maskW,barrier=jax.lax.optimization_barrier)
        return KernelOutput(w=update(vs.w,at[1:,1:,:,vs.taup1],value[1:,1:]))
    momentum.vertical_velocity_kernel=vertical_velocity_kernel
    metadata['replaced']=[*metadata['replaced'],'momentum.vertical_velocity_kernel']
    metadata['continuity_convention']='Fully wet64x2x4research scope: compensated thickness-weighted face-prefix transports,high/low horizontal differences and compensated division. No velocity/pressure or mean-volume correction. Original physical bounds retained.'
    metadata['scope']='Viscosity-following source with compensated fully wet continuity; validated only in separately recorded inputs and horizons.'
    return metadata
