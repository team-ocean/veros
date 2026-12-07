"""Conservative opening of explicitly selected dry columns, with fixed array shapes."""
import jax.numpy as jnp
from veros.remapping import remap_column_inventories
from veros.core.geometry import bathymetry_geometry
from veros.core.numerics import calc_topo_kernel,calc_initial_conditions_kernel
from veros.core.momentum import vertical_velocity_kernel
from veros.core.utilities import enforce_boundaries
from veros.routines import tracing_context


def pooled_remap(values,old_thickness,new_thickness,area):
    mapped=remap_column_inventories(values,old_thickness,new_thickness,axis=2)
    extra=(1,)*(values.ndim-3)
    old_volume=(area[...,None]*old_thickness).at[:2].set(0).at[-2:].set(0).at[:,:2].set(0).at[:,-2:].set(0)
    new_volume=(area[...,None]*new_thickness).at[:2].set(0).at[-2:].set(0).at[:,:2].set(0).at[:,-2:].set(0)
    old_wet=jnp.sum(old_thickness,axis=2)>0
    new_wet=jnp.sum(new_thickness,axis=2)>0
    retained_volume=jnp.sum(jnp.where(old_wet[...,None],new_volume,0))
    total_volume=jnp.sum(new_volume)
    retained=jnp.sum(values*(old_volume*new_wet[...,None]).reshape(old_volume.shape+extra),axis=(0,1,2))
    lost=jnp.sum(values*(old_volume*(~new_wet)[...,None]).reshape(old_volume.shape+extra),axis=(0,1,2))
    mean=retained/jnp.where(retained_volume>0,retained_volume,1)
    result=jnp.where(old_wet.reshape(old_wet.shape+(1,)*(values.ndim-2)),mapped,mean)
    result=result*retained_volume/jnp.where(total_volume>0,total_volume,1)+lost/jnp.where(total_volume>0,total_volume,1)
    return result*(new_thickness>0).reshape(new_thickness.shape+extra)


def opening(prepared,carry,opening_m,channel,*,realized=False):
    vs=carry.variables;settings=prepared._template.settings
    depth=jnp.asarray(opening_m,dtype=vs.dzt.dtype)
    channel=jnp.pad(jnp.asarray(channel,dtype=bool),((2,2),(2,2)))&(vs.kbot==0)
    if realized:
        interfaces=jnp.concatenate((jnp.zeros(1),jnp.cumsum(vs.dzt[::-1])))
        depth=interfaces[jnp.argmin(abs(interfaces-depth))]
    top_depth=-vs.zw
    count=jnp.sum(depth>top_depth)
    kbot=jnp.where(channel,jnp.where(depth>0,settings.nz-count+1,0),vs.kbot).astype(vs.kbot.dtype)
    target=prepared.replace_variables(carry,kbot=kbot)
    with tracing_context():
        geometry=calc_topo_kernel(prepared._make_state(target.variables))
        target=prepared.replace_variables(target,**geometry._asdict())
        newdepth=jnp.where(channel,depth,vs.ht)
        geometry=bathymetry_geometry(prepared._make_state(target.variables),newdepth)
    target=prepared.replace_variables(target,**geometry._asdict())
    fields={}
    for name,grid,area in [('temp','T',vs.area_t),('salt','T',vs.area_t),('dtemp','T',vs.area_t),('dsalt','T',vs.area_t),('dHd','T',vs.area_t),('u','U',vs.area_u),('v','V',vs.area_v),('du','U',vs.area_u),('dv','V',vs.area_v)]:
        if name not in vs:continue
        field=pooled_remap(getattr(vs,name),vs.dzt*getattr(vs,'hfac'+grid),vs.dzt*getattr(target.variables,'hfac'+grid),area)
        with tracing_context():fields[name]=enforce_boundaries(field,settings.enable_cyclic_x)
    target=prepared.replace_variables(target,**fields)
    with tracing_context():
        state=prepared._make_state(target.variables)
        with state.variables.unlock():
            hook=getattr(prepared.simulation,'rebuild_vertical_forcing',None)
            if hook is not None:hook(state)
            state.variables.update(calc_initial_conditions_kernel(state))
            original_index=state.variables.taup1
            for i in range(vs.u.shape[-1]):
                state.variables.taup1=jnp.asarray(i,original_index.dtype)
                state.variables.update(vertical_velocity_kernel(state))
            state.variables.taup1=original_index
    return target._replace(variables=state.variables)
