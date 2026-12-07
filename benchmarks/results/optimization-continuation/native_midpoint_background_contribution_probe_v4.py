"""Symmetric research caller with explicit stage metadata."""
from native_midpoint_background_contribution_probe_v3 import install as install_numerics

def install():
    metadata=install_numerics()
    metadata['scope']='Stable fixed64x2x4 linear-EOS capped finite-bank research map with RK2 half tracer transport, full coupled CN mixing and RK2 half tracer transport. Exact physical sensitivity, replay and paired time evidence applies only to the separately recorded controls/horizon.'
    metadata['source_convention']='Stored K_diss_v is squared midpoint CN friction-stage work and is credited once. The root, physical mixing work, energy moments and background debits use actual pre/post-CN mixing stratification. Both tracer transport PE changes are separate from mixing PE work. Effective full-step tracer and RK-stage enthalpy/advection diagnostics describe this symmetric map. Momentum startup selection is separately specified by the driver.'
    metadata['replaced']=['thermodynamics.advect_temp_salt_enthalpy',*metadata['replaced']]
    return metadata
