Global flexible resolution setup
================================

.. autoclass:: veros.setups.global_flexible.GlobalFlexibleResolutionSetup

When ``enable_idemix`` is set, the setup supplies internal-wave energy from tides
at the seafloor and uses 20% of the wind-driven near-inertial energy flux at the
surface. The tidal data contain signed conversion rates. The setup removes
negative values and rescales the positive flux to preserve the net tidal power
over the wet model grid.
