Global one-degree model
=======================

.. autoclass:: veros.setups.global_1deg.GlobalOneDegreeSetup

Energy closures
---------------

The setup uses bulk IDEMIX to supply turbulent kinetic energy (TKE) through internal-wave
dissipation. Vertical tracer diffusivity comes from the TKE closure with a zero background
diffusivity. The zero TKE floor follows the configuration used by `Brüggemann et al. (2024)`_.
The minimum vertical momentum viscosity remains ``2e-4 m²/s``.

Eddy kinetic energy (EKE) is transported after its source and implicit damping update.
Donor-cell advection and lateral diffusion use a common finite-volume update on the W grid.
Each substep requires the sum of the outgoing advective and diffusive fractions to be at most
one. Increase ``eke_transport_substeps`` or decrease the timestep if that bound is exceeded.
The donor-cell update preserves the sign of nonnegative input. The separate end-of-step EKE zero
floor follows the ``MEKE_POSITIVE`` option in `MOM6`_. The energy diagnostic reports work added
by each floor in ``tke_floor_work_m`` and ``eke_floor_work_m``. The three-dimensional correction
rates can be sampled as ``tke_floor_work`` and ``eke_floor_work``.

To continue a restart created with the earlier global one-degree configuration, use the
settings under which it was written. For a restart made with the earlier defaults, these
overrides restore the original closure settings and diagnostic fields::

    enable_idemix=False
    enable_idemix_hor_diffusion_iter=False
    enable_idemix_hor_diffusion=True
    enable_idemix_superbee_advection=True
    enable_kappaH_profile=True
    kappaH_min=2e-5
    enable_take_P_diss_adv_from_tke=True
    enable_tke_superbee_advection=True
    enable_tke_zero_floor=False
    enable_eke_superbee_advection=True
    eke_transport_substeps=0
    enable_eke_zero_floor=False

.. _Brüggemann et al. (2024): https://doi.org/10.1029/2023MS003768
.. _MOM6: https://mom6.readthedocs.io/en/dev-gfdl/api/generated/source/MOM__MEKE_8F90.html
