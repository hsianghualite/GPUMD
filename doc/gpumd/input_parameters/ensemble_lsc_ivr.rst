.. _kw_ensemble_lsc_ivr:

:attr:`ensemble` (LSC-IVR)
==========================

The :attr:`lsc_ivr` variant of the :attr:`ensemble` keyword provides a
dedicated entry point for Linearized Semiclassical Initial Value
Representation (:term:`LSC-IVR`) calculations.

LSC-IVR generates quantum-corrected initial conditions by Wigner sampling
(default), :ref:`thermal Gaussian packet sampling <tga_sampling>`,
:ref:`open-bridge Gaussian momentum sampling <opig_sampling>`, or
:ref:`local Gaussian and local harmonic sampling <local_gaussian_sampling>`, and then
propagates the system with classical NVE dynamics. The key advantage over
the :attr:`qct` ensemble's ``wigner`` mode
is that :attr:`lsc_ivr` explicitly supports periodic boundary conditions
(PBC), making it suitable for condensed-phase systems such as crystalline
solids and liquids.

Syntax
------

::

    ensemble lsc_ivr T [keyword value ...]

where ``T`` is the sampling temperature in Kelvin (use ``0`` for
ground-state Wigner). The other sampling modes require ``T > 0``.
The default Wigner mode accepts the options of ``ensemble qct wigner``.

Example: quantum-corrected thermal conductivity of a Si crystal::

    ensemble lsc_ivr 300 seed 12345 replicas 1 anharmonic_reweighting no

Example: ground-state Wigner for a molecular system without PBC::

    ensemble lsc_ivr 0 seed 42 replicas 64 anharmonic_reweighting no

Parameters
----------

All parameters accepted by ``ensemble qct wigner`` are also accepted by
``ensemble lsc_ivr``:

``temperature`` (implicit, inserted automatically)
  The first positional argument ``T`` sets the Wigner sampling temperature.

``seed``
  Random seed for Wigner sampling (default: 1).

``replicas``
  Number of independent Wigner-sampled replicas (default: 1).
  For periodic systems (``pbc=T T T``), only ``replicas 1`` is currently
  supported because batch expansion would require replicating the supercell.

``hessian_displacement``
  Retained only for backward compatibility. The automatic Hessian is analytic
  and ignores this keyword.

``hessian_progress`` / ``hessian_progress_interval``
  Retained only for backward compatibility. The analytic Hessian backend
  ignores both keywords.

``min_frequency``
  Minimum active-mode frequency in THz (default: 0.001).  Modes below this
  threshold are treated as rigid translations/rotations.

``anharmonic_reweighting``
  ``yes`` (default for ``T > 0``) or ``no``.  When enabled, each replica
  receives an importance-sampling weight :math:`w_i = \\exp(-\\beta \\Delta V)`.
  At ``T = 0`` this must be ``no`` because the Boltzmann reweighting limit is
  undefined.

``exclude_lowest``
  Number of lowest-frequency modes to exclude as rigid (default: 6 for
  isolated non-linear molecules, 3 for periodic cells; explicit values
  override the default).

``sampling``
  ``wigner`` (default), ``tga``, ``opig``, ``lga``, or ``lha``.
  ``sampling tga`` draws one phase point
  from a thermal Gaussian packet instead of the harmonic Wigner distribution
  and accepts the additional options ``active_axes``, ``active_atoms``,
  ``ode_rtol``, ``ode_atol_scale``, ``tga_mh_steps``, ``tga_max_steps`` and
  ``tga_proposal_scale`` described in :ref:`tga_sampling`.  It requires
  ``replicas 1`` and treats anharmonic reweighting as disabled.
  See :ref:`opig_sampling` for the conditional OPIG options.
  See :ref:`local_gaussian_sampling` for the LGA and LHA options.

The automatic Hessian is evaluated at the current simulation structure
(``model.xyz``, or a structure produced by an earlier ``minimize`` command)
with the analytic NEP Hessian. It requires exactly one ordinary single-GPU NEP
potential and does not support ``NEP_MULTIGPU``, temperature-dependent NEP,
ILP, or the :attr:`dftd3` correction. Analytic Hessian failures are fatal;
GPUMD never falls back to finite differences. External ``eigenvector`` and
``modes`` inputs remain supported.

Sampling modes
--------------

``sampling`` selects how the initial phase point is drawn. Every mode other than
``wigner`` draws one origin per run directory, requires ``replicas 1``,
disables anharmonic reweighting, needs one ordinary single-GPU NEP potential
without DFT-D3, and requires ``T > 0``. All modes write ``qct_initial.xyz`` and
then propagate with classical NVE.

.. list-table::
   :header-rows: 1
   :widths: 14 24 26 36

   * - Mode
     - Draws
     - Requirements
     - Mode keywords and extra outputs
   * - ``wigner`` (default)
     - Harmonic Wigner distribution from the analytic NEP Hessian
     - ``T >= 0``; ``replicas > 1`` only without PBC; ``anharmonic_reweighting``
       must be ``no`` at ``T = 0``
     - All ``ensemble qct wigner`` options
   * - ``tga``
     - One thermal Gaussian packet, positions and momenta
     - Positive curvature in the selected subspace
     - ``active_atoms``, ``active_axes``, ``ode_rtol`` (1e-5),
       ``ode_atol_scale`` (1e-7), ``tga_mh_steps`` (64), ``tga_max_steps``
       (100000), ``tga_proposal_scale`` (1.15); writes ``lsc_tga_packet.out``
   * - ``opig`` with ``opig_walkers 0`` (default)
     - Conditional Gaussian momenta from one open bridge
     - One to three active coordinates in total; active atoms exclude fixed atoms
     - ``opig_slices`` (32, range 2 to 128), ``opig_equilibration`` (256),
       ``opig_samples`` (1024), ``opig_blocks`` (8); writes ``lsc_opig_bridge.out``
   * - ``opig`` with ``opig_walkers > 0``
     - Conditional Gaussian momenta from independent walker chains over all
       selected coordinates
     - ``opig_blocks 1``; one to 64 active atoms; no fixed atoms; nonempty
       ``active_axes`` subset
     - ``opig_kernel`` (``hmc`` or ``pcn``), ``opig_leapfrog`` (4),
       ``opig_step_size`` (0.25), ``opig_thin`` (2), ``opig_max_cp_rel_se``
       (0.06), ``opig_ridge`` (0), ``opig_com``; writes ``lsc_opig_full.out``
   * - ``lga`` / ``lha``
     - Local Gaussian / local harmonic momenta at the input positions
     - At least two atoms, all mobile
     - ``kubo_mode`` (``linear`` or ``kinetic-cubic``); writes
       ``linear_kubo.csv``, and with ``kinetic-cubic`` also
       ``kinetic_kubo.csv`` and ``kubo.csv``

See :ref:`tga_sampling`, :ref:`opig_sampling` and
:ref:`local_gaussian_sampling` for the method details and the output formats.

.. _tga_sampling:

Thermal Gaussian packet sampling
--------------------------------

Select ``sampling tga`` for one finite-temperature packet per run directory.
For example::

    ensemble lsc_ivr 300 sampling tga active_atoms 0,3 active_axes xz seed 17

Use one ordinary single-GPU NEP energy potential with the analytic Hessian
and a reference structure with positive curvature in the selected subspace.
The temperature must be positive. Use ``replicas 1`` and leave anharmonic
reweighting disabled. The default sampling mode is ``wigner``.
Atom indices start at zero. Both selectors default to all atoms or axes.
Sampling excludes fixed atoms and projects out uniform translations when
all atoms participate. The selectors restrict initialization. The ensuing
real-time trajectory uses fixed-cell NVE velocity Verlet. The input
temperature controls initial sampling only. For a fixed-origin correlation,
use a fixed time step and omit thermostats, barostats, velocity rescaling and
external driving throughout propagation.

The inverse-width equations are integrated to half the inverse temperature.
``ode_rtol`` defaults to 1e-5, ``ode_atol_scale`` to 1e-7 (multiplied by
the squared natural-unit Planck constant), and ``tga_max_steps`` to 100000
attempts per packet. Independence Metropolis sampling targets the squared
packet norm with a harmonic Gaussian proposal. ``tga_proposal_scale`` scales
the proposal standard deviation (default 1.15). Check equilibration by
increasing ``tga_mh_steps`` (default 64) and comparing independent seeds.
Use unit trajectory weights after this sampling step.

``qct_initial.xyz`` records the sampled phase point. ``lsc_tga_packet.out``
records the dimension, number of accepted proposals, reference-energy-shifted
log squared norm, mass-weighted orthonormal basis (Cartesian SoA rows), packet
centre relative to the reference, inverse width, sampled momentum, and the
potential gradient and stiffness at the sampled point. All matrices are
column-major in natural units. For inverse width :math:`u` the packet position
covariance is :math:`u/2` and momentum precision is :math:`2u/\hbar^2`.

.. _opig_sampling:

Open-bridge Gaussian momentum sampling
--------------------------------------

Run fixed-cell :ref:`PIMD <kw_ensemble_pimd>` at the target temperature and
use :ref:`dump_beads <kw_dump_beads>` to save bead trajectories. For each
independent origin, use a decorrelated single-bead frame as ``model.xyz`` in a
separate directory. Keep the cell, atom order, masses, potential and temperature
consistent with PIMD. Restore any custom masses from the PIMD input because
``dump_beads`` omits the mass column. Use the bead position marginal for
positions and check convergence with the PIMD bead count and sampling stride.
For example::

    potential nep.txt
    time_step 0.1
    ensemble lsc_ivr 300 sampling opig active_atoms 0 active_axes x seed 17
    dump_xyz 10 trajectory.xyz velocity
    run 1000

One ordinary single-GPU NEP energy model without DFT-D3 is required. Specify
zero-based ``active_atoms`` (comma separated) and select Cartesian directions
with ``active_axes`` (default ``xyz``). Select one to three coordinates in
total, excluding fixed atoms. The bridge displaces only these coordinates,
holding every other coordinate at its input value. Its endpoints have the
input snapshot as their midpoint. No translation projection is applied.

``opig_slices`` sets the number of imaginary-time intervals (default 32,
range 2 to 128). ``opig_equilibration`` sets the number of discarded sweeps
(default 256). ``opig_samples`` sets the number of retained sweeps (default
1024) and must be divisible by ``opig_blocks`` (default 8), with at least two
blocks and two samples per block. A sweep updates the endpoints and a local
staging segment, with a whole-bridge free-kernel proposal every 16 sweeps.
Metropolis acceptance uses the change in trapezoidal potential action.

The closure estimates :math:`A=\langle\Delta\Delta^{\mathsf T}\rangle/\hbar^2`
from the unwrapped endpoint displacement in mass-weighted coordinates.
Endpoint reversal gives zero mean. One mass-weighted momentum is drawn from
:math:`\mathcal{N}(0,A^{-1})`. The trajectory starts at the input position with
zero initial velocities outside the selected coordinates. All mobile atoms
then evolve with classical NVE. Use one origin per run directory (``replicas 1``)
and unit weights (``anharmonic_reweighting no``). Use a fixed time step and
omit velocity correction, cell deformation and external driving. Converge the imaginary-time
slice count, equilibration and block length, and compare independent seeds.

``qct_initial.xyz`` stores the initial phase point, and ``lsc_opig_bridge.out``
stores the selected indices in Cartesian structure-of-arrays order, the
row-major precision matrix and its block standard errors in inverse eV, the
sampled mass-weighted momentum in :math:`\sqrt{\mathrm{eV}}`, and acceptance
and NEP evaluation counts. This implements the conditional Gaussian momentum
closure. A Kubo current insertion or a pointwise Fourier ratio requires a
separate estimator.

Independent-walker full-atom sampling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``opig_walkers`` to a positive value to switch from the single-chain
bridge above to the independent-walker open-path-integral-Gaussian (OPIG)
sampler. It requires ``opig_blocks 1``, one to 64 active atoms, no fixed
atoms, and ``active_axes`` set to any nonempty subset of ``xyz``. All
selected coordinates are sampled jointly, so the method scales to full
molecules. The projected center-of-mass ensembles below require
``active_axes xyz``.

The sampler draws each retained sample from a separate walker chain in the
normal coordinates of the open chain. ``opig_kernel`` selects the proposal:
``hmc`` (default) rotates each normal coordinate with a harmonic leapfrog
trajectory of ``opig_leapfrog`` steps (default 4) and ``opig_step_size``
(default 0.25) as the step size, while ``pcn`` applies a
preconditioned Crank-Nicolson update with ``opig_step_size`` in (0, 1] as the
step. The HMC step is an angle in the normal-coordinate space whose stable
range shrinks as the temperature is lowered; reduce ``opig_step_size`` when
the acceptance or ``cp_rel_se`` degrades at low temperature. ``opig_thin``
(default 2) is the number of kernel updates between
retained samples. Even and odd walkers start from different widths to detect
incomplete equilibration. The covariance of the mass-weighted
endpoint difference is estimated per walker and averaged; a leave-one-walker-out
jackknife gives the elementwise standard error. The precision is
:math:`C_p=\hbar^2\Sigma^{-1}`. ``opig_ridge`` (default 0) is added to the
diagonal of :math:`\Sigma` only when forming the precision and its
leave-one-walker-out replicates; the spectral gate below always uses the
unregularized covariance, so a rank-deficient sample is rejected rather than
masked. The jackknife bias estimate
:math:`(W-1)\,\|\bar C_p^{\rm JK}/\|C_p\| - C_p/\|C_p\|\|` is reported as
``cp_jk_bias_rel``.

Before any momentum is drawn, the raw covariance must be full rank with a
positive minimum eigenvalue and a condition number at most :math:`10^6`; the
relative precision standard error must not exceed ``opig_max_cp_rel_se``
(default 0.06); and the chains must pass split-:math:`\hat R \le 1.10`,
within-chain variance fraction :math:`\ge 0.75`, lag-1 mobility
:math:`\ge 0.02`, autocorrelation decay within half the chain, at least four
integrated autocorrelation times per chain, and an even/odd walker-group
covariance ratio at most 3.5. A failed gate stops the run with a diagnostic
rather than returning a momentum.

``opig_com`` selects the center-of-mass treatment: ``none`` (default) samples
the full :math:`3N` space, ``zero_momentum`` projects out the total momentum
and verifies that the drawn momenta sum to zero, and
``unconstrained_thermal`` adds the classical center-of-mass momentum
:math:`\mathcal{N}(0, M/\beta)`. The projected ensembles require at least two
active atoms. Velocities outside the active atoms remain zero.

``lsc_opig_full.out`` stores the walkers, samples, gate statistics
(``cp_rel_se``, ``cp_jk_bias_rel``, ``ridge``, ``split_rhat``, ``within_ratio``,
``mobility``, ``tau_max``,
``m_eff_min``, ``init_group_ratio``, ``acceptance``, ``rank``, ``min_eig``,
``max_eig``, ``condition``, ``zero_momentum_residual``, ``harmonic_reference``),
the physical
endpoint covariance ``sigma`` and its standard error ``sigma_se`` in
:math:`\text{\AA}^2`, the physical momentum precision ``precision`` and its
standard error ``precision_se`` in the same inverse-momentum-squared units as
``lsc_opig_bridge.out``, and the drawn physical momentum ``momentum`` in
:math:`\sqrt{\mathrm{eV}\cdot\mathrm{Dalton}}\,\text{\AA}` (natural time units).
For validation, ``sigma_harmonic`` and ``precision_harmonic`` give the
finite-:math:`P` harmonic reference obtained from the analytic NEP Hessian at
the input configuration. They are diagnostic only: they do not enter any gate
and do not affect the drawn momentum. Their agreement with the sampled
moments is meaningful only when the potential is close to harmonic over the
sampled region. ``harmonic_reference`` is 1 when the reference was computed
and 0 when the analytic Hessian was unavailable, for example for atoms that do
not interact at all; the two matrices are then zero.

.. _local_gaussian_sampling:

Local Gaussian and local harmonic sampling
------------------------------------------

Use ``sampling lga`` or ``sampling lha`` to draw momenta at the positions in
the current structure. For thermal origins, use one decorrelated bead frame
from a fixed-cell :ref:`PIMD <kw_ensemble_pimd>` run at the same temperature
for each independent trajectory. Retain the cell, atom order and masses,
including any custom masses omitted by :ref:`dump_beads <kw_dump_beads>`.
An example for the resulting single-frame ``model.xyz`` is::

    potential nep.txt
    time_step 0.1
    ensemble lsc_ivr 300 sampling lga seed 17
    dump_xyz 10 trajectory.xyz velocity
    run 1000

Both modes require one ordinary single-GPU NEP energy potential without DFT-D3,
a positive temperature, and at least two atoms. All atoms must be mobile.
Use ``replicas 1`` and
``anharmonic_reweighting no`` (both implicit). The analytic NEP Hessian is
evaluated once at the input configuration, which can have nonzero forces.
Both modes sample with zero total linear momentum and propagate by NVE.

In the projected mass-weighted modes, the momentum variance is
:math:`k_BT Q`. Let :math:`s=\beta\hbar\sqrt{|\lambda|}/2`, with :math:`\lambda`
the eigenvalue of the mass-weighted Hessian. Both methods use
:math:`Q=s/\tanh(s)` for positive modes and :math:`Q=1` for zero modes.
For imaginary modes LGA uses :math:`Q=\tanh(s)/s`, and LHA uses
:math:`Q=s/\tan(s)`. LHA rejects any imaginary mode with :math:`2s\geq\pi`.

``qct_initial.xyz`` records the sampled phase point. ``linear_kubo.csv``
contains one seed-keyed extensive current vector in eV angstrom/ps,
computed from the potential-advection and virial terms using the paired
modal momenta :math:`p/Q`. This is the linear initial insertion for the
fixed-origin correlation and is the only insertion written by default
(``kubo_mode linear``).

To also write the cubic kinetic Kubo insertion, use::

    ensemble lsc_ivr 300 sampling lga seed 17 kubo_mode kinetic-cubic

This option works with ``sampling lga`` or ``sampling lha``. It adds
``kinetic_kubo.csv`` (the local harmonic Kubo insertion of
:math:`\sum_i \mathbf{p}_i |\mathbf{p}_i|^2/(2m_i^2)`) and ``kubo.csv``
(linear plus cubic). Both use the same seed and current columns as
``linear_kubo.csv``. None of these files contains a time series. The option
does not change the initial draw, the NVE trajectory or the propagated
classical current.

The cubic insertion uses the local analytic Hessian and force at the input
positions; it is not the exact anharmonic Kubo transform. After removing
translations, it requires nonnegative internal curvature. Eigenvalues with
magnitude at most :math:`10^{-10}\,\mathrm{eV}/(\mathrm{amu}\,\mathrm{\AA}^2)` are treated as
free modes and must have negligible projected gradient. An origin with a
negative internal mode outside this tolerance is rejected rather than
silently dropping that mode. Keep each origin in its own run directory and
use unique seeds when combining trajectories.

Open-bridge estimator limits
----------------------------

A low-dimensional open-bridge Gaussian closure can use the directly sampled
endpoint covariance :math:`\Sigma_\Delta/\hbar^2` in selected coordinates.
A Fourier ratio with a denominator confidence interval containing zero is
unresolved. Even a resolved pointwise ratio gives no momentum-tail bound:
for continuous endpoint displacements the variance of the sampled cosine
tends to 1/2, making its variance integrated against inverse proposal
density divergent on the real line.

Closed-to-open reweighting also has a bridge-ensemble limitation. For
:math:`V=0.32x^2+0.12x^4`, 64 slices and :math:`\beta=1.2`, take the
interior bridge offsets :math:`-(s/P-1/2)R` with zero endpoints and open
displacement :math:`R`. The logarithm of the closed density times the
squared relative kernel has a positive quartic coefficient 0.0013810544.
By continuity the positive leading term persists in a cone about this
direction. Even exact conditional Fourier integration cannot guarantee a
finite joint second moment for the resulting Wigner weights. A finite
momentum grid limits support and introduces aliasing. Static endpoint
derivatives for polynomial currents at zero time avoid this reweighting.

Periodic Boundary Conditions
-----------------------------

The :attr:`lsc_ivr` ensemble supports periodic systems for single-replica
propagation:

- **``replicas 1`` with PBC**: Fully supported.  The system is propagated
  as a single NVE trajectory with quantum-corrected Wigner initial
  conditions.  This is the recommended workflow for condensed-phase
  thermal conductivity calculations (e.g., with ``compute_hac``).
- **``replicas > 1`` with PBC**: Temporarily disabled.  The native batch
  neighbor path does not yet implement a validated replica-isolated periodic
  image policy; use ``replicas 1`` or separate processes.

Relationship to QCT
-------------------

Internally, ``ensemble lsc_ivr T ...`` is transformed into
``ensemble qct wigner T ...`` and all Wigner-sampling machinery is
reused.  The differences are:

1. **Ensemble type**: ``lsc_ivr`` uses type ``-14`` (vs QCT's ``-13``)
   to distinguish the two in logs and internal dispatch.
2. **PBC handling**: The LSC-IVR ensemble is intended for periodic
   systems, while QCT batch mode remains restricted to isolated molecules.
3. **Documentation**: LSC-IVR is documented separately to clarify its
   intended use case (condensed-phase quantum-corrected dynamics).

Post-processing
----------------

After the run, use ``tools/qct/lsc_ivr.py`` to compute LSC-IVR correlation
functions from the trajectory and ``qct_initial_summary.csv``.  See
:ref:`lsc_ivr` and ``docs/lsc_ivr.md`` for details.
