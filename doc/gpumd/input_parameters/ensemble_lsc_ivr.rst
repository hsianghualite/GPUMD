.. _kw_ensemble_lsc_ivr:

:attr:`ensemble` (LSC-IVR)
==========================

The :attr:`lsc_ivr` variant of the :attr:`ensemble` keyword provides a
dedicated entry point for Linearized Semiclassical Initial Value
Representation (:term:`LSC-IVR`) calculations.

LSC-IVR generates quantum-corrected initial conditions by Wigner sampling
(default) or by :ref:`Thermal Gaussian packet sampling <tga_sampling>`
(``sampling tga``) and then propagates the system with classical NVE
dynamics.  The key advantage over the :attr:`qct` ensemble's ``wigner`` mode
is that :attr:`lsc_ivr` explicitly supports periodic boundary conditions
(PBC), making it suitable for condensed-phase systems such as crystalline
solids and liquids.

Syntax
------

::

    ensemble lsc_ivr T [key=value ...]

where ``T`` is the sampling temperature in Kelvin (use ``0`` for
ground-state Wigner; ``sampling tga`` requires ``T > 0``).  The remaining
key-value pairs are identical to those accepted by ``ensemble qct wigner``
plus the ``sampling`` options listed below.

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
  ``wigner`` (default) or ``tga``.  ``sampling tga`` draws one phase point
  from a thermal Gaussian packet instead of the harmonic Wigner distribution
  and accepts the additional options ``active_axes``, ``active_atoms``,
  ``ode_rtol``, ``ode_atol_scale``, ``tga_mh_steps``, ``tga_max_steps`` and
  ``tga_proposal_scale`` described in :ref:`tga_sampling`.  It requires
  ``replicas 1`` and treats anharmonic reweighting as disabled.

The automatic Hessian is evaluated at the current simulation structure
(``model.xyz``, or a structure produced by an earlier ``minimize`` command)
with the analytic NEP Hessian. It requires exactly one ordinary single-GPU NEP
potential and does not support ``NEP_MULTIGPU``, temperature-dependent NEP,
ILP, or the :attr:`dftd3` correction. Analytic Hessian failures are fatal;
GPUMD never falls back to finite differences. External ``eigenvector`` and
``modes`` inputs remain supported.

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
