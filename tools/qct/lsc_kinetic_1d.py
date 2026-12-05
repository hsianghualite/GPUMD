"""One-dimensional kinetic-current insertions and frozen closure references."""

import numpy as np

QUARTIC_REFERENCES = {
    'exact_wigner_lsc': (2.68957306, 9.57814834, 1.85466531, 0.31426389),
    'opig_frozen_lh': (2.86388159, 9.28735001, 2.00326954, 0.33318190),
    'opig_bare': (3.87305392, 11.55106923, 2.78366571, 0.28440831),
    'lga_lh': (2.76875887, 8.79559962, 1.96283169, 0.32336350),
    'tga_packet_lh': (2.55796345, 10.81325483, 1.72054786, 0.35924471),
    'classical_bare': (2.17013889, 5.95423089, 1.55412410, 0.31572012),
}
QUANTUM_QUARTIC = np.array([2.689573064259, 9.134568792896, 1.889630518289, 0.411695191122])
CLOSURE_METHODS = tuple(QUARTIC_REFERENCES) + ('quantum',)
CURRENT_COLUMNS = 'time_ps,Jx_eVA_ps,Jy_eVA_ps,Jz_eVA_ps'


def thermal_precision(beta, hbar, mass, omega):
    """Return the harmonic thermal momentum precision for positive omega."""
    half = np.asarray(0.5 * beta * hbar * omega, dtype=float)
    if not np.isfinite(half).all() or np.any(half < 0):
        raise ValueError('thermal precision requires nonnegative finite beta*hbar*omega')
    precision = np.empty_like(half)
    nonzero = half != 0
    np.divide(2 * np.tanh(half), mass * hbar * omega, out=precision, where=nonzero)
    precision[~nonzero] = beta / mass
    return precision


def local_harmonic_kinetic_insertion(momentum, precision, beta, hbar,
                                     force, stiffness, mass, volume=1.0):
    """Return the normalized local-harmonic Kubo kinetic-current insertion.

    The force is -V'(x), precision is A(x), and the result is I_W(x,p), not
    W(x,p) I_W(x,p). It is exact for a harmonic oscillator only when A is its
    thermal precision. The position dependence of a general A(x) is frozen.
    """
    values = np.broadcast_arrays(momentum, precision, beta, hbar, force, stiffness, mass, volume)
    if not all(np.isfinite(value).all() for value in values):
        raise ValueError('insertion inputs must be finite')
    if np.any(np.asarray(beta) <= 0) or np.any(np.asarray(hbar) <= 0) or np.any(np.asarray(mass) <= 0):
        raise ValueError('beta, hbar, and mass must be positive')
    momentum, precision, beta, hbar, force, stiffness, mass, volume = values
    spatial = mass * stiffness * precision
    cubic = precision * (1 - hbar**2 * precision * spatial / 6) * momentum**3
    linear = hbar**2 * precision * (3 * spatial - (mass * precision * force)**2) * momentum / 4
    return (cubic + linear) / (2 * mass * beta * volume)


def local_harmonic_kinetic_curvature(momentum, precision, beta, hbar,
                                     force, stiffness, mass, volume=1.0):
    """Return -<D ddot J> for one phase point under classical propagation."""
    acceleration = 3 * (2 * momentum * force**2 - momentum**3 * stiffness / mass) / (2 * mass**2 * volume)
    return -local_harmonic_kinetic_insertion(
        momentum, precision, beta, hbar, force, stiffness, mass, volume) * acceleration


def gpumd_kinetic_current(velocity_A_fs, masses_amu, time_fs, volume_A3=None):
    """Return the extensive sum(K_i v_i) in GPUMD's eV angstrom/ps units.

    ``velocity_A_fs`` is in angstrom/femtosecond with shape (N, 3), and
    ``time_fs`` is GPUMD's natural time unit in fs (10.18051 fs). The result is
    ``sum_i K_i v_i`` with ``K_i = m_i |v_i|^2 / 2`` in eV and ``v_i`` in
    angstrom/ps. This differs from ``compute jk``, which also contains the
    potential-energy advection term. Divide by ``volume_A3`` when a current
    density is needed.
    """
    velocity_natural = velocity_A_fs * time_fs
    kinetic_ev = 0.5 * masses_amu * np.sum(velocity_natural**2, axis=1)
    current = np.einsum('i,ia->a', kinetic_ev, velocity_A_fs) * 1000
    return current if volume_A3 is None else current / volume_A3
