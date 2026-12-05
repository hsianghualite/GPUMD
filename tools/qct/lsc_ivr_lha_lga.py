"""Local Gaussian momentum, linear insertions and a harmonic cubic reference."""

from dataclasses import dataclass

import numpy as np


KB_EV_K = 8.617333262145e-5
HBAR_EV_S = 6.582119569e-16
GPUMD_TIME_FS = 10.18051
EIG_SQRT_TO_HBAR_OMEGA_EV = HBAR_EV_S / (GPUMD_TIME_FS * 1e-15)


class LHABreakdownError(ValueError):
    """An imaginary mode has u >= pi, where the LHA Gaussian fails."""


def compute_q_factors(eigvals, beta, hbar=1.0, scheme='lga', zero_tol=1e-10):
    """Return (Q, 1/Q, u, imaginary mask); the mode variance is Q/beta."""
    eigvals = np.asarray(eigvals, dtype=float)
    if eigvals.ndim != 1 or not np.isfinite(eigvals).all():
        raise ValueError('eigenvalues must be a finite vector')
    if not all(np.isfinite(value) and value > 0 for value in (beta, hbar)):
        raise ValueError('beta and hbar must be finite and positive')
    if not np.isfinite(zero_tol) or zero_tol < 0 or scheme not in ('lha', 'lga'):
        raise ValueError('expected nonnegative zero_tol and scheme lha or lga')
    real = eigvals > zero_tol
    imag = eigvals < -zero_tol
    u = beta * hbar * np.sqrt(np.where(real | imag, np.abs(eigvals), 0.0))
    if not np.isfinite(u).all():
        raise ValueError('nonfinite beta*hbar*abs(omega)')
    if scheme == 'lha' and np.any(imag & (u >= np.pi)):
        raise LHABreakdownError(f'LHA requires all imaginary u < pi; max u={u[imag].max():.16g}')

    factors = np.ones_like(u)
    for mask, coefficient, quartic in ((real, 1/12, -1/720),
                                        (imag, -1/12, 1/120 if scheme == 'lga' else -1/720)):
        small = mask & (u < 1e-4)
        factors[small] = 1 + coefficient * u[small]**2 + quartic * u[small]**4
    large_real, large_imag = real & (u >= 1e-4), imag & (u >= 1e-4)
    half = u[large_real] / 2
    factors[large_real] = half / np.tanh(half)
    half = u[large_imag] / 2
    factors[large_imag] = np.tanh(half) / half if scheme == 'lga' else half / np.tan(half)
    return factors, 1 / factors, u, imag


def finite_difference_hessian(grad_fn, q0, eps=1e-4):
    """Central differences of dV/dq (minus the force), preserving callback input shape."""
    coordinates = np.asarray(q0, dtype=float)
    if coordinates.size == 0 or not np.isfinite(coordinates).all() or not np.isfinite(eps) or eps <= 0:
        raise ValueError('expected finite coordinates and a positive finite displacement')
    hessian = np.empty((coordinates.size, coordinates.size))
    displacement = np.zeros_like(coordinates)
    for column in range(coordinates.size):
        displacement.flat[column] = eps
        plus = np.asarray(grad_fn(coordinates + displacement), dtype=float).ravel()
        minus = np.asarray(grad_fn(coordinates - displacement), dtype=float).ravel()
        displacement.flat[column] = 0
        if (plus.size != coordinates.size or minus.size != coordinates.size or
                not np.isfinite(plus).all() or not np.isfinite(minus).all()):
            raise ValueError('gradient callback must return one finite value per coordinate')
        hessian[:, column] = (plus - minus) / (2 * eps)
    return (hessian + hessian.T) / 2


def local_modes(hessian, masses_dof, mass_weighted_hessian=False, remove_com_3d=False):
    """Diagonalize in atom-major order, optionally restricting to zero total momentum."""
    masses = np.asarray(masses_dof, dtype=float)
    hessian = np.asarray(hessian, dtype=float)
    if (masses.ndim != 1 or not masses.size or not np.isfinite(masses).all()
            or np.any(masses <= 0)):
        raise ValueError('expected a vector of positive finite masses per coordinate')
    if hessian.shape != (masses.size, masses.size) or not np.isfinite(hessian).all():
        raise ValueError('Hessian must be a finite square matrix matching the coordinate count')
    dynamical = (hessian + hessian.T) / 2
    if not mass_weighted_hessian:
        inverse_root = 1 / np.sqrt(masses)
        dynamical = dynamical * inverse_root[:, None] * inverse_root[None, :]
    if not remove_com_3d:
        return np.linalg.eigh(dynamical)
    if masses.size % 3 or not np.all(masses.reshape(-1, 3) == masses[::3, None]):
        raise ValueError('COM removal requires atom-major 3D coordinates with one mass per atom')
    translations = np.sqrt(masses[::3, None]) * np.ones((1, 3))
    translations = (translations[:, :, None] * np.eye(3)).reshape(-1, 3)
    internal = np.linalg.qr(translations, mode='complete')[0][:, 3:]
    eigvals, eigvecs = np.linalg.eigh(internal.T @ dynamical @ internal)
    return eigvals, internal @ eigvecs


@dataclass
class LocalMomentumSample:
    q0: np.ndarray
    p0: np.ndarray
    p_kubo: np.ndarray
    eigvals: np.ndarray
    Q: np.ndarray
    u: np.ndarray
    is_imag: np.ndarray


def sample_local_momentum(q0, hessian_q0, masses_dof, beta, hbar=1.0, scheme='lga',
                          rng=None, zero_tol=1e-10, remove_com_3d=False,
                          mass_weighted_hessian=False, *, samples=None):
    """Draw p and its paired linear Kubo insertion at the supplied configuration.

    Coordinates must come from the desired diagonal density. A batch repeats
    the same configuration and is useful for a fixed-configuration diagnostic.
    """
    coordinates = np.asarray(q0, dtype=float).ravel()
    masses = np.asarray(masses_dof, dtype=float)
    if masses.shape != coordinates.shape or not np.isfinite(coordinates).all():
        raise ValueError('coordinates and masses must be finite and match in size')
    if samples is not None and (not isinstance(samples, (int, np.integer)) or samples <= 0):
        raise ValueError('samples must be a positive integer')
    eigvals, eigvecs = local_modes(hessian_q0, masses, mass_weighted_hessian, remove_com_3d)
    factors, inverse, u, imag = compute_q_factors(eigvals, beta, hbar, scheme, zero_tol)
    rng = np.random.default_rng() if rng is None else rng
    shape = len(eigvals) if samples is None else (samples, len(eigvals))
    mode_p = rng.standard_normal(shape) * np.sqrt(factors / beta)
    cartesian = eigvecs.T * np.sqrt(masses)
    return LocalMomentumSample(coordinates, mode_p @ cartesian, (mode_p * inverse) @ cartesian,
                               eigvals, factors, u, imag)


def sample_local_velocities_gpumd(positions_A, hessian_eV_A2, masses_amu, temperature_K,
                                  scheme='lga', rng=None, mass_weighted_hessian=False,
                                  remove_com=True, *, samples=None):
    """Return GPUMD velocities for an atom-major Hessian in eV/A^2 (or eV/A^2/amu)."""
    positions = np.asarray(positions_A, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 3 or not len(positions):
        raise ValueError('expected positions with shape (atoms, 3)')
    masses = np.atleast_1d(np.asarray(masses_amu, dtype=float))
    if masses.shape == (1,):
        masses = np.full(len(positions), masses[0])
    if masses.shape != (len(positions),):
        raise ValueError('expected a scalar mass or one mass per atom')
    if not np.isfinite(temperature_K) or temperature_K <= 0:
        raise ValueError('temperature must be finite and positive')
    sample = sample_local_momentum(
        positions, hessian_eV_A2, np.repeat(masses, 3), 1 / (KB_EV_K * temperature_K),
        hbar=EIG_SQRT_TO_HBAR_OMEGA_EV, scheme=scheme, rng=rng,
        remove_com_3d=remove_com, mass_weighted_hessian=mass_weighted_hessian, samples=samples)
    shape = sample.p0.shape[:-1] + positions.shape
    scale = masses[:, None] * GPUMD_TIME_FS
    velocity = sample.p0.reshape(shape) / scale
    kubo_velocity = sample.p_kubo.reshape(shape) / scale
    return dict(vel_A_fs=velocity, vel_A_ps=1000 * velocity, vel_kubo_A_fs=kubo_velocity,
                vel_kubo_A_ps=1000 * kubo_velocity, eigvals=sample.eigvals,
                Q=sample.Q, u=sample.u, is_imag=sample.is_imag)


def compute_linear_kubo_heat_flux_eVA_ps(per_atom_pe_eV, per_atom_virial_eV, vel_kubo_A_ps):
    """Extensive potential-advection and virial current; excludes the cubic kinetic term."""
    potential, virial, velocity = (
        np.asarray(values, dtype=float)
        for values in (per_atom_pe_eV, per_atom_virial_eV, vel_kubo_A_ps))
    if (potential.ndim != 1 or virial.shape != (len(potential), 3, 3)
            or velocity.shape != (len(potential), 3)
            or not all(np.isfinite(values).all() for values in (potential, virial, velocity))):
        raise ValueError('expected finite per-atom energies, row-major virials, and 3D velocities')
    return potential @ velocity + np.einsum('nij,nj->i', virial, velocity)


def compute_harmonic_kubo_kinetic_flux_eVA_ps(
        vel_A_ps, gradient_eV_A, hessian_eV_A2, masses_amu, temperature_K, *, remove_com=True):
    """Exact kinetic Kubo insertion for a local harmonic Hamiltonian.

    The gradient at the sampled point determines its displacement from the
    harmonic center. Flat modes are free and must have zero gradient. This
    local reference is restricted to nonnegative curvature, optionally in the
    internal subspace. For a general NEP origin, pass the instantaneous
    gradient and Hessian. The velocity input is the original Wigner draw.
    Potential-advection and virial terms require their own Kubo treatment.
    """
    from scipy.integrate import quad_vec

    masses = np.asarray(masses_amu, dtype=float)
    velocity = np.asarray(vel_A_ps, dtype=float)
    gradient = np.asarray(gradient_eV_A, dtype=float)
    if (masses.ndim != 1 or velocity.shape != (len(masses), 3) or gradient.shape != velocity.shape
            or not np.isfinite(velocity).all() or not np.isfinite(gradient).all()
            or not np.isfinite(temperature_K) or temperature_K <= 0):
        raise ValueError('expected finite velocities, gradients, atomic masses and positive temperature')
    eigvals, modes = local_modes(hessian_eV_A2, np.repeat(masses, 3), remove_com_3d=remove_com)
    if np.any(eigvals < -1e-10):
        raise ValueError('harmonic cubic Kubo reference requires nonnegative curvature')
    roots = np.sqrt(masses[:, None])
    time_ps = GPUMD_TIME_FS * 1e-3
    thermal_energy = KB_EV_K * temperature_K
    momentum = (velocity * roots * time_ps).ravel() @ modes
    force_gradient = (gradient / roots).ravel() @ modes
    flat = eigvals <= 1e-10
    if np.any(np.abs(force_gradient[flat]) > 1e-8):
        raise ValueError('harmonic cubic Kubo reference requires zero gradient along free modes')
    frequency = np.sqrt(np.maximum(eigvals, 0))
    frequency[flat] = 0
    factors, _, u, _ = compute_q_factors(frequency**2, 1/thermal_energy, EIG_SQRT_TO_HBAR_OMEGA_EV)
    shift_amplitude = np.divide(force_gradient, frequency, out=np.zeros_like(frequency), where=~flat)
    position_shift_cov = (EIG_SQRT_TO_HBAR_OMEGA_EV * frequency / 2)**2 / (thermal_energy*factors)
    atom_modes = modes.reshape(len(masses), 3, len(frequency))
    covariance = np.einsum('iam,m,ibm->iab', atom_modes, position_shift_cov, atom_modes)
    trace = np.trace(covariance, axis1=1, axis2=2)

    def integrand(fraction):
        low = np.exp(-fraction*u)
        high = np.exp(-(1-fraction)*u)
        normalization = 1 + np.exp(-u)
        real = np.einsum('iam,m->ia', atom_modes, momentum * (low + high) / normalization)
        imaginary = np.einsum('iam,m->ia', atom_modes, shift_amplitude * (high - low) / normalization)
        norm = np.sum(real**2 - imaginary**2, axis=1)
        cross = np.sum(real*imaginary, axis=1)
        moment = ((norm + trace)[:, None]*real - 2*cross[:, None]*imaginary
                  + 2*np.einsum('iab,ib->ia', covariance, real))
        return np.sum(moment / roots, axis=0) / (2*time_ps)

    result, error, info = quad_vec(integrand, 0, 1, epsabs=1e-11, epsrel=1e-10, full_output=True)
    if not info.success and (info.status != 2 or error > max(1e-11, 1e-10*np.linalg.norm(result))):
        raise ValueError(f'harmonic cubic Kubo quadrature failed: {info.message}')
    return result
