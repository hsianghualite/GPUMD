"""Check conditional momentum statistics from independent draws at one fixed configuration."""

import argparse
import glob
from pathlib import Path

import numpy as np
from scipy.io import mmread
from scipy.stats import beta as beta_distribution
from scipy.stats import chi2, combine_pvalues

from lsc_ivr_lha_lga import GPUMD_TIME_FS, HBAR_EV_S, KB_EV_K, local_modes


VELOCITY_SCALE = {'gpumd_internal': 1., 'A/fs': GPUMD_TIME_FS,
                  'A/ps': GPUMD_TIME_FS / 1000, 'm/s': GPUMD_TIME_FS / 1e5}


def q_real(u):
    half = np.asarray(u) / 2
    return np.divide(half, np.tanh(half), out=np.ones_like(half), where=half != 0)


def q_imag_lga(u):
    return 1 / q_real(u)


def q_imag_lha(u):
    half = np.asarray(u) / 2
    result = np.divide(half, np.tan(half), out=np.ones_like(half), where=(half > 0) & (half < np.pi/2))
    return np.where(half < np.pi/2, result, np.nan)


def load_array_file(path):
    suffix = Path(path).suffix.lower()
    if suffix == '.npy':
        return np.load(path, allow_pickle=False)
    if suffix == '.npz':
        with np.load(path, allow_pickle=False) as arrays:
            if len(arrays.files) != 1:
                raise ValueError(f'{path}: expected a single array in the archive')
            return arrays[arrays.files[0]]
    return np.loadtxt(path, delimiter=',' if suffix == '.csv' else None)


def load_hessian(path, order='auto'):
    """Read a dense Hessian or a GPUMD Matrix Market export in atom-major order."""
    path = Path(path)
    order_line = ''
    if path.suffix.lower() not in ('.npy', '.npz'):
        with path.open() as stream:
            for line in stream:
                if not line.lstrip().startswith(('#', '%')):
                    break
                if 'coordinate_order' in line:
                    order_line = line
        with path.open() as stream:
            is_market = stream.readline().startswith('%%MatrixMarket')
    else:
        is_market = False
    if is_market:
        matrix = mmread(path)
        matrix = matrix.toarray() if hasattr(matrix, 'toarray') else matrix
    else:
        matrix = load_array_file(path)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] % 3:
        raise ValueError(f'{path}: expected a square 3N by 3N Hessian')
    if order == 'soa' or (order == 'auto' and ('soa' in order_line or 'x_all_y_all_z_all' in order_line)):
        dimension = len(matrix)
        permutation = np.arange(dimension).reshape(3, -1).T.ravel()
        matrix = matrix[np.ix_(permutation, permutation)]
    return matrix


def read_extxyz_velocities(paths):
    from ase.io import iread

    velocities = []
    first = None
    for path in paths:
        for frame in iread(path, index=':', format='extxyz'):
            name = next((key for key in ('vel', 'velocities', 'v', 'vel_natural')
                         if key in frame.arrays), None)
            if name is None or frame.arrays[name].shape != (len(frame), 3):
                raise ValueError(f'{path}: expected a three-column velocity or momentum property')
            masses = frame.arrays.get('mass', frame.get_masses())
            if first is None:
                first = frame, masses, name
            ref, ref_mass, ref_name = first
            if (not np.array_equal(ref.numbers, frame.numbers) or ref_name != name
                    or not np.array_equal(ref.pbc, frame.pbc)
                    or not np.allclose(ref.cell, frame.cell, atol=1e-7, rtol=0)
                    or not np.allclose(ref.positions, frame.positions, atol=1e-7, rtol=0)
                    or not np.allclose(ref_mass, masses, atol=1e-8, rtol=0)):
                raise ValueError(f'{path}: samples must share one fixed geometry, cell, and atom/mass ordering')
            velocities.append(frame.arrays[name])
    if first is None:
        raise ValueError('no extxyz samples found')
    return np.stack(velocities), first[1], first[2]


def load_velocities(specifications):
    paths = [path for item in specifications for path in (sorted(glob.glob(item)) or [item])]
    if len(paths) != len({Path(path).resolve() for path in paths}):
        raise ValueError('duplicate velocity input file')
    xyz = [Path(path).suffix.lower() in ('.xyz', '.extxyz') for path in paths]
    if all(xyz):
        return read_extxyz_velocities(paths)
    if any(xyz):
        raise ValueError('use either extxyz or array inputs for each verification')
    if len(paths) == 1:
        return load_array_file(paths[0]), None, None
    arrays = [load_array_file(path) for path in paths]
    return np.stack([array.ravel() for array in arrays]), None, None


def parse_masses_arg(argument, inferred, n_atoms):
    if argument is None:
        if inferred is None:
            raise ValueError('array inputs require --masses (amu or a mass array file)')
        masses = inferred
    else:
        try:
            masses = np.full(n_atoms, float(argument))
        except ValueError:
            masses = load_array_file(argument)
    masses = np.asarray(masses, dtype=float).ravel()
    if masses.size == n_atoms:
        return np.repeat(masses, 3)
    if masses.size != 3 * n_atoms:
        raise ValueError('expected one mass per atom or one mass per degree of freedom')
    return masses


def _variance_test(measured, prediction, sample_count):
    if not len(prediction) or not np.isfinite(prediction).all():
        return None
    ratio = measured / prediction
    tails = 2 * np.minimum(chi2.cdf(sample_count*ratio, sample_count),
                           chi2.sf(sample_count*ratio, sample_count))
    probability = combine_pvalues(np.maximum(tails, np.finfo(float).tiny)).pvalue
    return float(probability)


def verify_lga_momenta(velocities, masses_3n, hessian, temperature_K, vel_unit='A/fs',
                       input_is_momentum=False, mass_weighted_hessian=False,
                       freq_cut_THz=.05, alpha=.001, remove_com=False):
    """Test variance models and mode independence under centered independent Gaussian draws."""
    values = np.asarray(velocities, dtype=float)
    if values.ndim == 3 and values.shape[-1] == 3:
        values = values.reshape(len(values), -1)
    if (values.ndim != 2 or len(values) < 3 or not values.shape[1] or values.shape[1] % 3
            or not np.isfinite(values).all()):
        raise ValueError('expected at least three finite samples with shape (samples, atoms, 3) or (samples, 3N)')
    if (not np.isfinite(temperature_K) or temperature_K <= 0 or not 0 < alpha < 1
            or not np.isfinite(freq_cut_THz) or freq_cut_THz <= 0 or vel_unit not in VELOCITY_SCALE):
        raise ValueError('invalid temperature, significance, frequency cutoff or velocity unit')
    masses = np.asarray(masses_3n, dtype=float)
    if masses.shape != (values.shape[1],):
        raise ValueError('masses must match the velocity coordinates')
    eigvals, modes = local_modes(hessian, masses, mass_weighted_hessian, remove_com)
    if not eigvals.size:
        raise ValueError('no internal degrees of freedom after COM removal')
    root_mass = np.sqrt(masses)
    natural = values * VELOCITY_SCALE[vel_unit]
    weighted = natural / root_mass if input_is_momentum else natural * root_mass
    kbt = KB_EV_K * temperature_K
    if remove_com and not np.allclose(weighted, (weighted @ modes) @ modes.T, rtol=0,
                                      atol=1e-6*np.sqrt(kbt)):
        raise ValueError('input momenta carry COM drift despite --remove-com')
    modal = (weighted @ modes) / np.sqrt(kbt)
    count = len(modal)
    measured = np.mean(modal**2, axis=0)
    omega_rad_fs = np.sqrt(np.abs(eigvals)) / GPUMD_TIME_FS
    freq = np.sign(eigvals) * omega_rad_fs * (1000 / (2*np.pi))
    u = omega_rad_fs * HBAR_EV_S * 1e15 / kbt
    real, imag = freq >= freq_cut_THz, freq <= -freq_cut_THz
    zero = ~(real | imag)
    real_qm = q_real(u[real])
    imag_lga, imag_lha = q_imag_lga(u[imag]), q_imag_lha(u[imag])
    tests = dict(real_qm=_variance_test(measured[real], real_qm, count),
                 real_cl=_variance_test(measured[real], np.ones(real.sum()), count),
                 imag_lga=_variance_test(measured[imag], imag_lga, count),
                 imag_lha=_variance_test(measured[imag], imag_lha, count),
                 imag_cl=_variance_test(measured[imag], np.ones(imag.sum()), count),
                 near_zero=_variance_test(measured[zero], q_real(u[zero]), count))

    active = modal[:, (real | imag) & (measured > 1e-12)]
    dimensions = active.shape[1]
    basis_p = None
    if 1 < dimensions and count > dimensions:
        standardized = active / np.sqrt(np.mean(active**2, axis=0))
        normalized_gram = standardized.T @ standardized / count
        sign, logdet = np.linalg.slogdet(normalized_gram)
        basis_p = float(chi2.sf(-(count - (2*dimensions+5)/6) * logdet,
                                dimensions*(dimensions-1)//2)) if sign > 0 else 0.
    mean_p = None
    if dimensions:
        scaled_mean_square = np.minimum(np.mean(active, axis=0)**2 / np.mean(active**2, axis=0), 1.)
        mean_p = float(combine_pvalues(np.maximum(beta_distribution.sf(
            scaled_mean_square, .5, (count-1)/2), np.finfo(float).tiny)).pvalue)

    passed = {name: value is not None and value >= alpha for name, value in tests.items()}
    if mean_p is not None and mean_p < alpha:
        verdict = 'NONZERO_MODAL_MEAN'
    elif basis_p is not None and basis_p < alpha:
        verdict = 'NON_LOCAL_OR_WRONG_HESSIAN_BASIS'
    elif real.any() and not passed['real_qm']:
        verdict = 'CLASSICAL_MAXWELL_BOLTZMANN' if passed['real_cl'] else 'REAL_BRANCH_MISMATCH'
    elif not imag.any():
        verdict = 'REAL_BRANCH_OK_BUT_NO_IMAGINARY_MODES' if real.any() else 'NO_ACTIVE_MODES'
    elif np.all(measured[imag] < 1e-8):
        verdict = 'IMAGINARY_MODES_ZEROED_NOT_LGA'
    elif passed['imag_lga'] and (passed['imag_lha'] or passed['imag_cl'] or (dimensions > 1 and basis_p is None)):
        verdict = 'CONSISTENT_WITH_LGA_LOW_DISCRIMINATION'
    elif passed['imag_lga']:
        verdict = 'CONFIRMED_LGA_LSC_IVR'
    elif passed['imag_lha']:
        verdict = 'LHA_LSC_IVR_NOT_LGA'
    elif passed['imag_cl']:
        verdict = 'IMAGINARY_CLASSICAL_FALLBACK_NOT_LGA'
    else:
        verdict = 'IMAGINARY_BRANCH_UNKNOWN_SCHEME'
    return dict(verdict=verdict, n_samples=count, n_real=int(real.sum()), n_imag=int(imag.sum()),
                n_zero=int(zero.sum()), temperature_K=temperature_K, p_basis=basis_p, p_mean=mean_p,
                hessian_asym=float(np.max(np.abs(hessian - np.transpose(hessian)))),
                tests=tests, signed_freq_THz=freq, u=u, R_meas=measured,
                ci95_lo=measured*count/chi2.ppf(.975, count),
                ci95_hi=measured*count/chi2.ppf(.025, count),
                Q_lga_pred=np.where(imag, q_imag_lga(u), q_real(u)),
                Q_lha_pred=np.where(imag, q_imag_lha(u), q_real(u)))


def print_report(result, max_rows=24):
    print(result['verdict'])
    print(f'{result["n_samples"]} samples at {result["temperature_K"]:g} K; '
          f'{result["n_real"]} real, {result["n_imag"]} imaginary, {result["n_zero"]} below cutoff')
    print(f'Hessian max asymmetry {result["hessian_asym"]:.5g}; '
          f'basis p={result["p_basis"]}; centered mean p={result["p_mean"]}')
    print('Variance test p-values', result['tests'])
    print('frequency_THz          u        R       CI95 low/high       Q_LGA    Q_LHA')
    indices = np.argsort(result['signed_freq_THz'])[:max_rows]
    for index in indices:
        print(' '.join(f'{result[key][index]:10.5g}' for key in (
            'signed_freq_THz', 'u', 'R_meas', 'ci95_lo', 'ci95_hi', 'Q_lga_pred', 'Q_lha_pred')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--velocities', nargs='+', required=True, help='extxyz or numpy/text inputs')
    parser.add_argument('--hessian', required=True, type=Path)
    parser.add_argument('--hessian-order', choices=('auto', 'atom', 'soa'), default='auto')
    parser.add_argument('--temperature', required=True, type=float)
    parser.add_argument('--masses', help='scalar amu or a mass file; defaults to extxyz masses')
    parser.add_argument('--vel-unit', choices=VELOCITY_SCALE)
    parser.add_argument('--input-is-momentum', action='store_true', help='momenta in amu times selected velocity unit')
    parser.add_argument('--mass-weighted-hessian', action='store_true')
    parser.add_argument('--remove-com', action='store_true', help='test COM-constrained samples in internal modes')
    parser.add_argument('--freq-cut', type=float, default=.05)
    parser.add_argument('--alpha', type=float, default=.001)
    args = parser.parse_args()
    try:
        values, inferred, property_name = load_velocities(args.velocities)
        hessian = load_hessian(args.hessian, args.hessian_order)
        masses = parse_masses_arg(args.masses, inferred, len(hessian)//3)
        unit = args.vel_unit or ('gpumd_internal' if property_name == 'vel_natural' else 'A/fs')
        result = verify_lga_momenta(values, masses, hessian, args.temperature, unit,
                                    args.input_is_momentum, args.mass_weighted_hessian,
                                    args.freq_cut, args.alpha, args.remove_com)
    except (ValueError, OSError, KeyError, np.linalg.LinAlgError) as error:
        parser.error(str(error))
    print_report(result)


if __name__ == '__main__':
    main()
