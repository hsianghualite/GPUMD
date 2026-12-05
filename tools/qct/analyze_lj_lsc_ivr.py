"""Compare fixed-origin LJ LSC data with independent classical and RPMD trajectories."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import iread, read
from scipy.integrate import cumulative_trapezoid
from scipy.signal import correlate

from lj_local_hessian import LennardJones
from lsc_ivr_lha_lga import GPUMD_TIME_FS, KB_EV_K

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Analysis_and_Processing'))
from lsc_thermal import CURRENT_SI, gk_prefactor, invert, read_gpumd_current, read_origins


def read_bead_currents(directory, pair, masses, lengths):
    """Average the physical current symbol over beads in the centroid COM frame."""
    paths = sorted(directory.glob('beads_dump_*.xyz'))
    if not paths:
        raise ValueError(f'{directory}: no bead dumps')
    frames = (iread(path, index=':', format='extxyz') for path in paths)
    output = []
    for beads in zip(*frames, strict=True):
        timestamp = float(beads[0].info['Time']) * 1e-3
        if any(len(frame) != len(masses) or not np.allclose(frame.cell, np.diag(lengths))
               or float(frame.info['Time']) * 1e-3 != timestamp for frame in beads):
            raise ValueError(f'{directory}: inconsistent atom count, cell, or time across beads')
        velocities = np.array([frame.arrays['vel'] for frame in beads]) * 1000
        velocities -= np.einsum('a,bad->d', masses, velocities) / (len(beads)*masses.sum())
        linear, total = np.zeros(3), np.zeros(3)
        for frame, velocity in zip(beads, velocities):
            potential, _, virial, _ = pair.evaluate(frame.positions, lengths)
            current = potential @ velocity + np.einsum('nij,nj->i', virial, velocity)
            kinetic = .5 * masses * np.sum((velocity * GPUMD_TIME_FS * 1e-3)**2, axis=1)
            linear += current
            total += current + kinetic @ velocity
        output.append(np.r_[timestamp, linear / len(beads), total / len(beads)])
    if len(output) < 5:
        raise ValueError(f'{directory}: fewer than five bead frames')
    return np.asarray(output)


def cross_correlation(initial, propagated, lags):
    count = len(initial)
    if initial.shape != propagated.shape or not 1 <= lags <= count:
        raise ValueError('invalid sliding-origin current grids')
    initial, propagated = initial - initial.mean(axis=0), propagated - propagated.mean(axis=0)
    products = sum(correlate(right, left, method='fft')[count-1:count-1+lags]
                   for left, right in zip(initial.T, propagated.T))
    return products / (count - np.arange(lags))


def summarize_running(curves, lags, scale, sample_times):
    running = scale * cumulative_trapezoid(curves, lags, axis=1, initial=0)
    count = len(curves)
    mean = running.mean(axis=0)
    sem = running.std(axis=0, ddof=1) / np.sqrt(count)
    sampled = {}
    for lag in sample_times:
        index = np.searchsorted(lags, lag)
        if lag <= lags[-1] + 1e-12:
            sampled[str(lag)] = dict(mean=float(mean[index]), sem=float(sem[index]),
                                     trajectory_values=running[:, index].tolist())
    return running, mean, sem, sampled


def bead_sampling(path, pair, lengths):
    frames = list(iread(path, index=':', format='extxyz'))
    positions = np.array([frame.positions for frame in frames])
    time = np.array([float(frame.info['Time'])*1e-3 for frame in frames])
    if len(time) < 2 or not np.allclose(np.diff(time), time[1]-time[0], rtol=1e-8, atol=1e-12):
        raise ValueError(f'{path}: expected a uniform sampling grid')
    steps = np.diff(positions, axis=0)
    steps -= lengths * np.rint(steps / lengths)
    centered = steps - steps.mean(axis=1, keepdims=True)
    displacement = np.cumsum(centered, axis=0)
    energies = np.array([pair.evaluate(frame, lengths)[0].sum() for frame in positions])
    correlation = cross_correlation(energies[:, None], energies[:, None], len(time)//2)
    positive = np.flatnonzero(correlation[1:] <= 0)
    stop = positive[0]+1 if positive.size else len(correlation)
    tau = (time[1]-time[0])*(.5 + np.sum(correlation[1:stop]/correlation[0]))
    return dict(frames=len(time), spacing_ps=float(time[1]-time[0]),
                energy_per_atom_eV=float(energies.mean()/positions.shape[1]),
                energy_tau_ps=float(tau), energy_acf_first_zero_observed=bool(positive.size),
                end_com_removed_msd_A2=float(np.mean(np.sum(displacement[-1]**2, axis=1))))


def analyze(args):
    root = args.work
    origins = root/'lga-linear'
    paths = sorted(origins.glob('origin-*/lsc_current.csv'))
    times, products, _, temperature, volume = read_origins(paths, origins/'linear_kubo.csv')
    pair = LennardJones.read(root/'pimd16'/'lj.txt')
    model = read(root/'pimd16'/'model.xyz')
    lengths = np.diag(model.cell)
    if not np.array_equal(model.cell, np.diag(lengths)) or not np.isclose(model.get_volume(), volume):
        raise ValueError('expected an axis-aligned mass model matching the fixed-origin cell volume')
    masses = model.arrays.get('mass', model.get_masses())
    scale = gk_prefactor(temperature, volume)
    corr = products.mean(axis=0)
    trusted = times <= 2.5 + 1e-12
    _, _, _, plateau, diagnostic = invert(times[trusted], corr[trusted], 1, .3, .4)
    sample_times = [lag for lag in (1, 2, 3, 5, 8, 10, 15, 20, 25, 30)
                    if lag <= args.max_lag_ps + 1e-12]
    fixed_curves = products
    fixed_running = scale * cumulative_trapezoid(fixed_curves, times, axis=1, initial=0)
    fixed_mean = fixed_running.mean(axis=0)
    fixed_sem = fixed_running.std(axis=0, ddof=1) / np.sqrt(len(fixed_running))
    output = dict(temperature_K=temperature, volume_A3=volume, fixed_origins=len(paths),
                  fixed_beads=16,
                  fixed_C0_SI=corr[0], fixed_kappa_running_W_mK=float(scale*np.trapezoid(corr, times)),
                  fixed_MZ_W_mK=None if plateau is None else scale*corr[0]/plateau['G_per_ps'],
                  fixed_origin_running={
                      str(lag): dict(mean=float(fixed_mean[np.searchsorted(times, lag)]),
                                     sem=float(fixed_sem[np.searchsorted(times, lag)]),
                                     origin_values=fixed_running[
                                         :, np.searchsorted(times, lag)
                                     ].tolist())
                      for lag in sample_times if lag <= times[-1] + 1e-12
                  },
                  fixed_diagnostics=diagnostic, comparisons={})
    output['pimd_sampling'] = {name: bead_sampling(root/name/'beads_dump_0.xyz', pair, lengths)
                               for name in ('pimd8', 'pimd16')}
    with np.load(paths[0].parent/'local_sample.npz') as sample:
        output['first_origin_imaginary_modes'] = int(sample['is_imag'].sum())
    metrics = []
    for path in paths:
        with np.load(path.parent/'local_sample.npz') as sample:
            metrics.append(np.sum(masses[:, None]*sample['vel_A_fs']*sample['vel_kubo_A_fs'])
                           * GPUMD_TIME_FS**2 / ((3*len(masses)-3)*KB_EV_K*temperature))
    output['mean_mass_weighted_cross_moment_ratio'] = float(np.mean(metrics))
    np.savetxt(root/'lga-running.csv', np.c_[times, corr, scale*cumulative_trapezoid(corr, times, initial=0)],
               delimiter=',', header='time_ps,C_SI,kappa_running_W_mK', comments='')
    np.savetxt(root/'lga-fixed-running.csv', np.c_[times, fixed_mean, fixed_sem],
               delimiter=',', header='time_ps,kappa_running_mean_W_mK,kappa_running_sem_W_mK',
               comments='')
    alternative = root/'lga-linear8'
    if alternative.is_dir():
        paths8 = sorted(alternative.glob('origin-*/lsc_current.csv'))
        times8, products8, _, temperature8, volume8 = read_origins(
            paths8, alternative/'linear_kubo.csv')
        if not np.isclose(temperature8, temperature) or not np.isclose(volume8, volume):
            raise ValueError('8-bead and 16-bead fixed origins use different conditions')
        corr8 = products8.mean(axis=0)
        trusted8 = times8 <= 2.5 + 1e-12
        _, _, _, plateau8, diagnostic8 = invert(
            times8[trusted8], corr8[trusted8], 1, .3, .4)
        running8 = scale * cumulative_trapezoid(products8, times8, axis=1, initial=0)
        mean8 = running8.mean(axis=0)
        sem8 = running8.std(axis=0, ddof=1) / np.sqrt(len(running8))
        output['fixed8_origins'] = len(paths8)
        output['fixed8_beads'] = 8
        output['fixed8_C0_SI'] = corr8[0]
        output['fixed8_kappa_running_W_mK'] = float(scale*np.trapezoid(corr8, times8))
        output['fixed8_MZ_W_mK'] = None if plateau8 is None else scale*corr8[0]/plateau8['G_per_ps']
        output['fixed8_diagnostics'] = diagnostic8
        output['fixed8_origin_running'] = {
            str(lag): dict(mean=float(mean8[np.searchsorted(times8, lag)]),
                           sem=float(sem8[np.searchsorted(times8, lag)]),
                           origin_values=running8[
                               :, np.searchsorted(times8, lag)
                           ].tolist())
            for lag in sample_times if lag <= times8[-1] + 1e-12
        }
        np.savetxt(root/'lga-fixed8-running.csv', np.c_[times8, mean8, sem8],
                   delimiter=',',
                   header='time_ps,kappa_running_mean_W_mK,kappa_running_sem_W_mK',
                   comments='')

    classical = [read_gpumd_current(path/'compute.out', 5000) for path in sorted(root.glob('classical-*'))]
    rpm = []
    for path in sorted(root.glob('rpmd8-*')):
        data = read_bead_currents(path, pair, masses, lengths)
        if not np.allclose(np.diff(data[:, 0]), .04, rtol=1e-8, atol=1e-12):
            raise ValueError(f'{path}: expected RPMD sampling every 0.04 ps')
        np.savetxt(path/'bead_current.csv', data, delimiter=',')
        rpm.append(data)
    if len(classical) < 2 or len(rpm) < 2:
        raise ValueError('at least two independent classical and RPMD reference runs are required')
    for name, pairs, step in (
            ('classical_total', [(trace, trace) for trace in classical], .02),
            ('rpmd8_linear_total', [(trace[:, 1:4], trace[:, 4:7]) for trace in rpm], .04),
            ('rpmd8_total', [(trace[:, 4:7], trace[:, 4:7]) for trace in rpm], .04)):
        lags = np.arange(round(args.max_lag_ps/step)+1)*step
        if len(lags) > min(len(trace) for trace, _ in pairs):
            raise ValueError(f'{name}: max lag exceeds the available trajectory length')
        corrs = np.array([cross_correlation(initial, propagated, len(lags))*CURRENT_SI**2
                          for initial, propagated in pairs])
        _, mean, sem, sampled = summarize_running(corrs, lags, scale, sample_times)
        np.savetxt(root/f'{name}.csv', np.c_[lags, corrs.mean(axis=0), mean, sem],
                   delimiter=',',
                   header='time_ps,C_SI,kappa_running_mean_W_mK,kappa_running_sem_W_mK',
                   comments='')
        output['comparisons'][name] = dict(trajectories=len(corrs),
            mean_C0_SI=float(corrs[:, 0].mean()), running_W_mK=sampled)
    (root/'comparison.json').write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path, help='LJ neon pilot directory, using the documented run layout')
    parser.add_argument('--max-lag-ps', type=float, default=10.0,
                        help='longest running-integral lag to report')
    args = parser.parse_args()
    if not np.isfinite(args.max_lag_ps) or args.max_lag_ps <= 0:
        parser.error('expected a positive finite maximum lag')
    try:
        analyze(args)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
