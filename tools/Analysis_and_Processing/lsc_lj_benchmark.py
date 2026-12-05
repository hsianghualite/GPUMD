"""Run the classical 120 K LJ argon fixed-origin and sliding-origin benchmark."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.signal import correlate

from lsc_thermal import CURRENT_SI, gk_prefactor, invert, midpoint_memory, read_gpumd_current


TEMPERATURE_K = 120.0
TIME_STEP_FS = 5
POTENTIAL = Path(__file__).resolve().parents[2] / 'potentials/lj/Ar_10A.txt'


def sliding_current_correlation(currents, lags):
    """Mean trajectory-centered dot product, dividing by the available origin count."""
    correlations = []
    for current in currents:
        centered = current - current.mean(axis=0)
        count = len(centered)
        if not 1 <= lags <= count:
            raise ValueError('requested lags exceed the trajectory length')
        products = sum(correlate(component, component, method='fft')[count-1:count-1+lags]
                       for component in centered.T)
        correlations.append(products / (count - np.arange(lags)))
    return np.mean(correlations, axis=0)


def fixed_current_products(current, lags, stride):
    """Keep products grouped by parent trajectory in the calling code."""
    origins = np.arange(0, len(current) - lags + 1, stride)
    return np.array([current[origin:origin+lags] @ current[origin] for origin in origins])


def run_trajectory(args, atoms, seed, steps, name):
    from ase.io import write

    work = args.work / name / str(seed)
    work.mkdir(parents=True)
    write(work / 'model.xyz', atoms, format='extxyz')
    shutil.copyfile(POTENTIAL, work / 'lj.txt')
    (work / 'run.in').write_text(
        f'potential lj.txt\nvelocity 120 seed {seed}\ntime_step {TIME_STEP_FS}\n'
        f'ensemble nvt_bdp 120 120 100\ndump_thermo 1000\nrun {args.equil_steps}\n'
        f'ensemble nve\ncompute 0 {args.interval} 1 jp jk\ndump_thermo 1000\nrun {steps}\n')
    with (work / 'gpumd.log').open('w') as log:
        result = subprocess.run([args.gpumd], cwd=work, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise ValueError(f'GPUMD exited with status {result.returncode}; see {work / "gpumd.log"}')
    return read_gpumd_current(work / 'compute.out', steps // args.interval)


def running_conductivity(correlation, times, volume):
    """Apply the trace average once, via gk_prefactor, to the dot product."""
    return gk_prefactor(TEMPERATURE_K, volume) * CURRENT_SI**2 * cumulative_trapezoid(
        correlation, times, initial=0)


def benchmark(args):
    from ase.build import bulk

    atoms = bulk('Ar', 'fcc', a=args.lattice, cubic=True).repeat((4, 4, 4))
    atoms.set_array('group', np.zeros(len(atoms), dtype=int))
    volume = atoms.get_volume()
    dt = args.interval * TIME_STEP_FS * 1e-3
    counts = [round(value / dt) for value in (args.reference_lag, args.fixed_lag, args.stride)]
    ref_count, fixed_count, stride = counts
    if not np.allclose(np.array(counts)*dt, [args.reference_lag, args.fixed_lag, args.stride]):
        raise ValueError('lags and origin stride must align with the current output grid')
    if (not 4 <= fixed_count < ref_count < args.production_steps // args.interval
            or stride < 1 or not 0 < args.plateau[0] < args.plateau[1] <= args.fixed_lag):
        raise ValueError('invalid reference/fixed lag, origin stride, or plateau window')

    args.work.mkdir(parents=True)
    (args.work / 'settings.json').write_text(json.dumps(vars(args), default=str, indent=2) + '\n')
    reference = [run_trajectory(args, atoms, seed, args.production_steps, 'reference')
                 for seed in range(args.reference_seed, args.reference_seed + args.references)]
    groups = [fixed_current_products(run_trajectory(args, atoms, seed, args.production_steps, 'fixed'),
                                    fixed_count+1, stride)
              for seed in range(args.fixed_seed, args.fixed_seed + args.parents)]
    times = np.arange(ref_count+1) * dt
    reference_corr = sliding_current_correlation(reference, len(times))
    reference_gk = running_conductivity(reference_corr, times, volume)
    reference_memory = midpoint_memory(reference_corr / reference_corr[0], dt)
    np.savetxt(args.work / 'reference.csv', np.c_[times, reference_corr, reference_gk,
                                                  np.r_[np.nan, reference_memory]],
               delimiter=',', comments='',
               header='time_ps,CJJ_eVA_ps_squared,kappa_GK_W_mK,G_previous_midpoint_per_ps')
    per_reference = np.array([running_conductivity(sliding_current_correlation([current], len(times)),
                                                  times, volume) for current in reference])
    np.savez_compressed(args.work / 'fixed_products.npz', products=np.stack(groups),
                        times_ps=times[:fixed_count+1], reference_GK_W_mK=per_reference)
    short = times[:fixed_count+1]
    trusted = short <= args.plateau[1] + 1e-12
    prefactor = gk_prefactor(TEMPERATURE_K, volume) * CURRENT_SI**2
    target = float(np.interp(args.target_lag, times, reference_gk))
    if not 0 < args.target_lag <= times[-1] or target <= 0:
        raise ValueError('target lag must be within the reference and yield positive GK conductivity')
    start, _, width = args.plateau

    def analyze_fixed(products):
        corr = products.mean(axis=0)
        memory, _, _, plateau, checks = invert(short[trusted], corr[trusted], 1, start, width)
        estimate = None if plateau is None else float(prefactor * corr[0] / plateau['G_per_ps'])
        return corr, memory, plateau, checks, estimate

    convergence = []
    parent_means = np.stack(groups).mean(axis=1)
    parent_counts = sorted({count for count in (4, 8, 16, args.parents) if count <= args.parents})
    for count in parent_counts:
        corr, memory, plateau, checks, estimate = analyze_fixed(parent_means[:count])
        convergence.append(dict(parents=count, origins=count * len(groups[0]), plateau=plateau,
                                diagnostics=checks, kappa_MZ_W_mK=estimate,
                                relative_error=None if estimate is None else abs(estimate / target - 1)))
    np.savetxt(args.work / 'fixed.csv', np.c_[short, corr, running_conductivity(corr, short, volume),
                                             np.pad(memory, (0, len(short)-len(memory)),
                                                    constant_values=np.nan)],
               delimiter=',', comments='', header='time_ps,CJJ_eVA_ps_squared,kappa_GK_W_mK,G_per_ps')
    rng = np.random.default_rng(20261201)
    draws = []
    for _ in range(args.bootstrap):
        sample = parent_means[rng.integers(args.parents, size=args.parents)]
        estimate = analyze_fixed(sample)[-1]
        if estimate is not None:
            draws.append(estimate)
    matched = convergence[-1]['relative_error']
    summary = dict(volume_A3=volume, reference_C0_SI=reference_corr[0] * CURRENT_SI**2,
                   reference_target_lag_ps=args.target_lag, reference_GK_W_mK=target,
                   per_reference_GK_W_mK=[float(np.interp(args.target_lag, times, values))
                                           for values in per_reference],
                   matched_within_5_percent=matched is not None and matched < 0.05,
                   fixed_convergence=convergence,
                   bootstrap_parents=dict(accepted=len(draws), attempted=args.bootstrap,
                                          CI95_W_mK=np.percentile(draws, [2.5, 97.5]).tolist()
                                          if len(draws) >= max(20, .8*args.bootstrap) else None))
    (args.work / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(f'{args.work / "summary.json"}: {convergence[-1]["origins"]} origins, '
          f'{checks["reason"]}, sliding GK at {args.target_lag:g} ps = {target:.6f} W/(m K)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpumd', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True, help='new working directory')
    parser.add_argument('--lattice', type=float, default=5.4)
    parser.add_argument('--parents', type=int, default=30)
    parser.add_argument('--references', type=int, default=6)
    parser.add_argument('--fixed-seed', type=int, default=401)
    parser.add_argument('--reference-seed', type=int, default=501)
    parser.add_argument('--production-steps', type=int, default=40000)
    parser.add_argument('--equil-steps', type=int, default=2000)
    parser.add_argument('--interval', type=int, default=4)
    parser.add_argument('--reference-lag', type=float, default=10.)
    parser.add_argument('--fixed-lag', type=float, default=5.)
    parser.add_argument('--stride', type=float, default=2.)
    parser.add_argument('--plateau', nargs=3, type=float, default=(.3, 2.5, .4))
    parser.add_argument('--target-lag', type=float, default=5.)
    parser.add_argument('--bootstrap', type=int, default=300)
    args = parser.parse_args()
    args.gpumd = args.gpumd.resolve()
    if (min(args.interval, args.production_steps, args.equil_steps) <= 0 or args.parents < 2
            or args.references < 2 or args.bootstrap < 0 or args.lattice <= 0
            or args.production_steps % args.interval or args.work.exists() or not args.gpumd.is_file()):
        parser.error('expected a GPUMD executable, new work path, and valid trajectory settings')
    fixed = range(args.fixed_seed, args.fixed_seed + args.parents)
    reference = range(args.reference_seed, args.reference_seed + args.references)
    if min(fixed.start, reference.start) < 0 or set(fixed).intersection(reference):
        parser.error('fixed and reference seeds must be nonnegative and disjoint')
    try:
        benchmark(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
