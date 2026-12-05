"""Propagate equal-weight LHA/LGA origins from a fixed-cell PIMD bead trajectory.

The default insertion is linear in momentum. ``--kubo-mode kinetic-cubic``
adds the local-harmonic kinetic cubic Kubo term at every origin.
"""

import argparse
import csv
import shutil
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from ase.io import iread, read, write

from lj_local_hessian import LennardJones
from lsc_ivr_lha_lga import (
    GPUMD_TIME_FS,
    compute_harmonic_kubo_kinetic_flux_eVA_ps,
    compute_linear_kubo_heat_flux_eVA_ps,
    sample_local_velocities_gpumd,
)
from verify_lga_lsc_ivr import load_hessian

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Analysis_and_Processing'))
from lsc_thermal import CURRENT_COLUMNS, read_gpumd_current


def run_gpumd(executable, directory, commands):
    (directory / 'run.in').write_text(commands)
    with (directory / 'gpumd.log').open('w') as log:
        result = subprocess.run([executable], cwd=directory, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise ValueError(f'GPUMD exited with status {result.returncode}; see {directory / "gpumd.log"}')


def atom_model(frame, masses, velocity=None):
    atoms = frame.copy()
    atoms.info.clear()
    for name in tuple(atoms.arrays):
        if name not in ('numbers', 'positions'):
            del atoms.arrays[name]
    atoms.set_array('mass', masses)
    atoms.set_array('group', np.zeros(len(atoms), dtype=int))
    if velocity is not None:
        atoms.set_array('vel', velocity)
    return atoms


def run_origin(args, frame, masses, seed, directory, pair):
    local_dir, dynamics_dir = directory / 'local', directory / 'nve'
    local_dir.mkdir(parents=True)
    dynamics_dir.mkdir()
    shutil.copyfile(args.potential, dynamics_dir / 'potential.txt')
    if pair is None:
        shutil.copyfile(args.potential, local_dir / 'potential.txt')
        write(local_dir / 'model.xyz', atom_model(frame, masses), format='extxyz')
        run_gpumd(args.gpumd, local_dir, 'potential potential.txt\ncompute_hessian analytic output hessian.out\n')
        hessian = load_hessian(local_dir / 'hessian.out')
    else:
        if not np.array_equal(frame.cell, np.diag(np.diag(frame.cell))):
            raise ValueError('LJ origins require an axis-aligned orthorhombic cell')
        _, _, _, hessian = pair.evaluate(frame.positions, np.diag(frame.cell), hessian=True)
        np.save(local_dir/'hessian.npy', hessian)
    sample = sample_local_velocities_gpumd(frame.positions, hessian, masses, args.temperature,
                                           args.scheme, np.random.default_rng(seed))
    write(dynamics_dir / 'model.xyz', atom_model(frame, masses, sample['vel_A_fs']), format='extxyz')
    run_gpumd(args.gpumd, dynamics_dir,
              'potential potential.txt\nensemble nve\ntime_step 0\ncompute 0 1 1 jp jk\n'
              'dump_xyz 1 origin.xyz precision double potential virial velocity force\nrun 1\n'
              f'ensemble nve\ntime_step {args.time_step}\ncompute 0 {args.interval} 1 jp jk\nrun {args.steps}\n')
    count = 1 + args.steps // args.interval
    current = read_gpumd_current(dynamics_dir / 'compute.out', count)
    origin = read(dynamics_dir / 'origin.xyz', format='extxyz')
    if not np.allclose(origin.arrays['vel'], sample['vel_A_fs'], rtol=0, atol=6e-9):
        raise ValueError(f'{directory}: sampled velocities changed before propagation')
    potential = origin.arrays['energy_atom']
    virial = origin.arrays['virial'].reshape(-1, 3, 3)
    velocity_ps = origin.arrays['vel'] * 1000
    kinetic = .5 * masses * np.sum((GPUMD_TIME_FS * origin.arrays['vel'])**2, axis=1)
    convective = (potential + kinetic) @ velocity_ps
    virial_current = np.einsum('nij,nj->i', virial, velocity_ps)
    if np.any(np.abs(current[0] - convective - virial_current) >
              1e-6 * (np.abs(convective) + np.abs(virial_current)) + 2e-8):
        raise ValueError(f'{directory}: time-zero total current differs from atomic dump')
    current[0] = convective + virial_current
    insertion = compute_linear_kubo_heat_flux_eVA_ps(potential, virial, sample['vel_kubo_A_ps'])
    times = np.arange(count) * args.time_step * args.interval * 1e-3
    np.savetxt(directory / 'lsc_current.csv', np.c_[times, current], delimiter=',', comments='',
               header=f'# seed={seed} temperature_K={args.temperature:.17g} '
                      f'volume_A3={frame.get_volume():.17g} log_weight=0\n' + CURRENT_COLUMNS)
    np.savez_compressed(directory / 'local_sample.npz', **sample)
    kinetic = None
    if args.kubo_mode == 'kinetic-cubic':
        force = origin.arrays.get('forces', origin.arrays.get('force'))
        if force is None and origin.calc is not None:
            force = origin.calc.results.get('forces', origin.calc.results.get('force'))
        if force is None or np.asarray(force).shape != (len(masses), 3):
            raise ValueError(f'{directory}: missing or malformed force columns')
        kinetic = compute_harmonic_kubo_kinetic_flux_eVA_ps(
            sample['vel_A_ps'], -np.asarray(force), hessian, masses, args.temperature)
    return insertion, kinetic


def run(args):
    original = read(args.mass_model, format='extxyz')
    masses = original.arrays.get('mass', original.get_masses())
    with args.potential.open() as stream:
        header = stream.readline().split()
    if not header:
        raise ValueError(f'{args.potential}: missing potential header')
    potential_type = header[0]
    pair = LennardJones.read(args.potential) if potential_type == 'lj' else None
    if pair is not None and set(original.get_chemical_symbols()) != {pair.species}:
        raise ValueError('LJ potential species must match the mass model')
    args.work.mkdir(parents=True)
    with ExitStack() as stack:
        linear_stream = stack.enter_context((args.work / 'linear_kubo.csv').open('x'))
        linear_writer = csv.writer(linear_stream)
        linear_writer.writerow(('seed', 'Ax_eVA_ps', 'Ay_eVA_ps', 'Az_eVA_ps'))
        kinetic_stream = kinetic_writer = total_stream = total_writer = None
        if args.kubo_mode == 'kinetic-cubic':
            kinetic_stream = stack.enter_context((args.work / 'kinetic_kubo.csv').open('x'))
            total_stream = stack.enter_context((args.work / 'kubo.csv').open('x'))
            kinetic_writer = csv.writer(kinetic_stream)
            total_writer = csv.writer(total_stream)
            kinetic_writer.writerow(('seed', 'Ax_eVA_ps', 'Ay_eVA_ps', 'Az_eVA_ps'))
            total_writer.writerow(('seed', 'Ax_eVA_ps', 'Ay_eVA_ps', 'Az_eVA_ps'))
        volume = None
        completed = 0
        frame_spacing = None
        last_frame_time = None
        last_selected_time = None
        for index, frame in enumerate(iread(args.bead_frames, index=':', format='extxyz')):
            timestamp = frame.info.get('Time')
            if timestamp is None:
                raise ValueError(f'frame {index}: missing Time metadata')
            frame_time = float(timestamp) * 1e-3
            if not np.isfinite(frame_time) or frame_time < 0.0:
                raise ValueError(f'frame {index}: invalid Time metadata')
            if last_frame_time is not None:
                delta = frame_time - last_frame_time
                if delta <= 0.0:
                    raise ValueError(f'frame {index}: Time must increase')
                if frame_spacing is None:
                    frame_spacing = delta
                elif abs(delta - frame_spacing) > 1e-8 * max(frame_spacing, 1e-12):
                    raise ValueError(f'frame {index}: nonuniform bead time grid')
            last_frame_time = frame_time
            if index < args.start or (index - args.start) % args.stride:
                continue
            if last_selected_time is not None:
                selected_spacing = frame_time - last_selected_time
                if selected_spacing < args.min_spacing_ps - 1e-12:
                    raise ValueError(
                        f'frame {index}: selected bead spacing {selected_spacing:.6g} ps '
                        f'is below --min-spacing-ps {args.min_spacing_ps:.6g}')
            last_selected_time = frame_time
            if not np.array_equal(frame.numbers, original.numbers) or not frame.pbc.all():
                raise ValueError(f'frame {index}: expected periodic 3D and matching mass-model atom order')
            if volume is None:
                volume = frame.cell.copy()
            if frame.get_volume() <= 0 or not np.allclose(frame.cell, volume, rtol=1e-10, atol=1e-8):
                raise ValueError(f'frame {index}: expected a positive fixed cell')
            seed = args.seed + index
            insertion, kinetic = run_origin(
                args, frame, masses, seed, args.work / f'origin-{index:06d}', pair)
            linear_writer.writerow((seed, *insertion))
            linear_stream.flush()
            if kinetic_writer is not None:
                kinetic_writer.writerow((seed, *kinetic))
                total_writer.writerow((seed, *(insertion + kinetic)))
                kinetic_stream.flush()
                total_stream.flush()
            completed += 1
            if completed == args.count:
                break
    if completed != args.count:
        raise ValueError(f'found only {completed} of {args.count} requested bead frames')
    if args.kubo_mode == 'kinetic-cubic':
        print(f'{completed} origins in {args.work}; total insertions in kubo.csv')
    else:
        print(f'{completed} origins in {args.work}; linear Kubo insertions in linear_kubo.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('gpumd', 'potential', 'work', 'mass-model', 'bead-frames'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--temperature', type=float, required=True)
    parser.add_argument('--scheme', choices=('lga', 'lha'), default='lga')
    parser.add_argument('--kubo-mode', choices=('linear', 'kinetic-cubic'), default='linear',
                        help='linear potential/virial insertion or add the local-harmonic kinetic cubic term')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--start', type=int, default=0, help='first bead file frame, zero-based')
    parser.add_argument('--stride', type=int, required=True, help='stride in bead file frames')
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--time-step', type=float, required=True, help='NVE step in fs')
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--interval', type=int, required=True)
    parser.add_argument('--min-spacing-ps', type=float, default=0.0,
                        help='minimum time between selected bead origins in ps')
    args = parser.parse_args()
    args.gpumd = args.gpumd.resolve()
    if (not np.isfinite(args.temperature) or args.temperature <= 0 or not np.isfinite(args.time_step)
            or args.time_step <= 0 or min(args.seed, args.start) < 0
            or min(args.stride, args.interval) < 1 or args.count < 2
            or args.steps < 4*args.interval or args.steps % args.interval
            or not np.isfinite(args.min_spacing_ps) or args.min_spacing_ps < 0.0):
        parser.error('expected positive temperature and time step, at least two origins, and four or more NVE samples')
    try:
        run(args)
    except (ValueError, OSError, AssertionError, np.linalg.LinAlgError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
