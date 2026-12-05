"""Propagate externally supplied phase points without resampling their velocities.

Each input frame must contain ``vel:R:3`` in angstrom/femtosecond and share the
cell, PBC, and atom order of ``--model``. GPUMD performs classical NVE
propagation only; no initial distribution is sampled here. The outputs keep the
native total current (``compute jp jk``) separate from the pure kinetic-advection
current, and write separable per-origin products. No thermal conductivity is
inferred.
"""

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
from ase.io import read

from lsc_ivr_lha_lga import GPUMD_TIME_FS
from lsc_kinetic_1d import CLOSURE_METHODS, gpumd_kinetic_current
from run_local_lsc_ivr import run_gpumd

CURRENT_COLUMNS = 'time_ps,Jx_eVA_ps,Jy_eVA_ps,Jz_eVA_ps'
PRODUCT_COLUMNS = 'time_ps,AxJx_eV2_A2_ps2,AyJy_eV2_A2_ps2,AzJz_eV2_A2_ps2'
KUBO_COLUMNS = ('time_ps,'
                'AxJx_eV2_A2_ps2,AyJy_eV2_A2_ps2,AzJz_eV2_A2_ps2,'
                'AxJkinx_eV2_A2_ps2,AyJkiny_eV2_A2_ps2,AzJkinz_eV2_A2_ps2')
GPUMD_TIME_PS = GPUMD_TIME_FS * 1e-3
ORIGIN_COLUMNS = ('seed', 'method', 'source', 'volume_A3', 'temperature_K',
                  'time_step_fs', 'steps', 'interval')


def validate_frame(frame, reference, label):
    if (not np.array_equal(frame.numbers, reference.numbers)
            or not np.array_equal(frame.pbc, reference.pbc)
            or not np.allclose(frame.cell, reference.cell, rtol=0, atol=1e-10)):
        raise ValueError(f'{label}: cell, PBC, or atom order differs from the model')
    # ASE maps an extxyz ``vel:R:3`` column to ``atoms.arrays['momenta']`` on read;
    # accept that spelling but normalize to ``vel`` for GPUMD's writer.
    if 'vel' not in frame.arrays and 'momenta' in frame.arrays:
        frame.set_array('vel', np.array(frame.arrays['momenta'], dtype=float))
    if 'vel' not in frame.arrays or frame.arrays['vel'].shape != (len(frame), 3):
        raise ValueError(f'{label}: expected a vel:R:3 (or momenta:R:3) property '
                         'in angstrom/femtosecond')
    if not np.isfinite(frame.positions).all() or not np.isfinite(frame.arrays['vel']).all():
        raise ValueError(f'{label}: nonfinite position or velocity')


def read_phase_points(paths, reference):
    points = []
    for path in paths:
        frames = read(path, index=':', format='extxyz')
        if not frames:
            raise ValueError(f'{path}: no phase points supplied')
        for index, frame in enumerate(frames):
            validate_frame(frame, reference, f'{path}:{index}')
            points.append((f'{path.name}:{index}', frame))
    return points


def read_kubo(path, count):
    """Read one externally supplied Kubo insertion vector per phase point.

    The ``seed`` column must match ``--seed`` plus the zero-based phase-point
    index exactly. Each vector is the *normalized* Kubo initial operator in the
    same extensive eV angstrom/ps units as the current, with no extra
    reweighting: the written product is ``J(t) . A(0)``.
    """
    if path is None:
        return None
    with path.open() as stream:
        rows = csv.reader(stream)
        header = next(rows, None)
        if header != ['seed', 'Ax_eVA_ps', 'Ay_eVA_ps', 'Az_eVA_ps']:
            raise ValueError('invalid Kubo CSV header; expected '
                             'seed,Ax_eVA_ps,Ay_eVA_ps,Az_eVA_ps')
        operators = {}
        for row in rows:
            if len(row) != 4:
                raise ValueError('invalid Kubo CSV row')
            seed = int(row[0])
            vector = np.array([float(value) for value in row[1:]])
            if seed in operators or not np.isfinite(vector).all():
                raise ValueError(f'{path}: duplicate seed {seed} or nonfinite Kubo operator')
            operators[seed] = vector
    if len(operators) != count:
        raise ValueError(f'{path}: Kubo operator count {len(operators)} '
                         f'must equal the phase-point count {count}')
    return operators


def fixed_origin_commands(time_step_fs, steps, interval):
    return (
        'potential potential.txt\nensemble nve\ntime_step 0\ncompute 0 1 1 jp jk\n'
        'dump_xyz 1 origin.xyz precision double mass velocity potential virial force\nrun 1\n'
        f'ensemble nve\ntime_step {time_step_fs}\ncompute 0 {interval} 1 jp jk\n'
        f'dump_xyz {interval} trajectory.xyz precision double mass velocity\nrun {steps}\n')


def atomic_currents(origin):
    velocity = origin.arrays['vel']
    velocity_ps = velocity * 1000
    return np.array([
        gpumd_kinetic_current(velocity, origin.arrays['mass'], GPUMD_TIME_FS),
        origin.arrays['energy_atom'] @ velocity_ps,
        np.einsum('nij,nj->i', origin.arrays['virial'].reshape(-1, 3, 3), velocity_ps)])


def read_native_current(directory, count):
    data = np.loadtxt(directory / 'compute.out', ndmin=2)
    if data.shape != (count, 6) or not np.isfinite(data).all():
        raise ValueError(f'{directory}: expected {count} finite jp/jk rows')
    return (data[:, :3] + data[:, 3:]) / GPUMD_TIME_PS


def write_phase_point(path, point, masses):
    lattice = ' '.join(format(value, '.17g') for value in point.cell.array.ravel())
    pbc = ' '.join('T' if periodic else 'F' for periodic in point.pbc)
    with path.open('w') as stream:
        stream.write(f'{len(point)}\nLattice="{lattice}" pbc="{pbc}" '
                     'Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3:group:I:1\n')
        for symbol, position, mass, velocity in zip(
                point.get_chemical_symbols(), point.positions, masses, point.arrays['vel']):
            fields = ' '.join(format(value, '.17g') for value in (*position, mass, *velocity))
            stream.write(f'{symbol} {fields} 0\n')


def run_origin(args, phase_point, masses, directory, seed):
    directory.mkdir()
    shutil.copyfile(args.potential, directory / 'potential.txt')
    write_phase_point(directory / 'model.xyz', phase_point, masses)
    run_gpumd(args.gpumd, directory, fixed_origin_commands(args.time_step, args.steps, args.interval))
    count = 1 + args.steps // args.interval
    native = read_native_current(directory, count)
    origin = read(directory / 'origin.xyz', format='extxyz')
    if not np.allclose(origin.arrays['vel'], phase_point.arrays['vel'], rtol=0, atol=1e-12):
        raise ValueError(f'{directory}: input velocity changed before propagation')
    components = atomic_currents(origin)
    native_t0 = components.sum(axis=0)
    # compute.out prints %15.6e, so the t=0 cross-check is limited to ~1e-7 relative.
    if np.any(np.abs(native[0] - native_t0) > 1e-6*np.abs(native_t0) + 2e-8):
        raise ValueError(f'{directory}: native t=0 current differs from the atomic origin dump')
    native[0] = native_t0
    trajectory = read(directory / 'trajectory.xyz', index=':', format='extxyz')
    if len(trajectory) != count - 1:
        raise ValueError(f'{directory}: expected {count - 1} trajectory frames')
    times = np.arange(count) * args.time_step * args.interval * 1e-3
    kinetic = [components[0]]
    for frame in trajectory:
        if (not np.array_equal(frame.numbers, phase_point.numbers)
                or not np.allclose(frame.cell, phase_point.cell, rtol=0, atol=1e-10)
                or not np.isfinite(frame.arrays['vel']).all()):
            raise ValueError(f'{directory}: inconsistent trajectory frame')
        kinetic.append(gpumd_kinetic_current(frame.arrays['vel'], masses, GPUMD_TIME_FS))
    kinetic = np.array(kinetic)
    metadata = (f'# seed={seed} method={args.method} temperature_K={args.temperature:.17g} '
                f'volume_A3={origin.get_volume():.17g} time_step_fs={args.time_step:.17g} '
                f'interval={args.interval} steps={args.steps}\n')
    np.savetxt(directory / 'kinetic_current.csv', np.c_[times, kinetic], delimiter=',', comments='',
               header=metadata + CURRENT_COLUMNS)
    np.savetxt(directory / 'total_current.csv', np.c_[times, native], delimiter=',', comments='',
               header=metadata + CURRENT_COLUMNS)
    np.savetxt(directory / 'bare_kinetic_product.csv', np.c_[times, kinetic * kinetic[0]],
               delimiter=',', comments='', header=metadata + PRODUCT_COLUMNS)
    np.savetxt(directory / 'bare_total_product.csv', np.c_[times, native * native[0]],
               delimiter=',', comments='', header=metadata + PRODUCT_COLUMNS)
    if args.kubo is not None:
        np.savetxt(directory / 'kubo_product.csv',
                   np.c_[times, native * args.kubo[seed], kinetic * args.kubo[seed]],
                   delimiter=',', comments='', header=metadata + KUBO_COLUMNS)
    return native, kinetic, origin.get_volume()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('gpumd', 'potential', 'model', 'work'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--phase-points', type=Path, nargs='+', required=True)
    parser.add_argument('--kubo', type=Path,
                        help='external initial vectors: seed,Ax_eVA_ps,Ay_eVA_ps,Az_eVA_ps')
    parser.add_argument('--method', required=True, help='closure label recorded with every origin')
    parser.add_argument('--seed', type=int, default=0, help='recorded label; propagation is deterministic')
    parser.add_argument('--temperature', type=float, required=True)
    parser.add_argument('--time-step', type=float, required=True, help='NVE step in fs')
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--interval', type=int, required=True)
    args = parser.parse_args()
    args.gpumd = args.gpumd.resolve()
    if args.method not in CLOSURE_METHODS:
        parser.error(f'unknown --method {args.method!r}; expected one of {", ".join(CLOSURE_METHODS)}')
    if (args.seed < 0 or not np.isfinite(args.time_step) or args.time_step <= 0
            or not np.isfinite(args.temperature) or args.temperature <= 0
            or min(args.interval, args.steps) < 1 or args.steps % args.interval):
        parser.error('expected nonnegative seed, positive temperature/time step, and '
                     'steps being a positive multiple of interval')
    try:
        reference = read(args.model, format='extxyz')
        points = read_phase_points(args.phase_points, reference)
        masses = reference.arrays.get('mass', reference.get_masses())
        if masses.shape != (len(reference),) or not np.isfinite(masses).all() or np.any(masses <= 0):
            raise ValueError('expected one positive mass per atom')
        args.kubo = read_kubo(args.kubo, len(points))
        if args.kubo is not None and set(args.kubo) != {args.seed + index for index in range(len(points))}:
            raise ValueError('Kubo seeds must match the phase-point seeds exactly')
        args.work.mkdir(parents=True, exist_ok=False)
        with (args.work / 'origins.csv').open('x') as stream:
            writer = csv.writer(stream)
            writer.writerow(ORIGIN_COLUMNS)
            for index, (source, point) in enumerate(points):
                directory = args.work / f'origin-{index:06d}'
                _, _, volume = run_origin(args, point, masses, directory, args.seed + index)
                writer.writerow((args.seed + index, args.method, source, volume, args.temperature,
                                 args.time_step, args.steps, args.interval))
        print(f'{len(points)} fixed origins in {args.work}; '
              f'{"Kubo products written" if args.kubo is not None else "no Kubo operator supplied"}')
    except (ValueError, OSError, AssertionError, np.linalg.LinAlgError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
