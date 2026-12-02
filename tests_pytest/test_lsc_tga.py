import shutil
import subprocess

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.integrate import solve_ivp

from conftest import MODELS_DIR


def test_tga_quartic_packet_prototype():
    beta = 1.2
    origins, quadrature = np.polynomial.legendre.leggauss(60)
    origins *= 6
    nodes, weights = hermgauss(24)

    def rhs(tau, state):
        width, centre, _ = state.reshape(3, -1)
        curvature = 0.64 + 1.44 * centre**2
        return np.concatenate([1 - curvature * width**2,
                               -width * (0.64 * centre + 0.48 * centre**3),
                               -0.64 * centre**2 - 0.24 * centre**4 - curvature * width])

    initial = np.stack([origins * 0, origins, origins * 0])
    solution = solve_ivp(rhs, (0, beta / 2), initial.ravel(), method='DOP853',
                         rtol=1e-10, atol=1e-12)
    assert solution.success
    width, centre, amplitude = solution.y[:, -1].reshape(initial.shape)
    packet_weights = quadrature * np.exp(amplitude) / np.sqrt(width)
    measure = (packet_weights / packet_weights.sum())[:, None, None] * np.outer(weights, weights) / np.pi
    width = width[:, None, None]
    position = centre[:, None, None] + np.sqrt(width) * nodes[None, :, None]
    momentum = nodes / np.sqrt(width)
    force = lambda coord: -0.64 * coord - 0.48 * coord**3
    stiffness = 0.64 + 1.44 * position**2
    precision = 2 * width
    insertion = precision * momentum / (2 * beta) * (
        (1 - precision**2 * stiffness / 6) * momentum**2 +
        (3 * precision * stiffness - (precision * force(position))**2) / 4)
    correlation = lambda mom: np.sum(measure * insertion * mom**3 / 2)
    values = [correlation(momentum), -np.sum(measure * insertion * 1.5 *
              (2 * momentum * force(position)**2 - stiffness * momentum**3))]
    timestep = 1 / 512
    for _ in range(2):
        for step in range(256):
            momentum = momentum + timestep / 2 * force(position)
            position = position + timestep * momentum
            momentum += timestep / 2 * force(position)
        values.append(correlation(momentum))
    np.testing.assert_allclose(values, [2.55796345, 10.81325483, 1.72054786, 0.35924471],
                               rtol=0, atol=3e-5)


def test_tga_native_active_atom(tmp_path, gpumd_command):
    (tmp_path / 'model.xyz').write_text('2\nLattice="24 0 0 0 24 0 0 0 24" '
        'Properties=species:S:1:pos:R:3 pbc="T T T"\nC 10 10 10\nC 11.24 10 10\n')
    shutil.copyfile(MODELS_DIR / 'nep_C.txt', tmp_path / 'potential.txt')
    (tmp_path / 'run.in').write_text('potential potential.txt\ntime_step 0.1\n'
        'ensemble lsc_ivr 300 sampling tga active_atoms 0 active_axes x tga_mh_steps 2 seed 5\n'
        'dump_xyz 1 trajectory.xyz precision double velocity\nrun 8\nensemble nve\nrun 1\n')
    run = subprocess.run([gpumd_command], cwd=tmp_path, capture_output=True, text=True, timeout=180)
    assert run.returncode == 0, run.stdout + run.stderr
    packet = dict(line.split(maxsplit=1) for line in (tmp_path/'lsc_tga_packet.out').read_text().splitlines()[1:])
    assert int(packet['dimension']) == 1
    basis = np.fromstring(packet['basis'], sep=' ')
    np.testing.assert_array_equal(basis, np.eye(1, 6)[0])
    assert float(packet['width']) > 0
    assert np.isfinite(float(packet['log_norm']))
    summary = np.genfromtxt(tmp_path/'qct_initial_summary.csv', delimiter=',', names=True)
    assert summary['seed'] == 5 and summary['log_wigner_weight'] == 0
    first = (tmp_path / 'qct_initial.xyz').read_text()
    replay = tmp_path / 'nve'
    replay.mkdir()
    (replay / 'model.xyz').write_text(first)
    (replay / 'run.in').write_text('potential ../potential.txt\ntime_step 0.1\nensemble nve\n'
                                  'dump_xyz 1 trajectory.xyz precision double velocity\nrun 8\n')
    nve = subprocess.run([gpumd_command], cwd=replay, capture_output=True, text=True, timeout=60)
    assert nve.returncode == 0, nve.stdout + nve.stderr
    def phase_points(directory):
        rows = [line.split()[1:] for line in (directory / 'trajectory.xyz').read_text().splitlines()
                if line.startswith('C ')]
        return np.asarray(rows, dtype=float).reshape(8, 2, 6)
    np.testing.assert_allclose(phase_points(tmp_path), phase_points(replay), rtol=0, atol=1e-12)
    (tmp_path / 'trajectory.xyz').unlink()
    repeat = subprocess.run([gpumd_command], cwd=tmp_path, capture_output=True, text=True, timeout=180)
    assert repeat.returncode == 0, repeat.stdout + repeat.stderr
    assert (tmp_path / 'qct_initial.xyz').read_text() == first


def test_tga_requires_analytic_nep(tmp_path, gpumd_command):
    (tmp_path / 'model.xyz').write_text('2\nLattice="24 0 0 0 24 0 0 0 24" '
        'Properties=species:S:1:pos:R:3 pbc="T T T"\nC 10 10 10\nC 11.24 10 10\n')
    (tmp_path / 'potential.txt').write_text('lj 1 C\n0.1 1.2 3.0\n')
    (tmp_path / 'run.in').write_text('potential potential.txt\ntime_step 0.1\n'
                                    'ensemble lsc_ivr 300 sampling tga\nrun 1\n')
    run = subprocess.run([gpumd_command], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert run.returncode != 0
    assert 'single-GPU NEP energy model' in run.stdout + run.stderr
