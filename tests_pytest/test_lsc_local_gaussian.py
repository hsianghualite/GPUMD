import csv
import shutil
import subprocess

import numpy as np
import pytest
from ase.io import read
from scipy.integrate import quad_vec
from scipy.linalg import null_space

from conftest import MODELS_DIR


MASSES = np.array([12.011, 13.0])
POSITIONS = np.array([[23.8, 10.0, 10.0], [1.04, 10.0, 10.0]])


def run_case(directory, executable, commands, *, model=None, potential=None):
    directory.mkdir()
    (directory / 'model.xyz').write_text(model or (
        '2\nLattice="24 0 0 0 24 0 0 0 24" Properties=species:S:1:pos:R:3:mass:R:1 pbc="T T T"\n'
        'C 23.8 10 10 12.011\nC 1.04 10 10 13\n'))
    if potential is None:
        shutil.copyfile(MODELS_DIR / 'nep_C.txt', directory / 'potential.txt')
    else:
        (directory / 'potential.txt').write_text(potential)
    (directory / 'run.in').write_text('potential potential.txt\n' + commands)
    return subprocess.run([executable], cwd=directory, capture_output=True, text=True, timeout=90)


def verify(result):
    assert result.returncode == 0, result.stdout + result.stderr


def read_current(path, seed):
    with path.open() as stream:
        row, = csv.DictReader(stream)
    assert row['seed'] == str(seed)
    return np.array([float(row[f'A{axis}_eVA_ps']) for axis in 'xyz'])


@pytest.mark.parametrize('scheme', ['lga', 'lha'])
def test_native_local_sampling_paired_current_and_nve(tmp_path, gpumd_command, scheme):
    directory = tmp_path / scheme
    trajectory = 'dump_xyz 1 trajectory.xyz precision double velocity\nrun 8\n'
    verify(run_case(directory, gpumd_command,
                    'compute_hessian analytic\ntime_step 0.1\n'
                    f'ensemble lsc_ivr 300 sampling {scheme} seed 37\n' + trajectory))
    initial = (directory / 'qct_initial.xyz').read_text()
    frame = read(directory / 'qct_initial.xyz')
    velocity = frame.arrays.get('vel', frame.arrays.get('momenta'))
    assert velocity is not None
    np.testing.assert_array_equal(frame.positions, POSITIONS)
    np.testing.assert_allclose(MASSES @ velocity, 0, atol=1e-15, rtol=0)
    assert np.linalg.norm(velocity) > 0
    assert f'# sampling {scheme}' in (directory / 'qct_initial.out').read_text()
    summary = np.genfromtxt(directory / 'qct_initial_summary.csv', delimiter=',', names=True)
    assert summary['seed'] == 37 and summary['log_wigner_weight'] == 0

    roots = np.sqrt(np.tile(MASSES, 3))
    basis = null_space(np.kron(np.eye(3), np.sqrt(MASSES)[None, :]))
    matrix = np.loadtxt(directory / 'hessian.out') / np.outer(roots, roots)
    eigenvalues, modes = np.linalg.eigh(basis.T @ matrix @ basis)
    modes = basis @ modes
    assert eigenvalues.min() < 0 < eigenvalues.max()
    half = 0.5 * 0.06465412 * np.sqrt(abs(eigenvalues)) / (8.617343e-5 * 300)
    imag_factor = np.tanh(half) / half if scheme == 'lga' else half / np.tan(half)
    factors = np.where(eigenvalues < 0, imag_factor, half / np.tanh(half))
    paired = (modes @ ((modes.T @ (roots * velocity.T.ravel())) / factors) / roots).reshape(3, 2).T

    origin = tmp_path / 'origin'
    verify(run_case(origin, gpumd_command, 'ensemble nve\ntime_step 0\n'
                    'dump_xyz 1 origin.xyz precision double potential virial\nrun 1\n', model=initial))
    atomic = read(origin / 'origin.xyz')
    virial = atomic.arrays['virial'].reshape(2, 3, 3)
    reference = 1000 * (atomic.arrays['energy_atom'] @ paired
                        + np.einsum('nij,nj->i', virial, paired))
    actual = read_current(directory / 'linear_kubo.csv', 37)
    np.testing.assert_allclose(actual, reference, atol=2e-5, rtol=2e-6)
    assert not (directory / 'kinetic_kubo.csv').exists()
    assert not (directory / 'kubo.csv').exists()

    replay = tmp_path / 'nve'
    verify(run_case(replay, gpumd_command, 'ensemble nve\ntime_step 0.1\n' + trajectory, model=initial))

    def coordinates_and_velocities(path):
        rows = [line.split()[1:] for line in path.read_text().splitlines() if line.startswith('C ')]
        return np.asarray(rows, dtype=float)

    expected = coordinates_and_velocities(replay / 'trajectory.xyz')
    assert expected.shape == (16, 6)
    np.testing.assert_allclose(coordinates_and_velocities(directory / 'trajectory.xyz'),
                               expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize(('scheme', 'temperature'), [('lga', 5), ('lha', 300)])
def test_native_cubic_kubo_current(tmp_path, gpumd_command, scheme, temperature):
    model = ('2\nLattice="24 0 0 0 24 0 0 0 24" Properties=species:S:1:pos:R:3:mass:R:1 pbc="T T T"\n'
             'C 10 10 10 12.011\nC 10.4 10.6 11.2 13\n')
    directory, control = tmp_path / 'cubic', tmp_path / 'linear'
    setup = (f'compute_hessian analytic\ntime_step 0.1\n'
             f'ensemble lsc_ivr {temperature} sampling {scheme} seed 37 kubo_mode ')
    trajectory = '\ndump_xyz 1 trajectory.xyz precision double velocity\nrun 4\n'
    verify(run_case(directory, gpumd_command, setup + 'kinetic-cubic' + trajectory, model=model))
    verify(run_case(control, gpumd_command, setup + 'linear' + trajectory, model=model))
    for filename in ('qct_initial.xyz', 'trajectory.xyz', 'linear_kubo.csv'):
        assert (directory / filename).read_text() == (control / filename).read_text()

    origin = tmp_path / 'origin'
    verify(run_case(origin, gpumd_command, 'ensemble nve\ntime_step 0\n'
                    'dump_xyz 1 origin.xyz precision double force\nrun 1\n', model=model))
    force = read(origin / 'origin.xyz').get_forces()
    assert np.linalg.norm(force) > 0.1
    frame = read(directory / 'qct_initial.xyz')
    velocity = frame.arrays.get('vel', frame.arrays.get('momenta'))
    roots = np.sqrt(np.tile(MASSES, 3))
    basis = null_space(np.kron(np.eye(3), np.sqrt(MASSES)[None, :]))
    matrix = np.loadtxt(directory / 'hessian.out') / np.outer(roots, roots)
    eigenvalues, eigenvectors = np.linalg.eigh(basis.T @ matrix @ basis)
    assert np.all(eigenvalues > 0)
    modes = basis @ eigenvectors
    half = 0.06465412 * np.sqrt(eigenvalues) / (2 * 8.617343e-5 * temperature)
    momentum = modes.T @ (roots * velocity.T.ravel()) * 10.18051
    displacement = (modes.T @ (-force.T.ravel() / roots)) / np.sqrt(eigenvalues)
    modal_variance = 8.617343e-5 * temperature * half * np.tanh(half)
    atom_modes = modes.reshape(3, 2, -1).transpose(1, 0, 2)
    cov = (atom_modes * modal_variance) @ atom_modes.transpose(0, 2, 1)

    def integrand(fraction):
        centered = (2 * fraction - 1) * half
        shifted = (momentum * np.cosh(centered) + 1j * displacement * np.sinh(centered)) / np.cosh(half)
        mean = atom_modes @ shifted
        cubic = (np.sum(mean**2, axis=1) + np.trace(cov, axis1=1, axis2=2))[:, None] * mean
        cubic += 2 * (cov @ mean[..., None])[..., 0]
        return 1000 * np.sum(cubic.real / (2 * np.sqrt(MASSES[:, None]) * 10.18051), axis=0)

    expected, error = quad_vec(integrand, 0, 1, epsabs=1e-10)
    assert error < 1e-8
    kinetic = read_current(directory / 'kinetic_kubo.csv', 37)
    np.testing.assert_allclose(kinetic, expected, rtol=1e-6, atol=2e-8)
    np.testing.assert_allclose(read_current(directory / 'kubo.csv', 37),
                               read_current(directory / 'linear_kubo.csv', 37) + kinetic,
                               rtol=1e-14, atol=1e-14)


def test_native_cubic_kubo_rejects_negative_curvature(tmp_path, gpumd_command):
    directory = tmp_path / 'imaginary'
    result = run_case(directory, gpumd_command, 'time_step 0.1\n'
                      'ensemble lsc_ivr 300 sampling lga kubo_mode kinetic-cubic\nrun 1\n')
    assert result.returncode != 0
    assert 'Kinetic-cubic Kubo insertion requires nonnegative internal curvature' in (
        result.stdout + result.stderr)
    for filename in ('linear_kubo.csv', 'kinetic_kubo.csv', 'kubo.csv'):
        assert not (directory / filename).exists()


def test_lha_rejects_imaginary_branch_pole(tmp_path, gpumd_command):
    commands = 'time_step 0.1\nensemble lsc_ivr 100 sampling {} seed 37\nrun 1\n'
    result = run_case(tmp_path / 'lha', gpumd_command, commands.format('lha'))
    assert result.returncode != 0
    assert 'beta*hbar*abs(omega) < pi' in result.stdout + result.stderr
    verify(run_case(tmp_path / 'lga', gpumd_command, commands.format('lga')))


def test_lga_rejects_non_nep(tmp_path, gpumd_command):
    result = run_case(tmp_path / 'lj', gpumd_command,
                      'time_step 0.1\nensemble lsc_ivr 300 sampling lga\nrun 1\n',
                      potential='lj 1 C\n0.1 1.2 3.0\n')
    assert result.returncode != 0
    assert 'one ordinary single-GPU NEP' in result.stdout + result.stderr
