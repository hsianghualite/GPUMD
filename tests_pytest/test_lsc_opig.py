import re
import shutil
import subprocess

import numpy as np
import pytest

from conftest import MODELS_DIR


def run_gpumd(command, directory, commands, timeout=120):
    (directory / 'run.in').write_text('potential potential.txt\ntime_step 0.1\n' + commands)
    return subprocess.run([command], cwd=directory, capture_output=True, text=True, timeout=timeout)


def setup_carbon(directory, coordinates):
    (directory / 'model.xyz').write_text(
        '2\nLattice="24 0 0 0 24 0 0 0 24" '
        'Properties=species:S:1:pos:R:3 pbc="T T T"\n' + coordinates)
    shutil.copyfile(MODELS_DIR / 'nep_C.txt', directory / 'potential.txt')


def read_bridge(directory):
    lines = (directory / 'lsc_opig_bridge.out').read_text().splitlines()
    assert lines[0] == '# LSC_OPIG_BRIDGE v1'
    return dict(line.split(maxsplit=1) for line in lines[1:])


def test_opig_free_particle_precision(tmp_path, gpumd_command):
    setup_carbon(tmp_path, 'C 2 2 2\nC 12 12 12\n')
    run = run_gpumd(gpumd_command, tmp_path,
                    'ensemble lsc_ivr 300 sampling opig active_atoms 0 active_axes xy seed 15 '
                    'opig_slices 4 opig_equilibration 128 opig_samples 2048 opig_blocks 16\nrun 1\n')
    assert run.returncode == 0, run.stdout + run.stderr
    bridge = read_bridge(tmp_path)
    precision = np.fromstring(bridge['precision'], sep=' ').reshape(2, 2)
    error = np.fromstring(bridge['precision_se'], sep=' ').reshape(2, 2)
    beta = 1 / (8.617343e-5 * 300)
    np.testing.assert_allclose(precision, np.eye(2) * beta, rtol=0, atol=0.18 * beta)
    assert np.all(np.abs(precision - np.eye(2) * beta) < 5 * error)
    assert bridge['indices'] == '0 2'
    assert bridge['endpoint_accepts'] == bridge['interior_accepts'] == '2048'
    assert bridge['global_accepts'] == bridge['global_attempts'] == '128'


def test_opig_periodic_interaction_and_nve(tmp_path, gpumd_command):
    setup_carbon(tmp_path, 'C 23.8 10 10\nC 1.04 10 10\n')
    steps = 'dump_xyz 1 trajectory.xyz precision double velocity\nrun 8\n'
    run = run_gpumd(gpumd_command, tmp_path,
                    'ensemble lsc_ivr 300 sampling opig active_atoms 0 active_axes x seed 5 '
                    'opig_slices 4 opig_equilibration 128 opig_samples 512\n' + steps)
    assert run.returncode == 0, run.stdout + run.stderr
    bridge = read_bridge(tmp_path)
    assert 0 < int(bridge['endpoint_accepts']) < 512
    beta = 1 / (8.617343e-5 * 300)
    assert 0 < float(bridge['precision']) < 0.8 * beta
    phase_point = tmp_path / 'qct_initial.xyz'
    atoms = np.array([line.split()[1:] for line in phase_point.read_text().splitlines()[2:]], float)
    np.testing.assert_allclose(atoms[:, :3], [[23.8, 10, 10], [1.04, 10, 10]], rtol=0, atol=1e-14)
    np.testing.assert_array_equal(atoms[:, 5:], 0)
    np.testing.assert_array_equal(atoms[1, 4:], 0)
    assert atoms[0, 4] != 0
    assert '# sampling opig' in (tmp_path / 'qct_initial.out').read_text().splitlines()

    replay = tmp_path / 'nve'
    replay.mkdir()
    shutil.copyfile(phase_point, replay / 'model.xyz')
    shutil.copyfile(tmp_path / 'potential.txt', replay / 'potential.txt')
    run = run_gpumd(gpumd_command, replay, 'ensemble nve\n' + steps)
    assert run.returncode == 0, run.stdout + run.stderr

    def trajectory(directory):
        lines = (directory / 'trajectory.xyz').read_text().splitlines()
        return np.array([line.split()[1:] for line in lines if line.startswith('C ')], float)

    assert trajectory(replay).shape == (16, 6)
    np.testing.assert_allclose(trajectory(tmp_path), trajectory(replay), rtol=0, atol=1e-12)


@pytest.mark.parametrize('options, error', [
    ('active_atoms 0,1', 'at most three active coordinates'),
    ('active_atoms 0 opig_blocks 1', 'Invalid OPIG slices'),
    ('active_atoms 0 replicas 2', 'Unsupported sampling opig option'),
    ('active_atoms 0 active_axes x', 'one ordinary single-GPU NEP energy model'),
])
def test_opig_rejects_unsupported_input(tmp_path, gpumd_command, options, error):
    setup_carbon(tmp_path, 'C 2 2 2\nC 12 12 12\n')
    if 'single-GPU' in error:
        (tmp_path / 'potential.txt').write_text('lj 1 C\n0.1 1.2 3.0\n')
    run = run_gpumd(gpumd_command, tmp_path, f'ensemble lsc_ivr 300 sampling opig {options}\nrun 1\n')
    assert run.returncode != 0
    assert error in run.stdout + run.stderr


HBAR = 6.465412e-2
K_B = 8.617343e-5
WALKER_OPTIONS = ('opig_slices 4 opig_equilibration 40 opig_samples 60 opig_blocks 1 '
                   'opig_kernel pcn opig_walkers 64 opig_thin 1 opig_step_size 1.0 '
                   'opig_max_cp_rel_se 0.06')


def read_full(directory):
    lines = (directory / 'lsc_opig_full.out').read_text().splitlines()
    assert lines[0] == '# LSC_OPIG_FULL v1'
    return dict(line.split(maxsplit=1) for line in lines[1:])


def test_opig_walkers_free_particle_matches_classical_moments(tmp_path, gpumd_command):
    setup_carbon(tmp_path, 'C 2 2 2\nC 12 12 12\n')
    run = run_gpumd(gpumd_command, tmp_path,
                    'ensemble lsc_ivr 300 sampling opig active_atoms 0 active_axes xyz seed 15 '
                    + WALKER_OPTIONS + '\nrun 1\n')
    assert run.returncode == 0, run.stdout + run.stderr
    full = read_full(tmp_path)
    beta = 1 / (K_B * 300)
    mass = 12.011
    sigma = np.fromstring(full['sigma'], sep=' ').reshape(3, 3)
    sigma_se = np.fromstring(full['sigma_se'], sep=' ').reshape(3, 3)
    precision = np.fromstring(full['precision'], sep=' ').reshape(3, 3)
    precision_se = np.fromstring(full['precision_se'], sep=' ').reshape(3, 3)
    assert np.max(np.abs(np.diag(sigma) - beta * HBAR**2 / mass) / np.diag(sigma_se)) < 4.0
    assert np.max(np.abs(np.diag(precision) - mass / beta) / np.diag(precision_se)) < 4.0
    off_diagonal = ~np.eye(3, dtype=bool)
    assert np.max(np.abs(sigma[off_diagonal]) / sigma_se[off_diagonal]) < 4.0
    assert np.max(np.abs(precision[off_diagonal]) / precision_se[off_diagonal]) < 4.0
    assert float(full['rank']) == 3 and float(full['cp_rel_se']) <= 0.06
    assert float(full['split_rhat']) <= 1.10 and float(full['init_group_ratio']) <= 3.5
    momentum = np.fromstring(full['momentum'], sep=' ')
    phase_point = tmp_path / 'qct_initial.xyz'
    atoms = np.array([line.split()[1:] for line in phase_point.read_text().splitlines()[2:]], float)
    np.testing.assert_allclose(
        atoms[0, 4:7], momentum / (np.sqrt(mass) * 1.018051e+1), rtol=0, atol=1e-13)
    np.testing.assert_array_equal(atoms[1, 4:7], 0)


def test_opig_walkers_hmc_free_particle_matches_classical_moments(tmp_path, gpumd_command):
    setup_carbon(tmp_path, 'C 2 2 2\nC 12 12 12\n')
    run = run_gpumd(gpumd_command, tmp_path,
                    'ensemble lsc_ivr 300 sampling opig active_atoms 0 active_axes xyz seed 15 '
                    + WALKER_OPTIONS.replace('opig_kernel pcn', 'opig_kernel hmc')
                    .replace('opig_step_size 1.0', 'opig_step_size 0.25') + ' opig_leapfrog 4'
                    + '\nrun 1\n',
                    timeout=900)
    assert run.returncode == 0, run.stdout + run.stderr
    full = read_full(tmp_path)
    beta = 1 / (K_B * 300)
    mass = 12.011
    sigma = np.fromstring(full['sigma'], sep=' ').reshape(3, 3)
    sigma_se = np.fromstring(full['sigma_se'], sep=' ').reshape(3, 3)
    precision = np.fromstring(full['precision'], sep=' ').reshape(3, 3)
    precision_se = np.fromstring(full['precision_se'], sep=' ').reshape(3, 3)
    assert np.max(np.abs(np.diag(sigma) - beta * HBAR**2 / mass) / np.diag(sigma_se)) < 4.0
    assert np.max(np.abs(np.diag(precision) - mass / beta) / np.diag(precision_se)) < 4.0
    off_diagonal = ~np.eye(3, dtype=bool)
    assert np.max(np.abs(sigma[off_diagonal]) / sigma_se[off_diagonal]) < 4.0
    assert np.max(np.abs(precision[off_diagonal]) / precision_se[off_diagonal]) < 4.0
    assert float(full['rank']) == 3 and float(full['cp_rel_se']) <= 0.06
    assert 0.5 < float(full['acceptance']) <= 1.0


def test_opig_walkers_hmc_and_pcn_agree_on_free_particle(tmp_path, gpumd_command):
    results = {}
    settings = {'pcn': 'opig_kernel pcn opig_step_size 1.0 opig_thin 1',
                'hmc': 'opig_kernel hmc opig_step_size 0.25 opig_thin 1'}
    for kernel, extra in settings.items():
        directory = tmp_path / kernel
        directory.mkdir()
        setup_carbon(directory, 'C 2 2 2\nC 12 12 12\n')
        run = run_gpumd(gpumd_command, directory,
                        'ensemble lsc_ivr 300 sampling opig active_atoms 0 active_axes xyz seed 15 '
                        + 'opig_slices 4 opig_equilibration 40 opig_samples 120 opig_blocks 1 '
                        'opig_walkers 128 opig_max_cp_rel_se 0.12 ' + extra + '\nrun 1\n',
                        timeout=1800)
        assert run.returncode == 0, run.stdout + run.stderr
        results[kernel] = read_full(directory)
    combined_sigma_se = np.hypot(
        np.fromstring(results['hmc']['sigma_se'], sep=' '),
        np.fromstring(results['pcn']['sigma_se'], sep=' '))
    combined_precision_se = np.hypot(
        np.fromstring(results['hmc']['precision_se'], sep=' '),
        np.fromstring(results['pcn']['precision_se'], sep=' '))
    sigma_z = (np.fromstring(results['hmc']['sigma'], sep=' ')
               - np.fromstring(results['pcn']['sigma'], sep=' ')) / combined_sigma_se
    precision_z = (np.fromstring(results['hmc']['precision'], sep=' ')
                   - np.fromstring(results['pcn']['precision'], sep=' ')) / combined_precision_se
    assert np.max(np.abs(sigma_z)) < 3.5
    assert np.max(np.abs(precision_z)) < 3.5


def test_opig_walkers_12d_free_particles_have_block_diagonal_moments(tmp_path, gpumd_command):
    (tmp_path / 'model.xyz').write_text(
        '4\nLattice="40 0 0 0 40 0 0 0 40" '
        'Properties=species:S:1:pos:R:3 pbc="T T T"\n'
        'C 4 4 4\nC 36 4 4\nC 4 36 4\nC 4 4 36\n')
    shutil.copyfile(MODELS_DIR / 'nep_C.txt', tmp_path / 'potential.txt')
    run = run_gpumd(gpumd_command, tmp_path,
                    'ensemble lsc_ivr 300 sampling opig active_atoms 0,1,2,3 '
                    'active_axes xyz seed 15 '
                    + WALKER_OPTIONS.replace('opig_max_cp_rel_se 0.06',
                                             'opig_max_cp_rel_se 0.12')
                    + '\nrun 1\n')
    assert run.returncode == 0, run.stdout + run.stderr
    full = read_full(tmp_path)
    beta = 1 / (K_B * 300)
    mass = 12.011
    sigma = np.fromstring(full['sigma'], sep=' ').reshape(12, 12)
    sigma_se = np.fromstring(full['sigma_se'], sep=' ').reshape(12, 12)
    precision = np.fromstring(full['precision'], sep=' ').reshape(12, 12)
    precision_se = np.fromstring(full['precision_se'], sep=' ').reshape(12, 12)
    assert float(full['rank']) == 12
    diagonal = np.eye(12, dtype=bool)
    sigma_z = (sigma[diagonal] - beta * HBAR**2 / mass) / sigma_se[diagonal]
    precision_z = (precision[diagonal] - mass / beta) / precision_se[diagonal]
    assert np.max(np.abs(sigma_z)) < 4.5
    assert np.max(np.abs(precision_z)) < 4.5
    # Every off-diagonal element, including the 3x3 cross-atom blocks, must be
    # consistent with zero within its own standard error.
    assert np.max(np.abs(sigma[~diagonal]) / sigma_se[~diagonal]) < 4.0
    assert np.max(np.abs(precision[~diagonal]) / precision_se[~diagonal]) < 4.0


def opig_periodic_endpoint_variance(
    potential, length, beta, slices, mass, n_grid, midpoint, hbar=HBAR, w_max=3):
    """Exact endpoint-difference variance of a 1D periodic path integral at fixed midpoint.

    ``potential`` holds the potential on the uniform grid ``n_grid`` over one period.
    Returns the exact periodic result, the result without image winding restricted to
    minimum-image separations, and the result without image winding over the unfolded
    separation range. The last one is the quantity an open-chain sampler targets.
    """
    tau = beta / slices
    prefactor = np.sqrt(mass / (2 * np.pi * tau * hbar**2))
    dx = length / n_grid
    positions = np.arange(n_grid) * dx
    exp_half_potential = np.exp(-0.5 * tau * potential)
    difference = positions[None, :] - positions[:, None]
    kernel = np.zeros_like(difference)
    for image in range(-w_max, w_max + 1):
        kernel += prefactor * np.exp(
            -0.5 * mass * ((difference + image * length) ** 2) / (tau * hbar**2))
    periodic = dx * (exp_half_potential[:, None] * kernel * exp_half_potential[None, :])
    rho_periodic = np.linalg.matrix_power(periodic, slices) / dx

    half = n_grid // 4
    offsets = np.arange(-half, half + 1)
    deltas = 2.0 * offsets * dx
    weights = np.ones_like(deltas)
    weights[0] = weights[-1] = 0.5
    rho_periodic_diagonal = np.array(
        [rho_periodic[(midpoint - k) % n_grid, (midpoint + k) % n_grid] for k in offsets])
    sigma_pbc = float(np.sum(weights * deltas**2 * rho_periodic_diagonal)
                      / np.sum(weights * rho_periodic_diagonal))

    sigma_free = hbar * np.sqrt(beta / mass)
    extent = max(half + 4, int(np.ceil(6.0 * sigma_free / dx)))
    shift = np.arange(-extent, extent + 1)
    extended = positions[midpoint] + shift * dx
    exp_half_extended = np.exp(-0.5 * tau * potential[(midpoint + shift) % n_grid])
    difference_extended = extended[None, :] - extended[:, None]
    kernel_unwrapped = prefactor * np.exp(
        -0.5 * mass * difference_extended**2 / (tau * hbar**2))
    unwrapped = dx * (exp_half_extended[:, None] * kernel_unwrapped * exp_half_extended[None, :])
    rho_unwrapped = np.linalg.matrix_power(unwrapped, slices) / dx
    rho_unwrapped_mic = np.array([rho_unwrapped[extent - k, extent + k] for k in offsets])
    sigma_w0_mic = float(np.sum(weights * deltas**2 * rho_unwrapped_mic)
                         / np.sum(weights * rho_unwrapped_mic))
    deltas_full = 2.0 * shift * dx
    weights_full = np.ones_like(deltas_full)
    weights_full[0] = weights_full[-1] = 0.5
    rho_unwrapped_full = np.array([rho_unwrapped[extent - k, extent + k] for k in shift])
    sigma_w0_full = float(np.sum(weights_full * deltas_full**2 * rho_unwrapped_full)
                          / np.sum(weights_full * rho_unwrapped_full))
    return sigma_pbc, sigma_w0_mic, sigma_w0_full


def test_opig_walkers_1d_periodic_winding_error(tmp_path, gpumd_command):
    length, n_grid, temperature, slices, mass = 3.0, 48, 6.0, 4, 12.011
    dx = length / n_grid
    midpoint = 2
    header = (f'2\nLattice="{length} 0 0 0 20 0 0 0 20" '
              'Properties=species:S:1:pos:R:3 pbc="T T T"\n')
    # The second atom sits farther than the NEP cutoff from the active atom and from all of
    # its images, so the sampled coordinate feels a flat periodic potential and the free
    # endpoint width is large enough for image winding to matter.
    scan = tmp_path / 'scan'
    scan.mkdir()
    shutil.copyfile(MODELS_DIR / 'nep_C.txt', scan / 'potential.txt')
    potential = np.empty(n_grid)
    for index in range(n_grid):
        (scan / 'model.xyz').write_text(
            header + f'C {index * dx} 10 10\nC 0.0 17.1 10\n')
        (scan / 'run.in').write_text('potential potential.txt\nminimize sd -1 1\n')
        single_point = subprocess.run(
            [gpumd_command], cwd=scan, capture_output=True, text=True, timeout=120)
        energy = re.search(r'step 0: total_potential = (\S+) eV', single_point.stdout)
        assert energy is not None, single_point.stdout
        potential[index] = float(energy.group(1))
    beta = 1 / (K_B * temperature)
    sigma_pbc, sigma_w0_mic, sigma_w0_full = opig_periodic_endpoint_variance(
        potential, length, beta, slices, mass, n_grid, midpoint)
    # A flat potential must reduce to the free-particle variance.
    np.testing.assert_allclose(sigma_w0_full, beta * HBAR**2 / mass, rtol=1e-10)

    (tmp_path / 'model.xyz').write_text(header + f'C {midpoint * dx} 10 10\nC 0.0 17.1 10\n')
    shutil.copyfile(MODELS_DIR / 'nep_C.txt', tmp_path / 'potential.txt')
    run = run_gpumd(gpumd_command, tmp_path,
                    f'ensemble lsc_ivr {temperature} sampling opig active_atoms 0 '
                    'active_axes x seed 15 opig_slices 4 opig_equilibration 40 opig_samples 60 '
                    'opig_blocks 1 opig_kernel pcn opig_walkers 64 opig_thin 1 '
                    'opig_step_size 1.0 opig_max_cp_rel_se 0.06\nrun 1\n')
    assert run.returncode == 0, run.stdout + run.stderr
    full = read_full(tmp_path)
    sigma = float(full['sigma'])
    sigma_se = float(full['sigma_se'])
    assert float(full['rank']) == 1
    assert float(full['harmonic_reference']) == 0
    # The open chain reproduces the unfolded result without image winding ...
    assert abs(sigma - sigma_w0_full) < 3 * sigma_se
    # ... and is inconsistent with the exact periodic result at this box size.
    assert abs(sigma - sigma_pbc) > 3 * sigma_se
    winding = (sigma_w0_mic - sigma_pbc) / sigma_pbc
    total = (sigma_w0_full - sigma_pbc) / sigma_pbc
    assert abs(winding + (sigma_w0_full - sigma_w0_mic) / sigma_pbc - total) < 1e-12
    assert 0.01 < abs(winding) < 0.5


def test_opig_walkers_odd_walker_count_keeps_group_gate_meaningful(tmp_path, gpumd_command):
    setup_carbon(tmp_path, 'C 2 2 2\nC 12 12 12\n')
    run = run_gpumd(gpumd_command, tmp_path,
                    'ensemble lsc_ivr 300 sampling opig active_atoms 0 active_axes xyz seed 15 '
                    + WALKER_OPTIONS.replace('opig_walkers 64', 'opig_walkers 65')
                    + '\nrun 1\n')
    assert run.returncode == 0, run.stdout + run.stderr
    full = read_full(tmp_path)
    assert float(full['rank']) == 3
    assert float(full['init_group_ratio']) <= 3.5


def test_opig_walkers_ridge_is_reported_and_bias_stays_small(tmp_path, gpumd_command):
    results = {}
    for ridge in ('0.0', '1e-6'):
        directory = tmp_path / ridge
        directory.mkdir()
        setup_carbon(directory, 'C 2 2 2\nC 12 12 12\n')
        run = run_gpumd(gpumd_command, directory,
                        'ensemble lsc_ivr 300 sampling opig active_atoms 0 active_axes xyz seed 15 '
                        + WALKER_OPTIONS + f' opig_ridge {ridge}\nrun 1\n')
        assert run.returncode == 0, run.stdout + run.stderr
        results[ridge] = read_full(directory)
    assert float(results['0.0']['ridge']) == 0.0
    np.testing.assert_allclose(float(results['1e-6']['ridge']), 1e-6, rtol=0, atol=1e-18)
    for ridge in ('0.0', '1e-6'):
        assert float(results[ridge]['cp_jk_bias_rel']) < 0.05
    # A positive ridge shrinks the diagonal of the precision slightly.
    unregularized = np.fromstring(results['0.0']['precision'], sep=' ').reshape(3, 3)
    regularized = np.fromstring(results['1e-6']['precision'], sep=' ').reshape(3, 3)
    assert np.all(np.diag(regularized) < np.diag(unregularized))
    assert np.all(np.diag(regularized) > np.diag(unregularized) * (1.0 - 1e-3))


@pytest.mark.parametrize('com, expected_total', [
    ('zero_momentum', 0.0),
    ('unconstrained_thermal', None),
])
def test_opig_walkers_center_of_mass_ensembles(tmp_path, gpumd_command, com, expected_total):
    setup_carbon(tmp_path, 'C 2 2 2\nC 12 12 12\n')
    run = run_gpumd(gpumd_command, tmp_path,
                    'ensemble lsc_ivr 300 sampling opig active_atoms 0,1 active_axes xyz seed 15 '
                    + WALKER_OPTIONS + f' opig_com {com}\nrun 1\n')
    assert run.returncode == 0, run.stdout + run.stderr
    full = read_full(tmp_path)
    beta = 1 / (K_B * 300)
    mass = 12.011
    precision = np.fromstring(full['precision'], sep=' ').reshape(6, 6)
    precision_se = np.fromstring(full['precision_se'], sep=' ').reshape(6, 6)
    momentum = np.fromstring(full['momentum'], sep=' ').reshape(2, 3)
    if com == 'zero_momentum':
        expected = np.zeros((6, 6))
        for axis in range(3):
            expected[axis, axis] = expected[axis + 3, axis + 3] = mass / (2 * beta)
            expected[axis, axis + 3] = expected[axis + 3, axis] = -mass / (2 * beta)
        np.testing.assert_allclose(momentum.sum(axis=0), 0, rtol=0, atol=1e-13)
        assert float(full['zero_momentum_residual']) < 1e-13
    else:
        expected = np.eye(6) * mass / beta
        assert np.max(np.abs(momentum.sum(axis=0))) > 0
    assert np.max(np.abs((precision - expected) / precision_se)) < 4.0
    assert float(full['rank']) == 3


@pytest.mark.parametrize('extra, error', [
    ('opig_blocks 2', 'Invalid OPIG full walker options'),
    ('opig_samples 8', 'Invalid OPIG full walker options'),
    ('opig_kernel pcn opig_step_size 1.5', 'OPIG full pCN step size'),
    ('opig_com bogus', 'Invalid OPIG center-of-mass ensemble'),
    ('opig_com zero_momentum', 'two or more active atoms'),
    ('opig_kernel bogus', 'Invalid OPIG kernel'),
    ('opig_kernel hmc opig_leapfrog 0', 'at least one leapfrog step'),
    ('opig_ridge -1e-4', 'ridge must be finite and non-negative'),
])
def test_opig_walkers_reject_invalid_options(tmp_path, gpumd_command, extra, error):
    setup_carbon(tmp_path, 'C 2 2 2\nC 12 12 12\n')
    overridden = {word for word in extra.split() if word.startswith('opig_')}
    words = WALKER_OPTIONS.split()
    kept = [word for index, word in enumerate(words)
            if not (word in overridden or index > 0 and words[index - 1] in overridden)]
    options = ' '.join(kept)
    run = run_gpumd(gpumd_command, tmp_path,
                    'ensemble lsc_ivr 300 sampling opig active_atoms 0 active_axes xyz seed 15 '
                    + options + ' ' + extra + '\nrun 1\n')
    assert run.returncode != 0
    assert error in run.stdout + run.stderr
