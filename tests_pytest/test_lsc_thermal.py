import importlib.util
import json
import shutil
import subprocess

import numpy as np
import pytest
from scipy.constants import Boltzmann, hbar
from scipy.linalg import hadamard
from scipy.signal import savgol_filter

from conftest import REPO_ROOT, MODELS_DIR, STRUCTURES_DIR


spec = importlib.util.spec_from_file_location(
    'lsc_thermal', REPO_ROOT / 'tools/Analysis_and_Processing/lsc_thermal.py')
thermal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(thermal)


def write_current(path, times, current, seed, log_weight=0):
    np.savetxt(path, np.column_stack((times, current)), delimiter=',', comments='',
               header=f'# seed={seed} temperature_K=300 volume_A3=800 log_weight={log_weight}\n'
                      + thermal.CURRENT_COLUMNS)


def test_independent_origins_and_kubo_weights(tmp_path):
    times = np.arange(5.)
    paths = [tmp_path / 'first', tmp_path / 'second']
    first = np.c_[1 + times, times, 0*times]
    second = np.c_[3 - times, times, 0*times]
    write_current(paths[0], times, first, 10)
    write_current(paths[1], times, second, 11, np.log(2))
    _, products, logs, _, _ = thermal.read_origins(paths, None)
    mean, effective = thermal.ensemble_mean(products, logs)
    unit = (1.602176634e-17)**2
    np.testing.assert_allclose(mean/unit, (first[:, 0] + 6*second[:, 0])/3)
    assert effective == pytest.approx(1.8)
    operators = tmp_path / 'kubo.csv'
    operators.write_text('seed,Ax_eVA_ps,Ay_eVA_ps,Az_eVA_ps\n11,0,3,0\n10,0,2,0\n')
    with pytest.raises(ValueError, match='reweighting'):
        thermal.read_origins(paths, operators)
    write_current(paths[1], times, second, 11)
    _, products, _, _, _ = thermal.read_origins(paths, operators)
    np.testing.assert_allclose(products/unit, [2*times, 3*times])
    with pytest.raises(ValueError, match='duplicate'):
        thermal.read_origins([paths[0], paths[0]], None)
    write_current(paths[1], times + 1, first, 11)
    with pytest.raises(ValueError, match='starting at zero'):
        thermal.read_origins(paths, None)


def test_mz_cli_known_exponential_memory(tmp_path):
    times = np.arange(301) * .01
    # K(t)=4 exp(-2t) implies c'' + 2c' + 4c = 0, c(0)=1, c'(0)=0.
    angle = np.sqrt(3)*times
    corr = np.exp(-times) * (np.cos(angle) + np.sin(angle)/np.sqrt(3))
    paths = [tmp_path / 'first', tmp_path / 'second']
    for seed, path in enumerate(paths):
        write_current(path, times, np.c_[(1+seed)*corr, times*0, times*0], seed)
    command = ['python3', str(spec.origin), *map(str, paths), '--wigner-proxy', '--plateau',
               '1.5', '3', '.4', '--windows', '1', '7', '--output', str(tmp_path/'out')]
    subprocess.run(command + ['--bootstrap', '24'], check=True)
    summary = json.loads((tmp_path/'out.json').read_text())
    expected = 2.5 * (1.602176634e-17)**2 * 1e-12 / (3*800e-30*1.380649e-23*300**2*2)
    assert summary['kappa_MZ_W_mK'] == pytest.approx(expected, rel=.012)
    assert summary['fits'][summary['selected_fit']]['kappa_W_mK'] == pytest.approx(expected, rel=.015)
    assert summary['primary_window'] == 1
    assert summary['windows']['1']['plateau']['reconstruction_rmse'] < .002
    assert summary['windows']['1']['smoothing_distortion'] == 0
    for method in ('MZ', 'fit'):
        result = summary['bootstrap_'+method]
        assert result['accepted'] == 24
        np.testing.assert_allclose(result['CI95_W_mK'], np.array([1, 4])*expected/2.5, rtol=.02, atol=0)
    curve = np.loadtxt(tmp_path/'out.csv', skiprows=1, delimiter=',')
    integral = (1 - np.exp(-3)*np.cos(angle[-1]) + np.exp(-3)*np.sin(angle[-1])/np.sqrt(3))/2
    assert curve[-1, 2] == pytest.approx(2*expected*integral, rel=1e-4)
    write_current(paths[1], times, np.c_[corr, times*0, times*0], 1, 30)
    assert subprocess.run(command).returncode == 1
    rejected = json.loads((tmp_path/'out.json').read_text())
    assert rejected['status'] == 'insufficient_effective_origins'
    assert rejected['kappa_MZ_W_mK'] is None
    for seed, path in enumerate(paths):
        write_current(path, times, np.c_[np.cos(times), times*0, times*0], seed)
    assert subprocess.run(command).returncode == 1
    assert json.loads((tmp_path/'out.json').read_text())['kappa_MZ_W_mK'] is None


def exact_exp_kernel(frequency, decay, dt, end):
    times = np.arange(round(end/dt)+1) * dt
    omega = np.sqrt(frequency**2 - .25 * decay**2)
    corr = np.exp(-.5*decay*times) * (np.cos(omega*times) + .5*decay/omega*np.sin(omega*times))
    return times, corr


@pytest.mark.parametrize('frequency,decay,dt,end,start', [
    (2., 2., .0025, 6., 1.5), (20., 4., .0025, 3., .8),
    (200., 20., .0025, 1., .3), (200., 20., .00125, 1., .3),
])
def test_midpoint_plateau(frequency, decay, dt, end, start):
    times, corr = exact_exp_kernel(frequency, decay, dt, end)
    _, _, _, block, diagnostic = thermal.invert(times, corr, 1, start, .15)
    assert block, diagnostic
    assert block['G_per_ps'] == pytest.approx(frequency**2/decay, rel=1e-3)
    assert block['reconstruction_rmse'] < 1e-4
    assert diagnostic['n_accepted'] + sum(diagnostic['rejection_counts'].values()) == diagnostic['n_candidates']


def test_midpoint_grid_convergence_and_inverse():
    errors = []
    for dt in (.0025, .00125, .000625):
        times, corr = exact_exp_kernel(200., 20., dt, 1.)
        middle = .5 * (times[:-1] + times[1:])
        exact = 2000 * (-np.expm1(-20*middle))
        interval = (.4 <= middle) & (middle <= .8)
        memory = thermal.midpoint_memory(corr, dt)
        errors.append(np.max(abs(memory[interval] - exact[interval]))/2000)
        np.testing.assert_allclose(thermal.reconstruct(memory, dt, len(memory)-1), corr, atol=1e-12)
    assert errors[0] < 1e-4
    assert errors[0]/errors[1] > 3.5
    assert errors[1]/errors[2] > 3
    assert errors[2] < 7e-6


def test_midpoint_rejects_slow_and_nondecaying_correlations():
    times, fast = exact_exp_kernel(200., 20., .0025, 1.)
    _, slow = exact_exp_kernel(20., .5, .0025, 1.)
    drifted = .85*fast + .15
    for corr in (slow, np.cos(30*times), .25 + .75*np.exp(-10*times), drifted):
        _, _, _, block, diagnostic = thermal.invert(times, corr, 1, .2, .15)
        assert block is None, diagnostic
    rng = np.random.default_rng(2026)
    for _ in range(30):
        noise = savgol_filter(rng.normal(0., .005, len(times)), 5, 2)
        _, _, _, block, diagnostic = thermal.invert(times, drifted+noise, 1, .2, .15, 9)
        assert block is None, diagnostic


def test_kubo_cli_harmonic_ring_current(tmp_path):
    """A degenerate harmonic mode pair has conserved traveling-wave current."""
    times = np.arange(101) * .0025
    current_unit = 1.602176634e-17
    for beta_hbar_omega in (6.4, .02):
        half = .5 * beta_hbar_omega
        variance = .5 / np.tanh(half)
        ratio = 1 / np.cosh(half)**2
        paths, operators = [], []
        for seed in range(16):
            coord_a, coord_b, mom_a, mom_b = np.sqrt(variance) * (
                2 * ((seed >> np.arange(4)) & 1) - 1)
            current = coord_a*mom_b - coord_b*mom_a
            path = tmp_path / f'{seed}.csv'
            write_current(path, times, np.c_[np.full_like(times, current), times*0, times*0], seed)
            paths.append(path)
            operators.append(f'{seed},{ratio*current:.17g},0,0\n')
        kubo_file = tmp_path/'kubo.csv'
        kubo_file.write_text('seed,Ax_eVA_ps,Ay_eVA_ps,Az_eVA_ps\n'+''.join(reversed(operators)))
        command = ['python3', str(spec.origin), *map(str, paths), '--plateau', '.05', '.25', '.1',
                   '--output', str(tmp_path/'out')]
        assert subprocess.run(command + ['--kubo', str(kubo_file)]).returncode == 1
        summary = json.loads((tmp_path/'out.json').read_text())
        occupation = 1 / np.expm1(beta_hbar_omega)
        exact = 2 * occupation*(1 + occupation) * current_unit**2
        np.testing.assert_allclose(np.loadtxt(tmp_path/'out.csv', delimiter=',', skiprows=1)[:, 1],
                                   exact, rtol=1e-12, atol=0)
        assert summary['operator'] == 'external_kubo_ratio'
        assert summary['kappa_MZ_W_mK'] is None
        assert subprocess.run(command + ['--wigner-proxy']).returncode == 1
        proxy = json.loads((tmp_path/'out.json').read_text())
        assert summary['C0_SI']/proxy['C0_SI'] == pytest.approx(ratio, rel=1e-12)
        if beta_hbar_omega < 1:
            assert summary['C0_SI']/proxy['C0_SI'] == pytest.approx(1., rel=1.1e-4)


def oscillator_bath_inputs(directory, times, components, temperature=50.):
    """Harmonic Wigner phase points with exact covariance and an external insertion."""
    directory.mkdir()
    nodes, weights = np.polynomial.hermite.hermgauss(96)
    positive = nodes > 0
    widths, fractions = np.asarray(components).T
    omega = (np.sqrt(2)*widths[:, None]*nodes[positive]).ravel()
    spectral_weights = (fractions[:, None]*2*weights[positive]/np.sqrt(np.pi)).ravel()
    beta_hbar_omega = hbar * 1e12 * omega / (Boltzmann * temperature)
    variance = .5/np.tanh(.5*beta_hbar_omega)
    coupling = np.sqrt(spectral_weights*beta_hbar_omega)
    count = len(omega)
    cubature_size = 1 << (2*count).bit_length()
    signs = hadamard(cubature_size)[:, 1:2*count+1]
    coordinates = signs[:, :count]*np.sqrt(variance)
    momenta = signs[:, count:]*np.sqrt(variance)
    phases = np.outer(omega, times)
    currents = (momenta*coupling) @ np.cos(phases) - (coordinates*coupling) @ np.sin(phases)
    insertion = momenta @ (coupling/(beta_hbar_omega*variance))
    paths = []
    for seed, current in enumerate(currents):
        path = directory/f'{seed}.csv'
        np.savetxt(path, np.c_[times, current, times*0, times*0], delimiter=',', comments='',
                   header=f'# seed={seed} temperature_K={temperature} volume_A3=800 log_weight=0\n'
                          + thermal.CURRENT_COLUMNS)
        paths.append(path)
    kubo_file = directory/'kubo.csv'
    kubo_file.write_text('seed,Ax_eVA_ps,Ay_eVA_ps,Az_eVA_ps\n' + ''.join(
        f'{seed},{insertion[seed]:.17g},0,0\n' for seed in reversed(range(cubature_size))))
    return paths, kubo_file


@pytest.mark.parametrize('slow_fraction', [0., .001])
def test_kubo_cli_decaying_harmonic_bath(tmp_path, slow_fraction):
    times = np.arange(241)*.0025
    widths = np.array([20., .02])
    fractions = np.array([1.-slow_fraction, slow_fraction])
    components = [(width, fraction) for width, fraction in zip(widths, fractions) if fraction > 0]
    paths, kubo_file = oscillator_bath_inputs(tmp_path/'origins', times, components)
    command = ['python3', str(spec.origin), *map(str, paths), '--plateau', '.15', '.6', '.075']
    result = subprocess.run(command + ['--kubo', str(kubo_file), '--output', str(tmp_path/'out')])
    assert result.returncode in (0, 1)
    summary = json.loads((tmp_path/'out.json').read_text())
    curve = np.loadtxt(tmp_path/'out.csv', delimiter=',', skiprows=1)
    current_unit = 1.602176634e-17
    exact = fractions @ np.exp(-.5*np.outer(widths, times)**2)
    np.testing.assert_allclose(curve[:, 1]/current_unit**2, exact, atol=1e-10, rtol=0)
    prefactor = current_unit**2 * 1e-12/(3*800e-30*Boltzmann*50**2)
    expected = prefactor*np.sqrt(np.pi/2)*np.sum(fractions/widths)
    if slow_fraction:
        assert summary['windows']['1']['tail']['warning'] == 'plateau_exceeds_nonnegative_tail_bound'
        assert curve[-1, 2] < .51*expected
        if result.returncode == 0:
            assert summary['windows']['1']['plateau']['reconstruction_rmse'] < .002
            assert summary['kappa_MZ_W_mK'] < .51*expected
        else:
            assert summary['status'] == 'no_resolved_plateau'
        return
    assert result.returncode == 0
    assert summary['windows']['1']['tail']['warning'] is None
    assert summary['kappa_MZ_W_mK'] == pytest.approx(expected, rel=1e-3)
    assert summary['windows']['1']['plateau']['reconstruction_rmse'] < 1e-4
    assert curve[-1, 2] == pytest.approx(expected, rel=1e-6)
    assert subprocess.run(command + ['--wigner-proxy', '--output', str(tmp_path/'proxy')]).returncode in (0, 1)
    proxy_summary = json.loads((tmp_path/'proxy.json').read_text())
    assert proxy_summary['C0_SI']/summary['C0_SI'] > 1.5


def test_oscillatory_model_selection():
    times = np.linspace(0, 3, 151)
    kernel = 2*np.exp(-(times/.2)**2) + 5*np.exp(-times)*np.cos(6*times)
    from scipy.integrate import cumulative_trapezoid
    memory = cumulative_trapezoid(kernel, times, initial=0)
    fits, best = thermal.fit_models(times, kernel, memory, 1)
    assert best == 'gauss_damped_cos'
    assert fits[best]['G_per_ps'] == pytest.approx(.2*np.sqrt(np.pi) + 5/37, rel=.003)


def test_periodic_lsc_current(tmp_path, gpumd_command):
    shutil.copyfile(MODELS_DIR / 'nep_C.txt', tmp_path / 'nep.txt')
    shutil.copyfile(STRUCTURES_DIR / 'C-nat16-rattled.xyz', tmp_path / 'model.xyz')
    (tmp_path / 'run.in').write_text(
        'potential nep.txt\nminimize fire 1e-4 5000\ntime_step 0.1\n'
        'ensemble lsc_ivr 300 seed 17 replicas 1 anharmonic_reweighting no\n'
        'dump_lsc_current 2\ndump_xyz 2 atomic.xyz precision double mass velocity potential virial\nrun 8\n')
    run = subprocess.run([gpumd_command], cwd=tmp_path, capture_output=True, text=True, timeout=180)
    assert run.returncode == 0, run.stdout + run.stderr
    current = np.loadtxt(tmp_path/'lsc_current.csv', delimiter=',', skiprows=2)
    np.testing.assert_allclose(current[:, 0], np.arange(5)*.0002)
    assert np.isfinite(current[0]).all() and np.linalg.norm(current[0, 1:]) > 0
    lines = (tmp_path/'atomic.xyz').read_text().splitlines()
    for frame, start in enumerate(range(0, len(lines), 18), 1):
        data = np.array([line.split()[1:] for line in lines[start+2:start+18]], dtype=float)
        mass, velocity, potential = data[:, 3], data[:, 4:7], data[:, 7]
        kinetic = .5 * mass * np.sum((10.18051*velocity)**2, axis=1)
        expected = np.sum((potential+kinetic)[:, None]*velocity +
                          np.einsum('nij,nj->ni', data[:, 8:].reshape(-1, 3, 3), velocity), axis=0)
        np.testing.assert_allclose(current[frame, 1:], 1000*expected, rtol=1e-9, atol=1e-10)
