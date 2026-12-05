import subprocess
import sys
import csv
import shutil

import numpy as np
import pytest
from scipy.constants import Boltzmann, elementary_charge, hbar

from conftest import MODELS_DIR, REPO_ROOT, STRUCTURES_DIR

sys.path.insert(0, str(REPO_ROOT / 'tools/qct'))
sys.path.insert(0, str(REPO_ROOT / 'tools/Analysis_and_Processing'))
import lsc_ivr_lha_lga as local
import lsc_lj_benchmark as lj
import lsc_thermal as thermal
import verify_lga_lsc_ivr as verify
from analyze_lj_lsc_ivr import cross_correlation, summarize_running
from lj_local_hessian import LennardJones


VERIFIER = REPO_ROOT / 'tools/qct/verify_lga_lsc_ivr.py'


def test_q_limits_and_lha_breakdown():
    eigenvalues = np.array([-2.8**2, -2.**2, -1e-10, 0., 1e-10, 4.])
    lga, inverse, _, imag = local.compute_q_factors(eigenvalues, 1, zero_tol=0)
    lha, _, _, _ = local.compute_q_factors(eigenvalues, 1, scheme='lha', zero_tol=0)
    np.testing.assert_allclose(lga, [0.632394034430188, 0.761594155955765, 1-1e-10/12, 1,
                                    1+1e-10/12, 1.31303528549933], atol=0, rtol=1e-12)
    np.testing.assert_allclose(lha[:2], [1.4/np.tan(1.4), 1/np.tan(1)])
    np.testing.assert_allclose(lga * inverse, 1.)
    np.testing.assert_array_equal(imag, [True, True, True, False, False, False])
    for value in (np.pi, 4., 8.):
        with pytest.raises(local.LHABreakdownError, match='u < pi'):
            local.compute_q_factors([-value**2], 1, scheme='lha')
        assert local.compute_q_factors([-value**2], 1)[0][0] == pytest.approx(np.tanh(value/2)/(value/2))
    assert local.compute_q_factors([-np.nextafter(np.pi, 0)**2], 1, scheme='lha')[0][0] > 0


def test_local_covariance_changes_with_double_well_curvature():
    def gradient(positions):
        return (positions - 1) * positions * (positions + 1) * np.array([4., 9., 16.])

    masses = np.array([1., 2., 3.])
    observed = []
    for seed, position in enumerate((np.zeros(3), np.ones(3))):
        expected_hessian = np.diag((3*position**2-1) * [4., 9., 16.])
        hessian = local.finite_difference_hessian(gradient, position, eps=1e-5)
        np.testing.assert_allclose(hessian, expected_hessian, atol=2e-8, rtol=0)
        sample = local.sample_local_momentum(position, hessian, masses, 2., samples=40000,
                                             rng=np.random.default_rng(seed+1))
        half = np.sqrt(np.abs(np.diag(expected_hessian)) / masses)
        factors = np.tanh(half)/half if seed == 0 else half/np.tanh(half)
        np.testing.assert_allclose(np.cov(sample.p0.T), np.diag(.5*masses*factors), atol=.04, rtol=.03)
        np.testing.assert_allclose(np.mean(sample.p_kubo * sample.p0 / masses, axis=0), .5, rtol=.025)
        np.testing.assert_allclose(np.var(sample.p_kubo/np.sqrt(masses), axis=0), .5/factors, rtol=.025)
        observed.append(np.var(sample.p0, axis=0))
    assert np.all(observed[1] > 2 * observed[0])


def test_mass_weighting_com_and_units():
    positions = np.zeros((2, 3))
    masses = np.array([2., 7.])
    roots = np.sqrt(np.repeat(masses, 3))
    coupling = np.diag([1., -0.5, 3.])
    physical = np.block([[coupling, -coupling], [-coupling, coupling]])
    options = dict(temperature_K=200., samples=16000)
    cartesian = local.sample_local_velocities_gpumd(
        positions, physical, masses, **options, rng=np.random.default_rng(280))
    weighted = local.sample_local_velocities_gpumd(
        positions, physical / np.outer(roots, roots), masses, **options,
        rng=np.random.default_rng(280), mass_weighted_hessian=True)
    for key in ('Q', 'eigvals', 'vel_A_fs', 'vel_kubo_A_fs'):
        np.testing.assert_allclose(cartesian[key], weighted[key], atol=1e-13, rtol=1e-12)
    for key in ('vel_A_fs', 'vel_kubo_A_fs'):
        velocity = weighted[key]
        np.testing.assert_allclose(np.einsum('a,nad->nd', masses, velocity), 0, atol=1e-15)
        np.testing.assert_array_equal(weighted[key.replace('_fs', '_ps')], 1000*velocity)
    mass_metric = 10.18051**2 * np.einsum('a,nad,nad->n', masses, weighted['vel_A_fs'],
                                         weighted['vel_kubo_A_fs'])
    assert mass_metric.mean() == pytest.approx(3*Boltzmann*200/elementary_charge, rel=.025)
    verdict = verify.verify_lga_momenta(weighted['vel_A_fs'], np.repeat(masses, 3), physical, 200.,
                                       remove_com=True)
    assert verdict['verdict'] == 'CONFIRMED_LGA_LSC_IVR'


@pytest.mark.parametrize('u, scheme, expected', [
    (2., 'lga', 'CONFIRMED_LGA_LSC_IVR'), (4., 'lga', 'CONFIRMED_LGA_LSC_IVR'),
    (2.8, 'lha', 'LHA_LSC_IVR_NOT_LGA'), (4., 'classical', 'IMAGINARY_CLASSICAL_FALLBACK_NOT_LGA'),
    (4., 'zero', 'IMAGINARY_MODES_ZEROED_NOT_LGA'),
])
def test_black_box_verdict_from_independent_gaussians(u, scheme, expected):
    temp = 200.
    kbt = Boltzmann * temp / elementary_charge
    mass = np.array([2., 2., 2.])
    energy_factor = hbar / elementary_charge / (10.18051e-15)
    hessian = np.diag([-u**2, 0, 9.]) * mass[0] * (kbt / energy_factor)**2
    imag_factor = {'lga': np.tanh(u/2)/(u/2), 'lha': (u/2)/np.tan(u/2),
                   'classical': 1., 'zero': 0.}[scheme]
    velocities = np.random.default_rng(71).normal(size=(18000, 3)) * np.sqrt(
        kbt * np.array([imag_factor, 1, 1.5/np.tanh(1.5)]) / mass)
    report = verify.verify_lga_momenta(velocities * mass, mass, hessian, temp,
                                       'gpumd_internal', input_is_momentum=True)
    assert report['verdict'] == expected
    assert report['R_meas'][0] == pytest.approx(imag_factor, abs=.015)


def test_hessian_order_and_extxyz_cli(tmp_path):
    from ase import Atoms
    from ase.io import write

    gpumd_hessian = np.diag([0., 1., 2., 3., 4., 5.])
    hessian = tmp_path / 'qct_hessian.out'
    np.savetxt(hessian, gpumd_hessian, header='coordinate_order x_all_y_all_z_all')
    np.testing.assert_array_equal(np.diag(verify.load_hessian(hessian)), [0., 2., 4., 1., 3., 5.])
    atoms = Atoms('CO', positions=[[0., 0., 0.], [1.2, 0., 0.]])
    atoms.new_array('mass', np.array([13., 16.]))
    atoms.new_array('vel', np.full((2, 3), 0.001))
    path = tmp_path / 'samples.xyz'
    write(path, [atoms]*4)
    velocities, inferred, _ = verify.load_velocities([str(tmp_path/'*.xyz')])
    assert velocities.shape == (4, 2, 3)
    np.testing.assert_array_equal(inferred, [13., 16.])
    result = subprocess.run([sys.executable, str(VERIFIER), '--velocities', str(path),
                             '--hessian', str(hessian), '--temperature', '300'],
                            capture_output=True, text=True, check=True)
    assert 'NONZERO_MODAL_MEAN' in result.stdout
    changed = atoms.copy()
    changed.positions[0, 0] = .1
    write(path, [atoms, changed])
    with pytest.raises(ValueError, match='fixed geometry'):
        verify.load_velocities([str(path)])


def test_linear_heat_current_and_harmonic_kubo_limit():
    virials = np.array([[[0., 1., 2.], [3., 0., 4.], [5., 6., 0.]]])
    current = local.compute_linear_kubo_heat_flux_eVA_ps([2.], virials, [[1., 2., 3.]])
    np.testing.assert_array_equal(current, [10., 19., 23.])
    for temperature in (100., 10000.):
        sample = local.sample_local_velocities_gpumd(
            [[0., 0., 0.]], np.diag([.5, .2, .1]), 4., temperature,
            remove_com=False, samples=30000, rng=np.random.default_rng(417))
        original = sample['vel_A_ps'][:, 0, 0]
        insertion = np.array([local.compute_linear_kubo_heat_flux_eVA_ps([1.],
                              np.zeros((1, 3, 3)), velocity)[0] for velocity in sample['vel_kubo_A_ps']])
        exact = (1000/10.18051)**2 * Boltzmann * temperature / (4*elementary_charge)
        assert np.mean(insertion*original) == pytest.approx(exact, rel=.02)
        if temperature == 10000.:
            np.testing.assert_allclose(insertion, original, rtol=7e-5, atol=0)


def test_sliding_trace_uses_one_factor_of_three(tmp_path):
    output = tmp_path/'compute.out'
    raw = np.arange(30.).reshape(5, 6)
    np.savetxt(output, raw)
    current = lj.read_gpumd_current(output, 5)
    np.testing.assert_allclose(current, (raw[:, :3]+raw[:, 3:]) / .01018051)
    paths = [current, current[::-1]+.4]
    correlation = lj.sliding_current_correlation(paths, 4)
    centered = current-current.mean(axis=0)
    exact = np.array([np.mean(np.sum(centered[:5-lag]*centered[lag:], axis=1)) for lag in range(4)])
    np.testing.assert_allclose(correlation, exact)
    volume, dt = 10077.696, .05
    run = lj.running_conductivity(correlation, dt*np.arange(4), volume)
    scalar_integral = dt * (.5*exact[0] + exact[1] + exact[2] + .5*exact[3])/3
    expected = scalar_integral * (elementary_charge*100)**2 * 1e-12 / (volume*1e-30*Boltzmann*120**2)
    assert run[-1] == pytest.approx(expected)
    np.testing.assert_allclose(lj.fixed_current_products(current, 3, 2),
                               [current[:3]@current[0], current[2:]@current[2]])


@pytest.mark.parametrize('u', [.35, 2.5, 6.])
def test_harmonic_cubic_kubo_against_energy_eigenbasis(u):
    from numpy.polynomial.hermite import hermgauss

    mass, frequency = 3., 0.7
    quantum = local.EIG_SQRT_TO_HBAR_OMEGA_EV * frequency
    temperature = quantum / (u * local.KB_EV_K)
    nodes, weights = hermgauss(8)
    p_scale = np.sqrt(quantum / np.tanh(u/2))
    time_ps = local.GPUMD_TIME_FS * 1e-3
    phase_points = [(position, momentum, weight_x * weight_p / np.pi)
                    for position, weight_x in zip(p_scale*nodes/frequency, weights)
                    for momentum, weight_p in zip(p_scale*nodes, weights)]
    size = 160
    ladder = np.diag(np.sqrt(np.arange(1., size)), 1)
    momentum_op = -1j * np.sqrt(quantum/2) * (ladder-ladder.T)
    cubic = momentum_op @ momentum_op @ momentum_op
    occupation = np.exp(-u*np.arange(size))
    occupation /= occupation.sum()
    difference = np.arange(size)[:, None] - np.arange(size)[None, :]
    weights_exact = np.divide(occupation[None, :] - occupation[:, None], u*difference,
                              out=np.diag(occupation), where=difference != 0)
    numerical = []
    for position, momentum, weight in phase_points:
        insertion = local.compute_harmonic_kubo_kinetic_flux_eVA_ps(
            [[momentum/(np.sqrt(mass)*time_ps), 0., 0.]], [[frequency**2*np.sqrt(mass)*position, 0., 0.]],
            np.diag([mass*frequency**2, 0., 0.]), [mass], temperature, remove_com=False)
        numerical.append((weight, insertion[0]*2*np.sqrt(mass)*time_ps, position, momentum))
    for angle in (0., .4, 1.2):
        actual = sum(weight * insertion * (momentum*np.cos(angle) - frequency*position*np.sin(angle))**3
                     for weight, insertion, position, momentum in numerical)
        expected = np.sum(weights_exact * abs(cubic)**2 * np.cos(difference*angle))
        assert actual == pytest.approx(expected, rel=1e-10, abs=1e-14)


def test_harmonic_cubic_free_limit_and_imaginary_rejection():
    masses = np.array([2., 5.])
    velocities = np.array([[2., -1., -3.], [-4., 6., 1.]])
    hessian = np.zeros((6, 6))
    expected = (.5*masses*np.sum((velocities*local.GPUMD_TIME_FS*1e-3)**2, axis=1)) @ velocities
    result = local.compute_harmonic_kubo_kinetic_flux_eVA_ps(
        velocities, np.zeros_like(velocities), hessian, masses, 10000., remove_com=False)
    np.testing.assert_allclose(result, expected, rtol=1e-14)
    hessian[0, 0] = -1.
    with pytest.raises(ValueError, match='nonnegative curvature'):
        local.compute_harmonic_kubo_kinetic_flux_eVA_ps(
            velocities, np.zeros_like(velocities), hessian, masses, 100., remove_com=False)


def test_lj_hessian_against_force_differences_with_periodic_images():
    pair = LennardJones('Ne', .003066361, 2.789, 5.)
    positions = np.array([[.2, .3, .4], [9., 2., .2], [2.5, .3, 2.]])
    cell = np.array([11., 12., 13.])
    energy, force, virial, hessian = pair.evaluate(positions, cell, hessian=True)
    finite_difference = local.finite_difference_hessian(
        lambda displaced: -pair.evaluate(displaced, cell)[1], positions, eps=1e-5)
    np.testing.assert_allclose(hessian, finite_difference, rtol=2e-8, atol=1e-8)
    np.testing.assert_allclose(hessian.reshape(9, 3, 3).sum(axis=1), 0., atol=1e-13)
    np.testing.assert_allclose(force.sum(axis=0), 0., atol=1e-13)
    shifted = positions.copy()
    shifted[0] += cell
    for before, after in zip((energy, force, virial, hessian), pair.evaluate(shifted, cell, hessian=True)):
        np.testing.assert_allclose(before, after, atol=1e-12)


def test_sliding_cross_current_order_and_centering():
    initial = np.array([[1., -1., 1.], [2., 2., 0.], [3., 1., -1.], [-1., 4., 1.]])
    propagated = np.array([[1., 5., 3.], [2., 0., 1.], [1., 2., 4.], [3., 1., -2.]])
    left, right = initial-initial.mean(axis=0), propagated-propagated.mean(axis=0)
    expected = [np.sum(left[:len(left)-lag]*right[lag:])/(len(left)-lag) for lag in range(4)]
    np.testing.assert_allclose(cross_correlation(initial, propagated, 4), expected, atol=1e-14)


def test_running_integral_summary_units_and_spread():
    times = np.array([0., .5, 1.])
    curves = np.array([[1., 2., 3.], [3., 2., 1.]])
    running, mean, sem, sampled = summarize_running(curves, times, 2., [.5, 1.])
    np.testing.assert_allclose(running, [[0., 1.5, 4.], [0., 2.5, 4.]])
    np.testing.assert_allclose(mean, [0., 2., 4.])
    assert sem[1] == pytest.approx(.5)
    assert sampled['0.5']['mean'] == pytest.approx(2.)
    np.testing.assert_allclose(sampled['0.5']['trajectory_values'], [1.5, 2.5])


@pytest.mark.parametrize('potential_kind', ['nep', 'lj'])
def test_local_lsc_pimd_round_trip(tmp_path, gpumd_command, potential_kind):
    if potential_kind == 'nep':
        shutil.copyfile(MODELS_DIR/'nep_C.txt', tmp_path/'potential.txt')
        shutil.copyfile(STRUCTURES_DIR/'C-nat16-rattled.xyz', tmp_path/'model.xyz')
    else:
        from ase.build import bulk
        from ase.io import write

        atoms = bulk('Ne', 'fcc', a=4.96, cubic=True).repeat((2, 2, 2))
        atoms.rattle(.09, seed=481)
        write(tmp_path/'model.xyz', atoms, format='extxyz')
        (tmp_path/'potential.txt').write_text('lj 1 Ne\n0.003066361 2.789 4.75\n')
    (tmp_path/'run.in').write_text('potential potential.txt\nvelocity 300 seed 325\ntime_step .5\n'
                                  'ensemble pimd 2 300 300 100\ndump_beads 2 0 0\nrun 4\n')
    pimd = subprocess.run([gpumd_command], cwd=tmp_path, text=True, capture_output=True, timeout=180)
    assert pimd.returncode == 0, pimd.stdout + pimd.stderr
    work = tmp_path/'origins'
    command = [sys.executable, str(VERIFIER.with_name('run_local_lsc_ivr.py')),
               '--gpumd', gpumd_command, '--potential', str(tmp_path/'potential.txt'),
               '--mass-model', str(tmp_path/'model.xyz'), '--bead-frames',
               str(tmp_path/'beads_dump_0.xyz'), '--temperature', '300', '--seed', '791',
               '--stride', '1', '--count', '2', '--time-step', '.25', '--steps', '8',
               '--interval', '2', '--work', str(work)]
    if potential_kind == 'nep':
        command += ['--kubo-mode', 'kinetic-cubic']
    result = subprocess.run(command, text=True, capture_output=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    current_files = sorted(work.glob('origin-*/lsc_current.csv'))
    insertions = work/'linear_kubo.csv'
    with insertions.open() as stream:
        rows = list(csv.reader(stream))
    with insertions.open('w') as stream:
        csv.writer(stream).writerows([rows[0], *reversed(rows[1:])])
    times, products, logs, temperature, _ = thermal.read_origins(current_files, insertions)
    np.testing.assert_allclose(times, np.arange(5)*.0005)
    np.testing.assert_array_equal(logs, [0., 0.])
    assert temperature == 300.
    for path, row, product in zip(current_files, rows[1:], products):
        classical_current = np.loadtxt(path, skiprows=2, delimiter=',')[:, 1:]
        np.testing.assert_allclose(product, (classical_current @ np.array(row[1:], dtype=float))*thermal.CURRENT_SI**2,
                                   atol=0, rtol=1e-12)
    eigvals = [np.load(path.parent/'local_sample.npz')['eigvals'] for path in current_files]
    assert not np.allclose(*eigvals, rtol=1e-6, atol=1e-9)
    if potential_kind == 'nep':
        linear = np.loadtxt(work/'linear_kubo.csv', delimiter=',', skiprows=1)
        kinetic = np.loadtxt(work/'kinetic_kubo.csv', delimiter=',', skiprows=1)
        total = np.loadtxt(work/'kubo.csv', delimiter=',', skiprows=1)
        linear, kinetic, total = (
            array[np.argsort(array[:, 0])] for array in (linear, kinetic, total))
        np.testing.assert_allclose(total, linear + np.c_[np.zeros(len(kinetic)), kinetic[:, 1:]])
        assert np.all(np.linalg.norm(kinetic[:, 1:], axis=1) > 0)
