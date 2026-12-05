"""Host-side checks for 1D kinetic-current insertions and fixed-origin products."""

import csv
import importlib.util
import subprocess
import sys

import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write

from conftest import REPO_ROOT


QCT_DIR = REPO_ROOT / 'tools/qct'
sys.path.insert(0, str(QCT_DIR))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, QCT_DIR / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


kinetic = _load('lsc_kinetic_1d')
origins = _load('run_fixed_origins')


def _ho_dw_over_w(mass, hbar, omega, beta, position, momentum, count=90):
    """Independent spectral D_W/W for a harmonic oscillator (Wigner, Kubo-normalized)."""
    reference_frequency = max(1.2, omega)
    ladder = np.arange(1, count, dtype=float)
    x_scale = np.sqrt(hbar*ladder/(2*mass*reference_frequency))
    p_scale = np.sqrt(hbar*mass*reference_frequency*ladder/2)
    lowering = np.diag(x_scale, 1)
    position_op = lowering + lowering.T
    raising = np.diag(p_scale, 1)
    momentum_op = -1j*(raising - raising.T)
    position2 = position_op @ position_op
    hamiltonian = (0.5*(momentum_op @ momentum_op)/mass
                   + 0.5*mass*omega**2*position2).real
    levels, vectors = np.linalg.eigh(hamiltonian)
    populations = np.exp(-beta*(levels - levels[0]))
    populations /= populations.sum()
    gap = levels[:, None] - levels[None, :]
    absolute = beta*np.abs(gap)
    kubo = np.maximum.outer(populations, populations) * np.divide(
        -np.expm1(-absolute), absolute, out=np.ones_like(absolute), where=absolute != 0)
    current = vectors.T @ (momentum_op @ momentum_op @ momentum_op) @ vectors / (2*mass**2)
    alpha = mass*reference_frequency/hbar

    def basis(grid):
        scaled = np.sqrt(alpha)*np.ravel(grid)
        values = np.empty((count, scaled.size))
        values[0] = (alpha/np.pi)**0.25*np.exp(-scaled**2/2)
        for degree in range(1, count):
            values[degree] = (np.sqrt(2/degree)*scaled*values[degree-1]
                              if degree == 1 else
                              np.sqrt(2/degree)*scaled*values[degree-1]
                              - np.sqrt((degree-1)/degree)*values[degree-2])
        return values

    extent = 12*np.sqrt(hbar/(mass*reference_frequency))
    grid = np.linspace(-extent, extent, 4001)
    spacing = grid[1] - grid[0]
    minus = vectors.T @ basis(position - grid/2)
    plus = vectors.T @ basis(position + grid/2)
    density = np.einsum('k,kd,kd->d', populations, minus, plus)
    insertion = np.einsum('jd,jk,kd->d', minus, kubo*current, plus)
    phase = np.exp(1j*momentum*grid/hbar)
    wigner = np.sum(density*phase)*spacing/(2*np.pi*hbar)
    signed = np.sum(insertion*phase)*spacing/(2*np.pi*hbar)
    return float(signed.real/wigner.real)


def test_gpumd_kinetic_current_matches_independent_formula():
    rng = np.random.default_rng(7)
    velocity = rng.normal(size=(5, 3))
    masses = np.array([12., 1., 16., 35., 4.])
    natural = velocity*10.18051
    expected = (0.5*masses*np.sum(natural**2, axis=1)) @ velocity*1000
    np.testing.assert_allclose(
        kinetic.gpumd_kinetic_current(velocity, masses, 10.18051), expected, rtol=1e-15, atol=0)
    # volume division converts extensive current to a density
    np.testing.assert_allclose(
        kinetic.gpumd_kinetic_current(velocity, masses, 10.18051, volume_A3=8.),
        expected/8, rtol=1e-15, atol=0)


def test_thermal_precision_matches_harmonic_definition():
    beta, hbar, mass, omega = 1.2, 0.5, 2.0, 0.8
    expected = 2*np.tanh(0.5*beta*hbar*omega)/(mass*hbar*omega)
    assert kinetic.thermal_precision(beta, hbar, mass, omega) == pytest.approx(expected, rel=1e-15)
    # zero frequency must fall back to the classical beta/m without division by zero
    assert kinetic.thermal_precision(beta, hbar, mass, 0.0) == pytest.approx(beta/mass, rel=0, abs=0)
    with pytest.raises(ValueError, match='nonnegative'):
        kinetic.thermal_precision(beta, hbar, mass, -0.5)


@pytest.mark.parametrize('mass,hbar,omega,position,momentum', [
    (1.0, 1.0, 0.8, 0.0, 1.5),
    (1.0, 0.5, 0.8, 0.3, -0.7),
    (2.0, 1.3, 0.6, -0.4, 0.9),
])
def test_local_harmonic_insertion_is_exact_for_harmonic_oscillator(
        mass, hbar, omega, position, momentum):
    beta = 1.2
    precision = kinetic.thermal_precision(beta, hbar, mass, omega)
    value = kinetic.local_harmonic_kinetic_insertion(
        momentum, precision, beta, hbar, -mass*omega**2*position, mass*omega**2, mass)
    reference = _ho_dw_over_w(mass, hbar, omega, beta, position, momentum)
    assert value == pytest.approx(reference, rel=2e-9, abs=1e-12)


def test_frozen_quartic_references_match_independent_audit():
    # The quantum spectrum and the exact-Wigner LSC values are independent
    # desktop benchmarks; they must never be regenerated from GPUMD output.
    np.testing.assert_allclose(
        kinetic.QUANTUM_QUARTIC, [2.689573064259, 9.134568792896, 1.889630518289, 0.411695191122],
        rtol=0, atol=1e-12)
    for name, row in kinetic.QUARTIC_REFERENCES.items():
        assert len(row) == 4, name
        assert all(np.isfinite(row)), name
    # exact-Wigner LSC shares C(0) with the quantum spectrum but not its decay
    assert kinetic.QUARTIC_REFERENCES['exact_wigner_lsc'][0] == pytest.approx(
        kinetic.QUANTUM_QUARTIC[0], abs=1e-8)
    assert kinetic.QUARTIC_REFERENCES['exact_wigner_lsc'][1] != pytest.approx(
        kinetic.QUANTUM_QUARTIC[1], rel=1e-3)


def test_curvature_matches_classical_acceleration_formula():
    mass, volume = 1.0, 1.0
    momentum, force, stiffness = 1.3, -0.4, 0.9
    precision = kinetic.thermal_precision(1.2, 1.0, mass, 0.8)
    insertion = kinetic.local_harmonic_kinetic_insertion(
        momentum, precision, 1.2, 1.0, force, stiffness, mass, volume)
    acceleration = 3*(2*momentum*force**2 - momentum**3*stiffness/mass)/(2*mass**2*volume)
    assert kinetic.local_harmonic_kinetic_curvature(
        momentum, precision, 1.2, 1.0, force, stiffness, mass, volume
    ) == pytest.approx(-insertion*acceleration, rel=1e-15, abs=0)


def _write_lj_case(tmp_path):
    """A two-atom LJ cell with an off-centre, asymmetric fixed phase point."""
    from lj_local_hessian import LennardJones

    pair = LennardJones('C', 0.1, 1.2, 3.0)
    cell = np.eye(3)*8.0
    positions = np.array([[0.0, 0.0, 0.0], [1.35, 0.21, -0.17]])
    velocity = np.array([[0.01, -0.02, 0.015], [-0.008, 0.004, -0.011]])
    masses = np.array([12.0, 12.0])
    write(tmp_path/'model.xyz',
          Atoms(numbers=[6, 6], positions=positions, cell=cell, pbc=True, masses=masses),
          format='extxyz')
    point = Atoms(numbers=[6, 6], positions=positions, cell=cell, pbc=True, masses=masses)
    point.set_array('vel', velocity)
    write(tmp_path/'points.xyz', point, format='extxyz')
    # GPUMD requires the LJ parameters on a second line.
    (tmp_path/'potential.txt').write_text('lj 1 C\n0.1 1.2 3.0\n')
    return pair, positions, velocity, masses


@pytest.mark.slow
def test_fixed_origin_cli_lj_decomposition_and_products(tmp_path):
    pair, positions, velocity, masses = _write_lj_case(tmp_path)
    work = tmp_path/'work'
    command = [
        sys.executable, str(QCT_DIR/'run_fixed_origins.py'),
        '--gpumd', str(REPO_ROOT/'src/gpumd'),
        '--potential', str(tmp_path/'potential.txt'),
        '--model', str(tmp_path/'model.xyz'),
        '--phase-points', str(tmp_path/'points.xyz'),
        '--work', str(work), '--method', 'classical_bare',
        '--temperature', '300', '--time-step', '0.5', '--steps', '8', '--interval', '2',
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    directory = work/'origin-000000'
    origin = read(directory/'origin.xyz', format='extxyz')
    np.testing.assert_allclose(origin.arrays['vel'], velocity, rtol=0, atol=1e-12)
    rows = list(csv.DictReader((work/'origins.csv').open()))
    assert len(rows) == 1 and rows[0]['method'] == 'classical_bare'
    current = np.loadtxt(directory/'total_current.csv', delimiter=',', skiprows=2)
    kinetic_current = np.loadtxt(directory/'kinetic_current.csv', delimiter=',', skiprows=2)
    times = np.arange(5)*0.5*2*1e-3
    np.testing.assert_allclose(current[:, 0], times, rtol=0, atol=1e-15)
    np.testing.assert_allclose(kinetic_current[:, 0], times, rtol=0, atol=1e-15)
    # The t=0 native current must equal the independent LJ decomposition.
    lengths = np.diag(read(tmp_path/'model.xyz', format='extxyz').cell)
    energy, force, virial, _ = pair.evaluate(positions, lengths, hessian=True)
    convective = (energy + 0.5*masses*np.sum((velocity*10.18051)**2, axis=1)) @ (velocity*1000)
    np.testing.assert_allclose(
        current[0, 1:], convective + np.einsum('nij,nj->i', virial, velocity*1000),
        rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(
        kinetic_current[0, 1:], origins.gpumd_kinetic_current(velocity, masses, 10.18051),
        rtol=0, atol=1e-12)
    # Bare products are outer-product diagonals; Kubo product is absent without --kubo.
    bare = np.loadtxt(directory/'bare_total_product.csv', delimiter=',', skiprows=2)
    np.testing.assert_allclose(bare[:, 1:], current[:, 1:]*current[0, 1:], rtol=1e-12, atol=0)
    bare_kinetic = np.loadtxt(directory/'bare_kinetic_product.csv', delimiter=',', skiprows=2)
    np.testing.assert_allclose(
        bare_kinetic[:, 1:], kinetic_current[:, 1:]*kinetic_current[0, 1:], rtol=1e-12, atol=0)
    assert not (directory/'kubo_product.csv').exists()


@pytest.mark.slow
def test_fixed_origin_cli_kubo_products_match_currents(tmp_path):
    _write_lj_case(tmp_path)
    velocity_x = 0.010000002898797037
    (tmp_path/'points.xyz').write_text(
        '2\nLattice="8 0 0 0 8 0 0 0 8" pbc="T T T" Properties=species:S:1:pos:R:3:vel:R:3\n'
        f'C 0 0 0 {velocity_x:.17g} -0.02 0.015\n'
        'C 1.35 0.21 -0.17 -0.008 0.004 -0.011\n')
    operator = np.array([0.5, -0.3, 0.2])
    (tmp_path/'kubo.csv').write_text(
        'seed,Ax_eVA_ps,Ay_eVA_ps,Az_eVA_ps\n0,0.5,-0.3,0.2\n')
    work = tmp_path/'work'
    command = [
        sys.executable, str(QCT_DIR/'run_fixed_origins.py'),
        '--gpumd', str(REPO_ROOT/'src/gpumd'),
        '--potential', str(tmp_path/'potential.txt'),
        '--model', str(tmp_path/'model.xyz'),
        '--phase-points', str(tmp_path/'points.xyz'),
        '--kubo', str(tmp_path/'kubo.csv'),
        '--work', str(work), '--method', 'opig_frozen_lh',
        '--temperature', '300', '--time-step', '0.5', '--steps', '8', '--interval', '2',
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    directory = work/'origin-000000'
    phase_point = read(directory/'origin.xyz', format='extxyz')
    assert phase_point.arrays['vel'][0, 0] == pytest.approx(velocity_x, abs=1e-15, rel=0)
    current = np.loadtxt(directory/'total_current.csv', delimiter=',', skiprows=2)
    kinetic_current = np.loadtxt(directory/'kinetic_current.csv', delimiter=',', skiprows=2)
    kubo = np.loadtxt(directory/'kubo_product.csv', delimiter=',', skiprows=2)
    np.testing.assert_allclose(kubo[:, 1:4], current[:, 1:]*operator, rtol=1e-14, atol=0)
    np.testing.assert_allclose(kubo[:, 4:], kinetic_current[:, 1:]*operator, rtol=1e-14, atol=0)


@pytest.mark.slow
def test_fixed_origin_cli_kubo_seed_mismatch_rejected(tmp_path):
    _write_lj_case(tmp_path)
    (tmp_path/'kubo.csv').write_text(
        'seed,Ax_eVA_ps,Ay_eVA_ps,Az_eVA_ps\n5,0.1,0.2,0.3\n')
    command = [
        sys.executable, str(QCT_DIR/'run_fixed_origins.py'),
        '--gpumd', str(REPO_ROOT/'src/gpumd'),
        '--potential', str(tmp_path/'potential.txt'),
        '--model', str(tmp_path/'model.xyz'),
        '--phase-points', str(tmp_path/'points.xyz'),
        '--kubo', str(tmp_path/'kubo.csv'),
        '--work', str(tmp_path/'work'), '--method', 'opig_frozen_lh',
        '--temperature', '300', '--time-step', '0.5', '--steps', '8', '--interval', '2',
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0
    assert 'seeds must match' in result.stderr
    assert not (tmp_path/'work').exists()


@pytest.mark.slow
def test_fixed_origin_cli_rejects_non_multiple_steps(tmp_path):
    _write_lj_case(tmp_path)
    command = [
        sys.executable, str(QCT_DIR/'run_fixed_origins.py'),
        '--gpumd', str(REPO_ROOT/'src/gpumd'),
        '--potential', str(tmp_path/'potential.txt'),
        '--model', str(tmp_path/'model.xyz'),
        '--phase-points', str(tmp_path/'points.xyz'),
        '--work', str(tmp_path/'work'), '--method', 'classical_bare',
        '--temperature', '300', '--time-step', '0.5', '--steps', '7', '--interval', '2',
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0
    assert 'multiple of interval' in result.stderr


@pytest.mark.slow
def test_fixed_origin_cli_rejects_unknown_method(tmp_path):
    _write_lj_case(tmp_path)
    command = [
        sys.executable, str(QCT_DIR/'run_fixed_origins.py'),
        '--gpumd', str(REPO_ROOT/'src/gpumd'),
        '--potential', str(tmp_path/'potential.txt'),
        '--model', str(tmp_path/'model.xyz'),
        '--phase-points', str(tmp_path/'points.xyz'),
        '--work', str(tmp_path/'work'), '--method', 'not-a-closure',
        '--temperature', '300', '--time-step', '0.5', '--steps', '8', '--interval', '2',
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0
    assert 'unknown --method' in result.stderr
