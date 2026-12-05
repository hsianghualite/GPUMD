import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.io import write

from conftest import MODELS_DIR, REPO_ROOT, STRUCTURES_DIR


sys.path.insert(0, str(REPO_ROOT / "tools/qct"))
import diagnose_pimd_sampling as diagnosis


def write_beads(directory, beads, ring_amplitude=0.2, frames=8, forces=False):
    directory.mkdir()
    base = np.array([[1.0, 1.0, 1.0], [2.0, 1.0, 1.0]])
    for bead in range(beads):
        samples = []
        phase = 2.0 * np.pi * bead / beads
        amplitude = ring_amplitude * (np.sqrt(2.0) if beads > 2 else 1.0)
        offset = amplitude * np.cos(phase)
        for frame in range(frames):
            atoms = Atoms(
                "Ne2",
                positions=base + np.array([offset + 0.002 * frame, 0.0, 0.0]),
                cell=[10.0, 10.0, 10.0],
                pbc=True,
            )
            atoms.info["Time"] = 100.0 * frame
            if forces:
                atoms.new_array("forces", np.full((2, 3), 0.25 + 0.01 * bead))
            samples.append(atoms)
        write(directory / f"beads_dump_{bead}.xyz", samples, format="extxyz")


def test_integrated_autocorrelation_time_ar1():
    rng = np.random.default_rng(11)
    phi, spacing, count = 0.8, 0.1, 100000
    values = np.empty(count)
    values[0] = rng.normal()
    noise = rng.normal(size=count)
    for index in range(1, count):
        values[index] = phi * values[index - 1] + noise[index]
    result = diagnosis._integrated_autocorrelation_time(values, spacing)
    expected = spacing * (1.0 + phi) / (2.0 * (1.0 - phi))
    assert result["tau_ps"] == pytest.approx(expected, rel=0.08)
    assert result["effective_samples"] < count


def test_synthetic_bead_counts_and_forces(tmp_path):
    write_beads(tmp_path / "pimd2", 2, forces=True)
    write_beads(tmp_path / "pimd4", 4)
    (tmp_path / "pimd2/thermo.out").write_text(
        "# dump_thermo 1\n# format_version 1\n# num_atoms 2\n"
        "# dt_output 1.0000000000e+02 fs\n"
        "# columns T_target KE_quantum PE\n"
        + "".join(f"300 0 {value:.8f}\n" for value in (-10, -9, -11, -8, -10, -9, -11, -8))
    )
    result = diagnosis.diagnose(tmp_path / "pimd2", min_frames=5)
    assert result["beads"] == 2 and result["frames"] == 8
    assert result["spacing_ps"] == pytest.approx(0.1)
    assert result["observables"]["ring_radius_squared_A2"]["mean"] == pytest.approx(0.04)
    assert result["observables"]["bead_to_centroid_squared_A2"]["mean"] == pytest.approx(0.04)
    assert result["observables"]["force_norm_squared_eV2_A2"]["mean"] > 0
    assert result["thermo_potential_energy"]["spacing_ps"] == pytest.approx(0.1)

    output = tmp_path / "diagnosis.json"
    command = [
        sys.executable,
        str(REPO_ROOT / "tools/qct/diagnose_pimd_sampling.py"),
        "--pimd",
        f"two={tmp_path / 'pimd2'}",
        "--pimd",
        f"four={tmp_path / 'pimd4'}",
        "--output",
        str(output),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    summary = json.loads(output.read_text())
    assert set(summary["runs"]) == {"two", "four"}
    assert summary["bead_count_comparison"]
    assert "two: 2 beads" in completed.stdout
    assert summary["runs"]["two"]["observables"]["ring_radius_squared_A2"][
        "mean"
    ] == pytest.approx(summary["runs"]["four"]["observables"][
        "ring_radius_squared_A2"]["mean"], rel=1e-7)


def test_diagnose_rejects_inconsistent_frames(tmp_path):
    write_beads(tmp_path / "good", 2)
    write_beads(tmp_path / "bad", 2)
    frames = list(diagnosis.iread(tmp_path / "bad/beads_dump_1.xyz", index=":",
                                  format="extxyz"))
    frames[2].info["Time"] = 12345.0
    write(tmp_path / "bad/beads_dump_1.xyz", frames, format="extxyz")
    with pytest.raises(ValueError, match="Time"):
        diagnosis.diagnose(tmp_path / "bad", min_frames=5)


def test_real_pimd_bead_diagnostic(tmp_path, gpumd_command):
    shutil.copyfile(MODELS_DIR / "nep_C.txt", tmp_path / "potential.txt")
    shutil.copyfile(STRUCTURES_DIR / "C-nat16-rattled.xyz", tmp_path / "model.xyz")
    (tmp_path / "run.in").write_text(
        "potential potential.txt\nvelocity 300 seed 325\ntime_step .5\n"
        "ensemble pimd 2 300 300 100\ndump_beads 1 0 0\nrun 8\n"
    )
    run = subprocess.run(
        [gpumd_command], cwd=tmp_path, text=True, capture_output=True, timeout=180
    )
    assert run.returncode == 0, run.stdout + run.stderr
    output = tmp_path / "sampling.json"
    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools/qct/diagnose_pimd_sampling.py"),
            "--pimd",
            f"pimd2={tmp_path}",
            "--mass-model",
            str(tmp_path / "model.xyz"),
            "--output",
            str(output),
        ],
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads(output.read_text())
    run = summary["runs"]["pimd2"]
    assert run["beads"] == 2
    assert run["frames"] >= 5
    assert run["atoms"] == 16
    assert run["observables"]["ring_radius_squared_A2"]["mean"] > 0
    assert not run["warnings"] or all("insufficient" not in warning for warning in run["warnings"])
