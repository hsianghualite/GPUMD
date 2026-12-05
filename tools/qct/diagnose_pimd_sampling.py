"""Diagnose correlation and bead convergence of fixed-cell PIMD snapshots.

The tool reads ``beads_dump_<k>.xyz`` files produced by ``dump_beads``.  It
does not require a potential: the structural diagnostics are based on the ring
polymer geometry.  If the bead dump contains forces, their squared norm is
also used as a scalar time-series diagnostic.
"""

import argparse
import json
import re
from itertools import zip_longest
from pathlib import Path

import numpy as np
from ase.geometry import find_mic
from ase.io import iread, read


_BEAD_PATTERN = re.compile(r"beads_dump_(\d+)\.xyz")


def _cell_widths(cell):
    """Return the three perpendicular widths of a row-vector lattice."""
    a, b, c = np.asarray(cell, dtype=float)
    volume = abs(float(np.linalg.det(np.array([a, b, c]))))
    if volume <= 0.0:
        raise ValueError("cell volume must be positive")
    areas = (np.linalg.norm(np.cross(b, c)),
             np.linalg.norm(np.cross(c, a)),
             np.linalg.norm(np.cross(a, b)))
    if min(areas) <= 0.0:
        raise ValueError("cell vectors must be non-collinear")
    return volume / np.asarray(areas)


def _mic_displacements(displacements, cell, pbc):
    values = np.asarray(displacements, dtype=float)
    if not np.any(pbc):
        return values
    shape = values.shape
    projected, _ = find_mic(values.reshape(-1, 3), cell, pbc)
    return projected.reshape(shape)


def _integrated_autocorrelation_time(values, spacing, max_fraction=0.5):
    """Estimate the integrated autocorrelation time with Geyer pair sums."""
    values = np.asarray(values, dtype=float)
    count = len(values)
    if count < 4 or not np.isfinite(values).all() or spacing <= 0.0:
        return None
    centered = values - values.mean()
    variance = float(np.dot(centered, centered) / count)
    if variance <= np.finfo(float).tiny:
        return dict(tau_ps=0.0, effective_samples=float(count),
                    first_zero_lag=None, truncated=False, constant=True)

    size = 1 << (2 * count - 1).bit_length()
    spectrum = np.fft.rfft(centered, size)
    correlation = np.fft.irfft(spectrum * np.conjugate(spectrum), size)[:count]
    correlation /= np.arange(count, 0, -1)
    correlation /= correlation[0]

    limit = max(2, min(count - 1, int(max_fraction * count)))
    first_zero = next((i for i in range(1, count) if correlation[i] <= 0.0), None)
    total = 0.0
    pair = 1
    while 2 * pair < limit:
        block = correlation[2 * pair - 1] + correlation[2 * pair]
        if block <= 0.0:
            break
        total += block
        pair += 1
    tau_in_steps = 0.5 + total
    effective = max(1.0, min(float(count), count / (2.0 * tau_in_steps)))
    truncated = first_zero is None or first_zero >= limit
    return dict(tau_ps=float(tau_in_steps * spacing),
                effective_samples=float(effective),
                first_zero_lag=None if first_zero is None else int(first_zero),
                truncated=bool(truncated), constant=False)


def _summarize(values, spacing, name):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{name}: nonfinite observable")
    correlation = _integrated_autocorrelation_time(values, spacing)
    if correlation is None:
        return None
    sem = None
    if len(values) > 1 and correlation["effective_samples"] > 1.0:
        sem = float(np.std(values, ddof=1) / np.sqrt(correlation["effective_samples"]))
    stride_2 = None
    stride_4 = None
    if correlation["tau_ps"] > 0.0:
        stride_2 = max(1, int(np.ceil(2.0 * correlation["tau_ps"] / spacing)))
        stride_4 = max(1, int(np.ceil(4.0 * correlation["tau_ps"] / spacing)))
    return dict(mean=float(values.mean()), sem=sem, spacing_ps=float(spacing),
                tau_ps=correlation["tau_ps"],
                effective_samples=correlation["effective_samples"],
                first_zero_lag=correlation["first_zero_lag"],
                truncated=correlation["truncated"],
                constant=correlation["constant"],
                stride_2tau=stride_2, stride_4tau=stride_4)


def _read_model_masses(path, numbers):
    if path is None:
        return None
    frame = read(path, format="extxyz")
    if not np.array_equal(frame.numbers, numbers):
        raise ValueError("mass model atom order does not match bead frames")
    masses = frame.arrays.get("mass", frame.get_masses())
    masses = np.asarray(masses, dtype=float).ravel()
    if masses.shape != numbers.shape:
        raise ValueError("mass model does not provide one mass per atom")
    return masses


def _frame_forces(frame):
    for name in ("forces", "force"):
        if name in frame.arrays:
            return np.asarray(frame.arrays[name], dtype=float)
    if frame.calc is not None:
        for name in ("forces", "force"):
            if name in frame.calc.results:
                return np.asarray(frame.calc.results[name], dtype=float)
    return None


def _discover_beads(directory):
    indexed = {}
    for path in directory.glob("beads_dump_*.xyz"):
        match = _BEAD_PATTERN.fullmatch(path.name)
        if match:
            indexed[int(match.group(1))] = path
    if not indexed:
        raise ValueError(f"{directory}: no beads_dump_<k>.xyz files")
    indices = sorted(indexed)
    if indices != list(range(indices[-1] + 1)):
        raise ValueError(f"{directory}: bead indices are not contiguous from zero")
    if len(indices) < 2:
        raise ValueError(f"{directory}: at least two bead files are required")
    return [indexed[index] for index in indices]


def _read_thermo_potential(path):
    if not path.is_file():
        return None
    spacing = None
    columns = None
    rows = []
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if stripped.startswith("# dt_output"):
            fields = stripped.split()
            if len(fields) < 3 or not fields[-1].lower().startswith("fs"):
                raise ValueError(f"{path}: invalid dt_output header")
            spacing = float(fields[2]) * 1e-3
            rows = []
        elif stripped.startswith("# columns"):
            columns = stripped.split()[2:]
        elif stripped and not stripped.startswith("#"):
            rows.append([float(value) for value in stripped.split()])
    if spacing is None or columns is None or "PE" not in columns or len(rows) < 4:
        raise ValueError(f"{path}: expected a usable thermo.out section with PE")
    values = np.asarray(rows, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(columns) or not np.isfinite(values).all():
        raise ValueError(f"{path}: malformed thermo.out data")
    return values[:, columns.index("PE")], spacing


def diagnose(directory, mass_model=None, max_acf_fraction=0.5, min_frames=5):
    paths = _discover_beads(directory)
    streams = [iread(path, index=":", format="extxyz") for path in paths]
    times = []
    ring_radius_sq = []
    bead_centroid_sq = []
    force_norm_sq = []
    cell = None
    pbc = None
    numbers = None
    masses = None
    atom_count = None
    max_bead_displacement = 0.0
    min_width = None
    has_forces = None
    sentinel = object()

    for grouped in zip_longest(*streams, fillvalue=sentinel):
        if any(frame is sentinel for frame in grouped):
            raise ValueError(f"{directory}: bead files contain different frame counts")
        frames = list(grouped)
        first = frames[0]
        current_cell = np.asarray(first.cell, dtype=float)
        current_pbc = np.asarray(first.pbc, dtype=bool)
        if cell is None:
            if not np.isfinite(current_cell).all() or np.linalg.det(current_cell) <= 0.0:
                raise ValueError(f"{directory}: expected a finite positive cell")
            cell, pbc = current_cell, current_pbc
            numbers = np.asarray(first.numbers)
            atom_count = len(first)
            masses = _read_model_masses(mass_model, numbers)
            if masses is None:
                masses = np.asarray(first.get_masses(), dtype=float)
            min_width = float(np.min(_cell_widths(cell)))
        else:
            if (not np.array_equal(numbers, np.asarray(first.numbers))
                    or not np.allclose(cell, current_cell, rtol=1e-8, atol=1e-10)
                    or not np.array_equal(pbc, current_pbc)):
                raise ValueError(f"{directory}: inconsistent atom order, cell, or PBC")

        frame_times = np.asarray([frame.info.get("Time") for frame in frames], dtype=float)
        if not np.isfinite(frame_times).all():
            raise ValueError(f"{directory}: missing or nonfinite Time metadata")
        if not np.allclose(frame_times, frame_times[0], rtol=0.0, atol=1e-8):
            raise ValueError(f"{directory}: bead files have inconsistent Time metadata")
        timestamp = float(frame_times[0])
        current_time = timestamp * 1e-3
        if times:
            delta = current_time - times[-1]
            if delta <= 0.0:
                raise ValueError(f"{directory}: time must increase")
            if len(times) == 1:
                spacing = delta
            elif abs(delta - spacing) > 1e-8 * max(spacing, 1e-12):
                raise ValueError(f"{directory}: nonuniform bead sampling grid")
        times.append(current_time)

        positions = np.asarray([frame.positions for frame in frames], dtype=float)
        if positions.shape != (len(frames), atom_count, 3):
            raise ValueError(f"{directory}: inconsistent bead positions")
        deltas = positions[1:] - positions[0]
        deltas = _mic_displacements(deltas, cell, pbc)
        all_deltas = np.concatenate((np.zeros((1, atom_count, 3)), deltas), axis=0)
        max_bead_displacement = max(max_bead_displacement,
                                    float(np.max(np.linalg.norm(all_deltas, axis=-1))))

        mean_delta = np.mean(all_deltas, axis=0)
        ring_per_atom = np.mean(np.sum((all_deltas - mean_delta) ** 2, axis=-1), axis=0)
        bead_centroid_per_atom = np.sum(mean_delta ** 2, axis=-1)
        weight = masses / masses.sum()
        ring_radius_sq.append(float(np.dot(weight, ring_per_atom)))
        bead_centroid_sq.append(float(np.dot(weight, bead_centroid_per_atom)))

        current_forces = [_frame_forces(frame) for frame in frames]
        current_has_forces = all(value is not None for value in current_forces)
        if has_forces is None:
            has_forces = current_has_forces
        elif has_forces != current_has_forces:
            raise ValueError(f"{directory}: force columns appear in only some frames")
        if has_forces:
            forces = np.asarray(current_forces)
            if forces.shape != (len(frames), atom_count, 3) or not np.isfinite(forces).all():
                raise ValueError(f"{directory}: invalid force columns")
            force_norm_sq.append(float(np.mean(np.sum(forces ** 2, axis=-1))))

    if len(times) < min_frames:
        raise ValueError(f"{directory}: found {len(times)} frames, need at least {min_frames}")
    if max_bead_displacement >= 0.5 * min_width:
        raise ValueError(
            f"{directory}: bead displacement {max_bead_displacement:.6g} A reaches half "
            f"the minimum periodic width {min_width:.6g} A; image assignment is ambiguous")
    spacing = float(times[1] - times[0])
    warnings = []
    if max_bead_displacement > 0.4 * min_width:
        warnings.append("bead_displacement_near_half_cell")

    observables = {
        "ring_radius_squared_A2": _summarize(ring_radius_sq, spacing, "ring radius"),
        "bead_to_centroid_squared_A2": _summarize(
            bead_centroid_sq, spacing, "bead-centroid distance"),
    }
    if has_forces:
        observables["force_norm_squared_eV2_A2"] = _summarize(
            force_norm_sq, spacing, "force norm")
    for name, value in observables.items():
        if value is None:
            warnings.append(f"{name}_insufficient_samples")
            continue
        if value["truncated"]:
            warnings.append(f"{name}_autocorrelation_not_resolved")
        if value["effective_samples"] < 20.0:
            warnings.append(f"{name}_effective_samples_below_20")
        if value["stride_2tau"] is not None and value["stride_2tau"] > len(times):
            warnings.append(f"{name}_2tau_exceeds_trajectory")
    thermo = _read_thermo_potential(directory / "thermo.out")
    thermo_summary = None
    if thermo is not None:
        energies, thermo_spacing = thermo
        thermo_summary = _summarize(energies, thermo_spacing, "potential energy")
        if thermo_summary is None:
            warnings.append("potential_energy_insufficient_samples")
        else:
            if thermo_summary["truncated"]:
                warnings.append("potential_energy_autocorrelation_not_resolved")
            if thermo_summary["effective_samples"] < 20.0:
                warnings.append("potential_energy_effective_samples_below_20")
            if (thermo_summary["stride_2tau"] is not None
                    and thermo_summary["stride_2tau"] > len(energies)):
                warnings.append("potential_energy_2tau_exceeds_trajectory")

    return dict(
        beads=len(paths),
        frames=len(times),
        atoms=atom_count,
        start_ps=float(times[0]),
        end_ps=float(times[-1]),
        spacing_ps=spacing,
        cell_A=cell.tolist(),
        pbc=pbc.tolist(),
        min_cell_width_A=min_width,
        max_bead_displacement_A=max_bead_displacement,
        has_forces=bool(has_forces),
        observables=observables,
        thermo_potential_energy=thermo_summary,
        warnings=sorted(set(warnings)),
    )


def _parse_runs(items):
    runs = {}
    for item in items:
        if "=" in item:
            label, path = item.split("=", 1)
        else:
            path = item
            label = Path(path).name
        if not label or label in runs:
            raise ValueError(f"duplicate or empty PIMD label: {label!r}")
        directory = Path(path)
        if not directory.is_dir():
            raise ValueError(f"not a directory: {directory}")
        runs[label] = directory
    return runs


def _compare_bead_counts(results):
    ordered = sorted(results.values(), key=lambda item: item["beads"])
    if len(ordered) < 2:
        return []
    reference = ordered[-1]
    comparisons = []
    for run in ordered[:-1]:
        for key in ("ring_radius_squared_A2", "bead_to_centroid_squared_A2",
                    "force_norm_squared_eV2_A2"):
            left = run["observables"].get(key)
            right = reference["observables"].get(key)
            if not left or not right or left["sem"] is None or right["sem"] is None:
                continue
            difference = right["mean"] - left["mean"]
            combined = float(np.hypot(left["sem"], right["sem"]))
            comparisons.append(dict(
                observable=key,
                fewer_beads=run["beads"],
                more_beads=reference["beads"],
                difference_more_minus_fewer=difference,
                relative_to_fewer=None if left["mean"] == 0.0 else difference / left["mean"],
                combined_sem=combined,
                within_two_combined_sem=bool(combined > 0.0 and abs(difference) <= 2.0 * combined),
            ))
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pimd", action="append", required=True, metavar="LABEL=DIR",
                        help="PIMD run directory containing beads_dump_<k>.xyz; repeatable")
    parser.add_argument("--output", type=Path, required=True, help="new JSON output path")
    parser.add_argument("--mass-model", type=Path,
                        help="optional extxyz model supplying one mass per atom")
    parser.add_argument("--max-acf-fraction", type=float, default=0.5)
    parser.add_argument("--min-frames", type=int, default=5)
    args = parser.parse_args()
    if (not 0.05 <= args.max_acf_fraction <= 0.95 or args.min_frames < 4
            or args.output.exists()):
        parser.error("expected a new output path, 0.05 <= max ACF fraction <= 0.95, "
                     "and at least four frames")
    try:
        runs = _parse_runs(args.pimd)
        results = {
            label: diagnose(directory, args.mass_model, args.max_acf_fraction, args.min_frames)
            for label, directory in runs.items()
        }
        summary = dict(
            schema_version=1,
            units=dict(time="ps", length="A"),
            runs=results,
            bead_count_comparison=_compare_bead_counts(results),
        )
        args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    for label, result in results.items():
        ring = result["observables"]["ring_radius_squared_A2"]
        print(f"{label}: {result['beads']} beads, {result['frames']} frames, "
              f"tau={None if ring is None else round(ring['tau_ps'], 5)} ps, "
              f"warnings={len(result['warnings'])}")


if __name__ == "__main__":
    main()
