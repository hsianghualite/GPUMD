"""Fixed-origin LSC-IVR Green-Kubo and short-time Mori-Zwanzig analysis."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.constants import Boltzmann, elementary_charge
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.optimize import least_squares
from scipy.signal import savgol_filter
from scipy.special import erf


CURRENT_SI = elementary_charge * 1e-10 / 1e-12
CURRENT_COLUMNS = 'time_ps,Jx_eVA_ps,Jy_eVA_ps,Jz_eVA_ps'
GPUMD_TIME_PS = 10.18051e-3


def read_gpumd_current(path, count):
    """Convert one group's jp and jk columns to extensive eV angstrom/ps."""
    data = np.loadtxt(path, ndmin=2)
    if data.shape != (count, 6) or not np.isfinite(data).all():
        raise ValueError(f'{path}: expected {count} rows with six finite jp/jk columns')
    return (data[:, :3] + data[:, 3:]) / GPUMD_TIME_PS


def read_origins(paths, kubo_file):
    operators = {}
    if kubo_file is not None:
        with kubo_file.open() as stream:
            rows = csv.DictReader(stream)
            if rows.fieldnames != ['seed', 'Ax_eVA_ps', 'Ay_eVA_ps', 'Az_eVA_ps']:
                raise ValueError('invalid Kubo CSV header')
            for row in rows:
                seed = int(row['seed'])
                vector = np.array([float(row[key]) for key in rows.fieldnames[1:]])
                if seed in operators or not np.isfinite(vector).all():
                    raise ValueError('duplicate seed or nonfinite Kubo initial operator')
                operators[seed] = vector
    seen, products, log_weights = set(), [], []
    for path in paths:
        with path.open() as stream:
            header = stream.readline()
            if not header.startswith('# ') or stream.readline().strip() != CURRENT_COLUMNS:
                raise ValueError(f'{path}: expected native dump_lsc_current CSV including t=0')
            meta = dict(field.split('=') for field in header[2:].split())
            data = np.loadtxt(stream, delimiter=',', ndmin=2)
        if data.shape[1] != 4 or len(data) < 5 or not np.isfinite(data).all():
            raise ValueError(f'{path}: incomplete or nonfinite current data')
        times, current = data[:, 0], data[:, 1:]
        spacing = np.diff(times)
        if times[0] != 0 or spacing[0] <= 0 or not np.allclose(spacing, spacing[0], atol=0, rtol=1e-8):
            raise ValueError(f'{path}: expected uniform times starting at zero')
        seed = int(meta['seed'])
        conditions = np.array([float(meta['temperature_K']), float(meta['volume_A3'])])
        log_weight = float(meta['log_weight'])
        if not np.isfinite(conditions).all() or min(conditions) <= 0 or not np.isfinite(log_weight):
            raise ValueError(f'{path}: invalid temperature, volume or log weight')
        if not seen:
            grid, reference = times, conditions
        if seed in seen or grid.shape != times.shape or not np.allclose(grid, times, atol=0, rtol=1e-9):
            raise ValueError(f'{path}: duplicate trajectory seed or inconsistent time grid')
        if not np.allclose(reference, conditions, atol=0, rtol=1e-9):
            raise ValueError(f'{path}: inconsistent temperature or volume')
        if kubo_file is not None and (seed not in operators or log_weight != 0):
            raise ValueError(f'{path}: Kubo ratio requires matching seed and no extra reweighting')
        seen.add(seed)
        initial = current[0] if kubo_file is None else operators[seed]
        products.append((current @ initial) * CURRENT_SI**2)
        log_weights.append(log_weight)
    if len(seen) < 2 or (kubo_file is not None and set(operators) != seen):
        raise ValueError('need independent seeds, and exactly one Kubo operator per seed when supplied')
    return grid, np.array(products), np.array(log_weights), reference[0], reference[1]


def ensemble_mean(products, logs):
    weights = np.exp(logs - np.max(logs))
    weights /= weights.sum()
    return weights @ products, 1 / np.sum(weights**2)


def gk_prefactor(temperature, volume):
    return 1e-12 / (3 * volume * 1e-30 * Boltzmann * temperature**2)


def symmetric_filter(values, dt, window, parity, deriv):
    if window == 1:
        return values
    half = window // 2
    extended = np.r_[parity * values[half:0:-1], values]
    return savgol_filter(extended, window, min(3, window-1), deriv=deriv, delta=dt)[half:]


def reconstruct(memory_mid, dt, cutoff):
    """Forward solve the same midpoint equation, with constant G after cutoff."""
    memory_mid = memory_mid.copy()
    memory_mid[cutoff+1:] = memory_mid[cutoff]
    curve = np.ones(len(memory_mid) + 1)
    curve_mid = np.empty_like(memory_mid)
    initial = .5 * dt * memory_mid[0]
    for step in range(1, len(curve)):
        known = dt * (memory_mid[1:step][::-1] @ curve_mid[:step-1])
        curve[step] = (1 - initial * curve[step-1] - known) / (1 + initial)
        curve_mid[step-1] = .5 * (curve[step-1] + curve[step])
    return curve


def midpoint_memory(corr, dt):
    """Solve 1 - c = G * c on interval midpoints, without differentiating c."""
    corr_mid = .5 * (corr[1:] + corr[:-1])
    if corr_mid[0] <= 1e-12:
        raise ValueError('first midpoint correlation is too small for inversion')
    memory_mid = np.empty_like(corr_mid)
    for step in range(1, len(corr)):
        known = memory_mid[:step-1][::-1] @ corr_mid[1:step]
        memory_mid[step-1] = ((1 - corr[step])/dt - known) / corr_mid[0]
    return memory_mid


def tail_diagnostics(times, corr, plateau):
    """Report whether a short window can understate a positive long-time tail."""
    normalized = corr / corr[0]
    observed_area = float(trapezoid(normalized, times))
    nonnegative = bool(np.min(normalized) >= -1e-12)
    diagnostic = dict(correlation_end=float(normalized[-1]),
                      correlation_min=float(np.min(normalized)),
                      nonnegative=nonnegative,
                      observed_area_ps=observed_area,
                      G_upper_bound_per_ps=None,
                      plateau_over_upper_bound=None,
                      warning=None)
    if observed_area > 0:
        upper_bound = 1 / observed_area
        diagnostic['G_upper_bound_per_ps'] = float(upper_bound)
        if plateau is not None:
            ratio = plateau['G_per_ps'] / upper_bound
            diagnostic['plateau_over_upper_bound'] = float(ratio)
            # If c remains nonnegative beyond the window, I(t) >= I_observed
            # and the exact G_infinity cannot exceed 1/I_observed. A plateau
            # above that bound signals an unresolved positive tail (or an
            # inversion error). This is intentionally only a warning.
            if nonnegative and ratio > 1.002:
                diagnostic['warning'] = 'plateau_exceeds_nonnegative_tail_bound'
    return diagnostic


def invert(times, corr, window, search_start, width, kernel_window=1):
    dt = times[1] - times[0]
    if any(size < 1 or size % 2 != 1 or size >= len(times) for size in (window, kernel_window)):
        raise ValueError('SG windows must be positive odd integers shorter than the trusted data')
    if corr[0] <= 0:
        raise ValueError('nonpositive zero-time correlation')
    normalized = corr / corr[0]
    smooth = symmetric_filter(normalized, dt, window, 1, 0)
    if smooth[0] <= 0:
        raise ValueError('nonpositive smoothed zero-time correlation')
    smooth = smooth / smooth[0]
    times_mid = .5 * (times[1:] + times[:-1])
    length = max(5, int(np.ceil(width / dt - 1e-10)) + 1)
    first = int(np.searchsorted(times_mid, search_start))
    if first + length > len(times_mid):
        raise ValueError('not enough trusted data for the requested plateau width')

    rejected = dict(nonpos_G=0, rsd=0, slope=0, k_resid=0, recon_rmse=0)
    diagnostics = dict(kernel_window=kernel_window,
                       smoothing_distortion=float(np.sqrt(np.mean((smooth-normalized)**2))),
                       n_candidates=len(times_mid)-length+1-first, rejection_counts=rejected,
                       n_accepted=0, reason='all_candidates_rejected',
                       tail=dict(correlation_end=None, correlation_min=None, nonnegative=None,
                                 observed_area_ps=None, G_upper_bound_per_ps=None,
                                 plateau_over_upper_bound=None, warning=None))
    diagnostics['over_smoothed'] = diagnostics['smoothing_distortion'] > .01
    rebuilt = np.full_like(smooth, np.nan)
    with np.errstate(over='ignore', invalid='ignore'):
        memory_mid = midpoint_memory(smooth, dt)
        memory = np.r_[0., .5 * memory_mid[:-1] + .5 * memory_mid[1:],
                       memory_mid[-1] + .5 * (memory_mid[-1] - memory_mid[-2])]
        interior_kernel = np.diff(memory_mid) / dt
        kernel = np.r_[2 * memory_mid[0] / dt, interior_kernel, interior_kernel[-1]]
        if kernel_window != 1:
            filtered = symmetric_filter(memory, dt, kernel_window, -1, 1)
            kernel[1:] = filtered[1:]
    if not np.isfinite(memory).all() or not np.isfinite(kernel).all():
        diagnostics['reason'] = 'nonfinite_inversion'
        missing = np.full_like(smooth, np.nan)
        return missing, missing, rebuilt, None, diagnostics
    if kernel[0] <= 0:
        diagnostics['reason'] = 'nonpositive_K0'
        return memory, kernel, rebuilt, None, diagnostics

    best, rank = None, np.inf
    centered = np.arange(length) - .5 * (length-1)
    slope_weights = centered * (length-1) / (centered @ centered)
    for start in range(first, len(times_mid) - length + 1):
        stop = start + length
        segment = memory_mid[start:stop]
        if np.min(segment) <= 0:
            rejected['nonpos_G'] += 1
            continue
        mean = segment.mean()
        relative = segment / mean
        rsd = relative.std()
        if not rsd < .03:
            rejected['rsd'] += 1
            continue
        slope = abs(slope_weights @ relative)
        if not slope < .05:
            rejected['slope'] += 1
            continue
        residual = np.mean(abs(kernel[start+1:stop]) / kernel[0])
        if not residual < .05:
            rejected['k_resid'] += 1
            continue
        cutoff = (start+stop-1)//2
        with np.errstate(over='ignore', invalid='ignore'):
            candidate = reconstruct(memory_mid, dt, cutoff)
            rmse = np.sqrt(np.mean((candidate - normalized)**2))
        if not rmse < .05:
            rejected['recon_rmse'] += 1
            continue
        diagnostics['n_accepted'] += 1
        score = rsd + slope + .5 * residual + rmse
        if score < rank:
            best = dict(start_ps=times_mid[start], end_ps=times_mid[stop-1], cutoff=cutoff,
                        cutoff_ps=times_mid[cutoff], G_per_ps=mean, rsd=rsd,
                        relative_slope=slope, relative_K=residual, reconstruction_rmse=rmse)
            rebuilt = candidate
            rank = score
    if best:
        diagnostics['reason'] = 'plateau_resolved'
    diagnostics['tail'] = tail_diagnostics(times, normalized, best)
    return memory, kernel, rebuilt, best, diagnostics


def kernel_model(times, params):
    amp, tau, tail, decay = params[:4]
    omega = params[4] if len(params) == 5 else 0.0
    phase = times * omega
    damp = np.exp(-times / decay)
    gaussian_area = amp * tau * np.sqrt(np.pi) / 2
    tail_area = tail * decay / (1 + (omega * decay)**2)
    kernel = amp * np.exp(-(times / tau)**2) + tail * damp * np.cos(phase)
    memory = gaussian_area * erf(times / tau) + tail_area * (
        1 - damp * (np.cos(phase) - omega * decay * np.sin(phase)))
    return kernel, memory, gaussian_area + tail_area


def fit_models(times, kernel, memory, amplitude):
    dt, duration = times[1], times[-1]
    scale_k, scale_g = max(abs(kernel)), max(abs(memory))
    fits = {}
    for label in ('gauss_exp', 'gauss_damped_cos'):
        initial = [scale_k/2, duration/8, scale_k/2, duration/4]
        lower = [0, dt/4, 0, dt/4]
        upper = [np.inf, duration*5, np.inf, duration*5]
        if label == 'gauss_damped_cos':
            initial.append(min(np.pi/(2*dt), np.pi/max(dt, times[np.argmin(kernel)])))
            lower.append(0)
            upper.append(np.pi/dt)

        def residual(params):
            model_k, model_g, _ = kernel_model(times, params)
            return np.r_[(model_k - kernel)/scale_k, (model_g - memory)/scale_g]

        fit = least_squares(residual, np.clip(initial, lower, upper), bounds=(lower, upper),
                            x_scale='jac', max_nfev=1000)
        _, _, area = kernel_model(times, fit.x)
        if fit.success and area > 0 and np.isfinite(area):
            mse = np.mean(fit.fun**2)
            fits[label] = dict(aic=len(fit.fun)*np.log(max(mse, 1e-30)) + 2*len(initial),
                               joint_rmse=np.sqrt(mse), parameters=fit.x.tolist(),
                               G_per_ps=area, kappa_W_mK=amplitude/area)
    chosen = 'gauss_exp'
    if ('gauss_damped_cos' in fits and min(kernel) < -.05*scale_k and
            fits['gauss_damped_cos']['aic'] + 10 < fits.get(chosen, {}).get('aic', np.inf)):
        chosen = 'gauss_damped_cos'
    return fits, chosen if chosen in fits and fits[chosen]['joint_rmse'] < .05 else None


def analyze(args):
    times, products, logs, temp, volume = read_origins(args.current, args.kubo)
    mean, effective = ensemble_mean(products, logs)
    start, end, width = args.plateau
    if not 0 < start < end or not width > 0 or end > times[-1] + 1e-12:
        raise ValueError('plateau needs 0 < start < trusted end <= trajectory duration and width > 0')
    trusted = times <= end + 1e-12
    short = times[trusted]
    if len(short) < 6 or args.bootstrap < 0:
        raise ValueError('need at least six trusted samples and nonnegative bootstrap count')
    pref = gk_prefactor(temp, volume)
    sufficient_weight = effective >= 2 - 1e-12
    window = args.windows[0]
    diagnostics = {}
    for size in dict.fromkeys(args.windows):
        memory, kernel, rebuilt, plateau, checks = invert(short, mean[trusted], size, start, width,
                                                         args.kernel_window)
        diagnostics[size] = dict(**checks, K0_per_ps2=kernel[0] if np.isfinite(kernel[0]) else None, plateau=plateau,
                                 kappa_W_mK=pref*mean[0]/plateau['G_per_ps']
                                 if plateau and sufficient_weight else None)
        if size == window:
            primary = memory, kernel, rebuilt, plateau
    memory, kernel, rebuilt, plateau = primary
    summary = dict(operator='external_kubo_ratio' if args.kubo else 'wigner_classical_proxy',
                   origins=len(logs), effective_origins=effective, temperature_K=temp, volume_A3=volume,
                   C0_SI=mean[0], windows=diagnostics, primary_window=window,
                   kappa_MZ_W_mK=diagnostics[window]['kappa_W_mK'], selected_fit=None,
                   tail_warning=diagnostics[window]['tail']['warning'])
    summary['status'] = ('insufficient_effective_origins' if not sufficient_weight else
                         'no_resolved_plateau' if plateau is None else 'plateau_resolved')
    if plateau and sufficient_weight:
        last = plateau['cutoff'] + 1
        if last >= 10:
            summary['fits'], summary['selected_fit'] = fit_models(short[:last], kernel[:last], memory[:last], pref*mean[0])
        rng = np.random.default_rng(args.seed)
        estimates, fitted = [], []
        for _ in range(args.bootstrap):
            indices = rng.integers(len(logs), size=len(logs))
            sample, sample_effective = ensemble_mean(products[indices][:, trusted], logs[indices])
            if sample[0] <= 0 or sample_effective < 2 - 1e-12:
                continue
            try:
                mem, ker, _, block, _ = invert(short, sample, window, start, width, args.kernel_window)
            except ValueError:
                continue
            if block:
                estimates.append(pref*sample[0]/block['G_per_ps'])
                last = block['cutoff'] + 1
                if summary['selected_fit'] and last >= 10:
                    fits, selected = fit_models(short[:last], ker[:last], mem[:last], pref*sample[0])
                    if selected:
                        fitted.append(fits[selected]['kappa_W_mK'])
        for label, values in [('MZ', estimates), ('fit', fitted)]:
            summary['bootstrap_'+label] = dict(accepted=len(values), attempted=args.bootstrap,
                CI95_W_mK=np.percentile(values, [2.5, 97.5]).tolist()
                if len(values) >= max(20, .8*args.bootstrap) else None)
    def padded(values):
        return np.pad(values, (0, len(times)-len(values)), constant_values=np.nan)

    curves = np.column_stack([times, mean, pref*cumulative_trapezoid(mean, times, initial=0),
                              padded(memory), padded(kernel), padded(rebuilt)])
    np.savetxt(str(args.output)+'.csv', curves, delimiter=',', comments='',
               header='time_ps,CJJ_SI,kappa_GK_W_mK,G_per_ps,K_per_ps2,c_reconstructed')
    Path(str(args.output)+'.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    return summary['status']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('current', nargs='+', type=Path, help='one native CSV per independent trajectory')
    operator = parser.add_mutually_exclusive_group(required=True)
    operator.add_argument('--kubo', type=Path, help='seed-keyed Kubo initial operator / sampling density')
    operator.add_argument('--wigner-proxy', action='store_true', help='explicitly approximate initial operator by J(0)')
    parser.add_argument('--plateau', type=float, nargs=3, required=True, metavar=('START_PS','TRUSTED_END_PS','WIDTH_PS'))
    parser.add_argument('--windows', type=int, nargs='+', default=[1],
                        help='odd correlation SG widths; 1 disables smoothing (default); first is primary')
    parser.add_argument('--kernel-window', type=int, default=1,
                        help='odd SG derivative width for kernel diagnostics only; 1 uses midpoint differences')
    parser.add_argument('--bootstrap', type=int, default=0, help='independent-trajectory resamples; use 300-500 for production')
    parser.add_argument('--seed', type=int, default=1, help='bootstrap RNG seed')
    parser.add_argument('--output', type=Path, default=Path('lsc_thermal'), help='prefix for CSV and JSON')
    args = parser.parse_args()
    try:
        status = analyze(args)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.error(str(exc))
    if status != 'plateau_resolved':
        parser.exit(1, f'{status}: no MZ estimate; raw GK and diagnostics written.\n')


if __name__ == '__main__':
    main()
