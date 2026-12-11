import os
import subprocess
import sys
import tempfile

import numpy as np
import scipy.signal as signal
import wfdb
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from benchmarks.common import (
    BODY_COUPLING,
    CODEBASE_DIR,
    DATA_DIR,
    EVAL_SLICE,
    FS,
    RECORDS,
    SEGMENT_LEN,
    TAPS,
    artifact_scale,
    input_snr,
    iter_trials,
    load_ecg_record,
    load_ecg_records,
    load_motion_artifact,
    trial_metrics,
    write_json,
)
from dsp.adaptive_filters import (
    CLAMPED,
    ClampTrigger,
    FixedStepNLMS,
    TriggerClampedNLMS,
    run_filter,
)
from dsp.qrs_detection import PanTompkinsDetector


class ParamTriggerClampedNLMS(TriggerClampedNLMS):
    def __init__(self, mu=0.002, mu_min=1e-4, trigger='amplitude', theta=3.0, hold=8, alpha=1.0 / 16.0):
        super().__init__(mu=mu, mu_min=mu_min, trigger=trigger, theta=theta, hold=hold)
        self.trigger = ClampTrigger(mode=trigger, theta=theta, hold=hold, alpha=alpha)


def run_theta_hold_grid(records, coupled, x_ref):
    thetas = [2.0, 2.5, 3.0, 3.5, 4.0]
    holds = [4, 6, 8, 10, 12, 16]
    trials = list(iter_trials(records, coupled, x_ref, snr_db=0.0))
    grid = {}
    for th in thetas:
        th_key = f'{th:.1f}'
        grid[th_key] = {}
        for h in holds:
            dsnr, rho, mae, rqrs, duty = [], [], [], [], []
            for trial in trials:
                rule = ParamTriggerClampedNLMS(mu=0.002, theta=th, hold=h, alpha=1.0 / 16.0)
                e_out, _, ph = run_filter(rule, trial.d, trial.x_ref, taps=TAPS)
                m = trial_metrics(trial.clean, e_out, trial.r_peaks)
                dsnr.append(float(m['snr_out'] - trial.snr_in))
                rho.append(m['rho_r'])
                mae.append(m['mae_r'])
                rqrs.append(m['r_qrs'])
                duty.append(float(np.mean(ph[EVAL_SLICE] == CLAMPED) * 100.0))
            grid[th_key][str(h)] = {
                'theta_amp': th,
                'hold_samples': h,
                'hold_ms': float(h / FS * 1000.0),
                'delta_snr_mean': float(np.mean(dsnr)),
                'delta_snr_std': float(np.std(dsnr)),
                'rho_r_mean': float(np.mean(rho)),
                'mae_r_mean': float(np.mean(mae)),
                'r_qrs_mean': float(np.mean(rqrs)),
                'duty_mean': float(np.mean(duty)),
            }
    return grid


def _classify_beat(sym):
    if sym == 'N':
        return 'Normal'
    if sym == 'V':
        return 'PVC'
    return 'Other'


def run_beat_stratification_and_twave_audit(records, coupled, x_ref):
    trials = list(iter_trials(records, coupled, x_ref, snr_db=0.0))
    algos = {
        'raw': None,
        'plain_nlms': lambda: FixedStepNLMS(mu=0.002),
        'fast_nlms': lambda: FixedStepNLMS(mu=0.02),
        'clamped_nlms': lambda: TriggerClampedNLMS(mu=0.002, trigger='amplitude', theta=3.0, hold=8),
    }

    classes = ['Normal', 'PVC', 'Other']
    per_class = {
        c: {a: {'rho': [], 'mae': [], 'r_qrs': [], 'triggered': 0, 'total': 0} for a in algos}
        for c in classes
    }
    rec_focus = {
        rec_id: {
            c: {a: {'rho': [], 'mae': [], 'r_qrs': [], 'triggered': 0, 'total': 0} for a in algos}
            for c in ['Normal', 'PVC']
        }
        for rec_id in ['106', '215']
    }

    total_clamped_samples = 0
    twave_clamped_samples = 0
    total_twave_samples = 0
    twave_snr_plain = []
    twave_snr_clamped = []

    for trial in trials:
        outputs = {}
        clamp_mask = None
        for a_key, make_rule in algos.items():
            if make_rule is None:
                outputs[a_key] = trial.d.copy()
            else:
                e_out, _, ph = run_filter(make_rule(), trial.d, trial.x_ref, taps=TAPS)
                outputs[a_key] = e_out
                if a_key == 'clamped_nlms':
                    clamp_mask = (ph == CLAMPED)

        # Beat-type stratification inside EVAL_SLICE
        for p, sym in zip(trial.r_peaks, trial.beat_symbols):
            if not (EVAL_SLICE.start <= p < EVAL_SLICE.stop):
                continue
            b_cls = _classify_beat(sym)
            lo, hi = max(0, p - 3), min(len(trial.clean), p + 4)
            apex = lo + int(np.argmax(np.abs(trial.clean[lo:hi])))
            ref_val = trial.clean[apex]
            q_lo, q_hi = max(0, p - 9), min(len(trial.clean), p + 10)
            cs = trial.clean[q_lo:q_hi]
            trig_hit = bool(np.any(clamp_mask[max(0, p - 3):min(SEGMENT_LEN, p + 5)]))

            for a_key, est in outputs.items():
                bucket = per_class[b_cls][a_key]
                bucket['total'] += 1
                if a_key == 'clamped_nlms' and trig_hit:
                    bucket['triggered'] += 1
                if abs(ref_val) > 0.1:
                    val = est[apex]
                    bucket['rho'].append(float(val / ref_val * 100.0))
                    bucket['mae'].append(float(abs(val - ref_val) / abs(ref_val) * 100.0))
                es = est[q_lo:q_hi]
                if np.std(cs) > 1e-6 and np.std(es) > 1e-6:
                    bucket['r_qrs'].append(float(np.corrcoef(cs, es)[0, 1]))

                if trial.record in rec_focus and b_cls in ('Normal', 'PVC'):
                    rb = rec_focus[trial.record][b_cls][a_key]
                    rb['total'] += 1
                    if a_key == 'clamped_nlms' and trig_hit:
                        rb['triggered'] += 1
                    if abs(ref_val) > 0.1:
                        val = est[apex]
                        rb['rho'].append(float(val / ref_val * 100.0))
                        rb['mae'].append(float(abs(val - ref_val) / abs(ref_val) * 100.0))
                    if np.std(cs) > 1e-6 and np.std(es) > 1e-6:
                        rb['r_qrs'].append(float(np.corrcoef(cs, es)[0, 1]))

        # T-wave false-clamp audit (+140 ms to +400 ms post-R, excluding +-8 samples around any R-peak)
        qrs_excl = np.zeros(SEGMENT_LEN, dtype=bool)
        tw_zone = np.zeros(SEGMENT_LEN, dtype=bool)
        s_off = int(0.14 * FS)
        e_off = int(0.40 * FS)
        for p in trial.r_peaks:
            qrs_excl[max(0, p - 8):min(SEGMENT_LEN, p + 9)] = True
            tw_zone[min(SEGMENT_LEN, p + s_off):min(SEGMENT_LEN, p + e_off)] = True
        tw_zone &= (~qrs_excl)

        tw_ev = tw_zone[EVAL_SLICE]
        cl_ev = clamp_mask[EVAL_SLICE]
        total_clamped_samples += int(np.sum(cl_ev))
        twave_clamped_samples += int(np.sum(cl_ev & tw_ev))
        total_twave_samples += int(np.sum(tw_ev))

        if np.sum(tw_ev) > 50:
            c_tw = trial.clean[EVAL_SLICE][tw_ev]
            p_sig = float(np.sum(c_tw ** 2)) + 1e-12
            err_pl = outputs['plain_nlms'][EVAL_SLICE][tw_ev] - c_tw
            err_cl = outputs['clamped_nlms'][EVAL_SLICE][tw_ev] - c_tw
            twave_snr_plain.append(float(10.0 * np.log10(p_sig / (float(np.sum(err_pl ** 2)) + 1e-12))))
            twave_snr_clamped.append(float(10.0 * np.log10(p_sig / (float(np.sum(err_cl ** 2)) + 1e-12))))

    def summarize_bucket(b):
        return {
            'count': b['total'],
            'trigger_recall_pct': float(b['triggered'] / b['total'] * 100.0) if b['total'] else 0.0,
            'rho_r_mean': float(np.mean(b['rho'])) if b['rho'] else 0.0,
            'rho_r_std': float(np.std(b['rho'])) if b['rho'] else 0.0,
            'mae_r_mean': float(np.mean(b['mae'])) if b['mae'] else 0.0,
            'mae_r_std': float(np.std(b['mae'])) if b['mae'] else 0.0,
            'r_qrs_mean': float(np.mean(b['r_qrs'])) if b['r_qrs'] else 0.0,
        }

    summary_classes = {
        c: {a: summarize_bucket(per_class[c][a]) for a in algos}
        for c in classes
    }
    summary_records = {
        r_id: {
            c: {a: summarize_bucket(rec_focus[r_id][c][a]) for a in algos}
            for c in ['Normal', 'PVC']
        }
        for r_id in ['106', '215']
    }

    return {
        'classes': summary_classes,
        'focus_records': summary_records,
        'twave_audit': {
            'pct_clamped_in_twave_of_all_clamps': float(twave_clamped_samples / max(1, total_clamped_samples) * 100.0),
            'twave_zone_clamp_duty_pct': float(twave_clamped_samples / max(1, total_twave_samples) * 100.0),
            'twave_snr_plain_mean': float(np.mean(twave_snr_plain)),
            'twave_snr_clamped_mean': float(np.mean(twave_snr_clamped)),
            'twave_snr_gain_db': float(np.mean(twave_snr_clamped) - np.mean(twave_snr_plain)),
        },
    }


def run_step_and_impulse_tests(records, coupled, x_ref):
    # 1. Exact pure step-transient bound verification
    step_lockout = {}
    for mult in [5.0, 10.0, 100.0, 1000.0]:
        trig = ClampTrigger(mode='amplitude', theta=3.0, hold=8, initial_envelope=0.25)
        sig = np.full(100, 0.25 * mult)
        triggered_samples = 0
        clamped_samples = 0
        for val in sig:
            ratio, is_c = trig.step(val)
            if ratio >= 3.0:
                triggered_samples += 1
            if is_c:
                clamped_samples += 1
        step_lockout[f'{int(mult)}x'] = {
            'triggered_samples': triggered_samples,
            'total_clamped_samples': clamped_samples,
            'total_lockout_ms': float(clamped_samples / FS * 1000.0),
        }

    # 2. MIT-BIH + NSTDB + synthetic step & repetitive impulse stress tests
    trials = list(iter_trials(records, coupled, x_ref, snr_db=0.0))
    regimes = [
        ('step_5x_unreferenced', 'step', 0.0, False),
        ('pop_10s_unreferenced', 'impulse', 0.1, False),
        ('imp_2hz_unreferenced', 'impulse', 2.0, False),
        ('imp_5hz_unreferenced', 'impulse', 5.0, False),
        ('imp_15hz_unreferenced', 'impulse', 15.0, False),
        ('imp_31hz_unreferenced', 'impulse', 31.25, False),
        ('imp_5hz_coupled', 'impulse', 5.0, True),
        ('imp_15hz_coupled', 'impulse', 15.0, True),
    ]

    out = {'pure_step_lockout': step_lockout, 'regimes': {}}
    for key, kind, rate_hz, is_coupled in regimes:
        plain_snr, clamp_snr = [], []
        plain_rho, clamp_rho = [], []
        clamp_duty = []
        for trial in trials:
            rms_s = float(np.sqrt(np.mean(trial.clean ** 2)))
            amp = 5.0 * rms_s
            transient_ref = np.zeros(SEGMENT_LEN)
            if kind == 'step':
                transient_ref[int(20.0 * FS):int(30.0 * FS)] = amp
            else:
                period = max(1, int(round(FS / rate_hz)))
                transient_ref[int(3.0 * FS)::period] = amp

            if is_coupled:
                c_tr = signal.lfilter(BODY_COUPLING, 1.0, transient_ref)
                d_test = trial.d + c_tr
                x_test = trial.x_ref + transient_ref
                snr_in_test = input_snr(trial.clean, trial.artifact + c_tr)
            else:
                d_test = trial.d + transient_ref
                x_test = trial.x_ref
                snr_in_test = input_snr(trial.clean, trial.artifact + transient_ref)

            e_p, _, _ = run_filter(FixedStepNLMS(mu=0.002), d_test, x_test, taps=TAPS)
            m_p = trial_metrics(trial.clean, e_p, trial.r_peaks)
            plain_snr.append(float(m_p['snr_out'] - snr_in_test))
            plain_rho.append(m_p['rho_r'])

            e_c, _, ph_c = run_filter(TriggerClampedNLMS(mu=0.002, trigger='amplitude', theta=3.0, hold=8), d_test, x_test, taps=TAPS)
            m_c = trial_metrics(trial.clean, e_c, trial.r_peaks)
            clamp_snr.append(float(m_c['snr_out'] - snr_in_test))
            clamp_rho.append(m_c['rho_r'])
            clamp_duty.append(float(np.mean(ph_c[EVAL_SLICE] == CLAMPED) * 100.0))

        out['regimes'][key] = {
            'plain_delta_snr_mean': float(np.mean(plain_snr)),
            'clamped_delta_snr_mean': float(np.mean(clamp_snr)),
            'delta_snr_gain': float(np.mean(clamp_snr) - np.mean(plain_snr)),
            'plain_rho_r_mean': float(np.mean(plain_rho)),
            'clamped_rho_r_mean': float(np.mean(clamp_rho)),
            'clamp_duty_mean': float(np.mean(clamp_duty)),
        }
    return out


def run_sampling_rate_scaling_test():
    # Evaluate 14 segments (2 per MIT-BIH record) across fs in {125, 250, 500, 1000} Hz
    configs = [
        (125.0, 3, 4),
        (250.0, 4, 8),
        (500.0, 5, 16),
        (1000.0, 6, 32),
    ]
    base_coupled, base_xref = load_motion_artifact(fs=250.0)
    results = {}

    for fs_target, shift_k, hold_n in configs:
        lam_env = 2.0 ** (-shift_k)
        taps_n = int(round(0.064 * fs_target))
        theta_matched = 45.0 / (13.0 + (2.0 ** (5 - shift_k)))
        seg_len = int(60.0 * fs_target)
        eval_sl = slice(int(2.0 * fs_target), seg_len)
        ratio_up = int(round(fs_target))
        ratio_dn = 250

        recs = load_ecg_records(fs=fs_target)
        if fs_target == 250.0:
            coupled_fs = base_coupled
            xref_fs = base_xref
        else:
            coupled_fs = signal.resample_poly(base_coupled[:14 * SEGMENT_LEN + 250], ratio_up, ratio_dn)
            xref_fs = signal.resample_poly(base_xref[:14 * SEGMENT_LEN + 250], ratio_up, ratio_dn)

        plain_snr, fixed_th_snr, matched_th_snr = [], [], []
        fixed_th_rho, matched_th_rho = [], []
        fixed_th_duty, matched_th_duty = [], []

        for trial_idx in range(14):
            r_id = RECORDS[trial_idx % len(RECORDS)]
            ecg, r_peaks, _ = recs[r_id]
            ecg_start = (trial_idx // len(RECORDS)) * seg_len * 3 + int(4.0 * fs_target)
            noise_start = trial_idx * seg_len
            clean = ecg[ecg_start:ecg_start + seg_len]
            sub_peaks = [p - ecg_start for p in r_peaks if ecg_start <= p < ecg_start + seg_len]
            c_seg = coupled_fs[noise_start:noise_start + seg_len]
            x_seg = xref_fs[noise_start:noise_start + seg_len]
            art = c_seg * artifact_scale(clean, c_seg, 0.0)
            d = clean + art
            snr_in = input_snr(clean, art, eval_slice=eval_sl)

            e_p, _, _ = run_filter(FixedStepNLMS(mu=0.002), d, x_seg, taps=taps_n)
            m_p = trial_metrics(clean, e_p, sub_peaks, eval_slice=eval_sl)
            plain_snr.append(float(m_p['snr_out'] - snr_in))

            e_f, _, ph_f = run_filter(
                ParamTriggerClampedNLMS(mu=0.002, theta=3.0, hold=hold_n, alpha=lam_env),
                d, x_seg, taps=taps_n,
            )
            m_f = trial_metrics(clean, e_f, sub_peaks, eval_slice=eval_sl)
            fixed_th_snr.append(float(m_f['snr_out'] - snr_in))
            fixed_th_rho.append(m_f['rho_r'])
            fixed_th_duty.append(float(np.mean(ph_f[eval_sl] == CLAMPED) * 100.0))

            e_m, _, ph_m = run_filter(
                ParamTriggerClampedNLMS(mu=0.002, theta=theta_matched, hold=hold_n, alpha=lam_env),
                d, x_seg, taps=taps_n,
            )
            m_m = trial_metrics(clean, e_m, sub_peaks, eval_slice=eval_sl)
            matched_th_snr.append(float(m_m['snr_out'] - snr_in))
            matched_th_rho.append(m_m['rho_r'])
            matched_th_duty.append(float(np.mean(ph_m[eval_sl] == CLAMPED) * 100.0))

        results[str(int(fs_target))] = {
            'fs_hz': int(fs_target),
            'shift_k': shift_k,
            'lambda_env': lam_env,
            'hold_samples': hold_n,
            'taps': taps_n,
            'theta_matched': float(theta_matched),
            'plain_delta_snr_mean': float(np.mean(plain_snr)),
            'fixed_theta3_delta_snr_mean': float(np.mean(fixed_th_snr)),
            'fixed_theta3_rho_r_mean': float(np.mean(fixed_th_rho)),
            'fixed_theta3_duty_mean': float(np.mean(fixed_th_duty)),
            'matched_theta_delta_snr_mean': float(np.mean(matched_th_snr)),
            'matched_theta_rho_r_mean': float(np.mean(matched_th_rho)),
            'matched_theta_duty_mean': float(np.mean(matched_th_duty)),
        }
    return results


def _band_power(sig, fs, f_lo, f_hi):
    freqs, psd = signal.welch(sig, fs=fs, nperseg=min(len(sig), 1024))
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    return float(np.trapezoid(psd[mask], freqs[mask])) if hasattr(np, 'trapezoid') else float(np.trapz(psd[mask], freqs[mask]))


def run_real_world_senssmarttech_validation():
    sens_dir = DATA_DIR / 'senssmarttech'
    sens_dir.mkdir(parents=True, exist_ok=True)
    try:
        all_ecg = [r for r in wfdb.get_record_list('senssmarttech') if r.endswith('_ecg')]
    except Exception:
        local_ecg = sorted(sens_dir.glob('*_ecg.hea'))
        if not local_ecg:
            raise
        all_ecg = [p.stem for p in local_ecg]

    # Group by subject and pick first 15 subjects, selecting each subject's recording with highest ACC motion std
    by_sub = {}
    for r in all_ecg:
        base = r.replace('WFDB/', '').replace('_ecg', '')
        sub = base.split('_')[0]
        by_sub.setdefault(sub, []).append(base)

    chosen_records = []
    sub_ids = sorted(by_sub.keys(), key=lambda x: int(x) if x.isdigit() else 999)[:15]
    for sub in sub_ids:
        best_base = None
        best_std = -1.0
        for base in by_sub[sub][:4]:
            acc_hea = sens_dir / f'{base}_acc.hea'
            if not acc_hea.exists():
                wfdb.dl_database('senssmarttech/WFDB', str(sens_dir), records=[f'{base}_acc', f'{base}_ecg'])
            rec_a = wfdb.rdrecord(str(sens_dir / f'{base}_acc'))
            s_std = float(np.std(rec_a.p_signal[:, 0]))
            if s_std > best_std:
                best_std = s_std
                best_base = base
        if best_base is not None:
            chosen_records.append(best_base)

    detector = PanTompkinsDetector(fs=FS)
    summary_lists = {
        'raw': {'motion_pow': [], 'qrs_pow': [], 'r_amp_ratio_vs_raw': []},
        'plain_002': {'motion_pow': [], 'qrs_pow': [], 'r_amp_ratio_vs_raw': []},
        'fast_02': {'motion_pow': [], 'qrs_pow': [], 'r_amp_ratio_vs_raw': []},
        'clamped_002': {'motion_pow': [], 'qrs_pow': [], 'r_amp_ratio_vs_raw': [], 'duty': []},
        'clamped_005': {'motion_pow': [], 'qrs_pow': [], 'r_amp_ratio_vs_raw': [], 'duty': []},
        'clamped_02': {'motion_pow': [], 'qrs_pow': [], 'r_amp_ratio_vs_raw': [], 'duty': []},
    }

    b_ecg, a_ecg = signal.butter(2, 0.5 / (0.5 * FS), btype='high')
    b_acc, a_acc = signal.butter(2, [0.2 / (0.5 * FS), 8.0 / (0.5 * FS)], btype='band')
    eval_sl = slice(int(2.0 * FS), None)

    used_records = []
    for base in chosen_records:
        rec_e = wfdb.rdrecord(str(sens_dir / f'{base}_ecg'))
        rec_a = wfdb.rdrecord(str(sens_dir / f'{base}_acc'))
        # Resample 1000 Hz -> 250 Hz (factor 1/4)
        ecg_raw = signal.resample_poly(rec_e.p_signal[:, 1], 1, 4)
        acc_raw = signal.resample_poly(rec_a.p_signal[:, 0], 1, 4)
        n_min = min(len(ecg_raw), len(acc_raw))
        ecg_hp = signal.filtfilt(b_ecg, a_ecg, ecg_raw[:n_min])
        acc_bp = signal.filtfilt(b_acc, a_acc, acc_raw[:n_min])
        acc_norm = acc_bp / (np.std(acc_bp) + 1e-12)

        peaks = detector.detect(ecg_hp)
        peaks = [int(p) for p in peaks if int(2.0 * FS) <= p < n_min - 5]
        if len(peaks) < 10:
            continue
        used_records.append(base)

        e_plain, _, _ = run_filter(FixedStepNLMS(mu=0.002), ecg_hp, acc_norm, taps=TAPS)
        e_fast, _, _ = run_filter(FixedStepNLMS(mu=0.02), ecg_hp, acc_norm, taps=TAPS)
        e_c002, _, ph_c002 = run_filter(TriggerClampedNLMS(mu=0.002, trigger='amplitude', theta=3.0, hold=8), ecg_hp, acc_norm, taps=TAPS)
        e_c005, _, ph_c005 = run_filter(TriggerClampedNLMS(mu=0.005, trigger='amplitude', theta=3.0, hold=8), ecg_hp, acc_norm, taps=TAPS)
        e_c02, _, ph_c02 = run_filter(TriggerClampedNLMS(mu=0.02, trigger='amplitude', theta=3.0, hold=8), ecg_hp, acc_norm, taps=TAPS)

        sig_map = {
            'raw': ecg_hp,
            'plain_002': e_plain,
            'fast_02': e_fast,
            'clamped_002': e_c002,
            'clamped_005': e_c005,
            'clamped_02': e_c02,
        }

        raw_peaks_vals = []
        for p in peaks:
            lo, hi = max(0, p - 3), min(n_min, p + 4)
            apex = lo + int(np.argmax(np.abs(ecg_hp[lo:hi])))
            raw_peaks_vals.append((apex, ecg_hp[apex]))

        for k, sig in sig_map.items():
            seg = sig[eval_sl]
            summary_lists[k]['motion_pow'].append(_band_power(seg, FS, 0.5, 5.0))
            summary_lists[k]['qrs_pow'].append(_band_power(seg, FS, 10.0, 25.0))
            ratios = [sig[ax] / rv * 100.0 for ax, rv in raw_peaks_vals if abs(rv) > 0.05]
            summary_lists[k]['r_amp_ratio_vs_raw'].append(float(np.mean(ratios)) if ratios else 100.0)
        summary_lists['clamped_002']['duty'].append(float(np.mean(ph_c002[eval_sl] == CLAMPED) * 100.0))
        summary_lists['clamped_005']['duty'].append(float(np.mean(ph_c005[eval_sl] == CLAMPED) * 100.0))
        summary_lists['clamped_02']['duty'].append(float(np.mean(ph_c02[eval_sl] == CLAMPED) * 100.0))

    raw_mp = np.array(summary_lists['raw']['motion_pow'])
    raw_qp = np.array(summary_lists['raw']['qrs_pow'])

    res = {'n_records': len(used_records), 'records': used_records, 'methods': {}}
    for k, d_lists in summary_lists.items():
        mp = np.array(d_lists['motion_pow'])
        qp = np.array(d_lists['qrs_pow'])
        motion_atten_db = 10.0 * np.log10((raw_mp + 1e-12) / (mp + 1e-12))
        qrs_retain_pct = (qp / (raw_qp + 1e-12)) * 100.0
        entry = {
            'motion_band_atten_db_mean': float(np.mean(motion_atten_db)),
            'motion_band_atten_db_std': float(np.std(motion_atten_db)),
            'qrs_band_retain_pct_mean': float(np.mean(qrs_retain_pct)),
            'r_amp_vs_raw_pct_mean': float(np.mean(d_lists['r_amp_ratio_vs_raw'])),
            'r_amp_vs_raw_pct_std': float(np.std(d_lists['r_amp_ratio_vs_raw'])),
        }
        if 'duty' in d_lists:
            entry['clamp_duty_pct_mean'] = float(np.mean(d_lists['duty']))
            entry['clamp_duty_pct_std'] = float(np.std(d_lists['duty']))
        res['methods'][k] = entry

    _, p_r_fast_vs_clamp = wilcoxon(summary_lists['clamped_002']['r_amp_ratio_vs_raw'], summary_lists['fast_02']['r_amp_ratio_vs_raw'])
    _, p_r_matched02 = wilcoxon(summary_lists['clamped_02']['r_amp_ratio_vs_raw'], summary_lists['fast_02']['r_amp_ratio_vs_raw'])
    _, p_r_matched002 = wilcoxon(summary_lists['clamped_002']['r_amp_ratio_vs_raw'], summary_lists['plain_002']['r_amp_ratio_vs_raw'])
    res['wilcoxon_r_amp_clamped002_vs_fast02'] = float(p_r_fast_vs_clamp)
    res['wilcoxon_r_amp_clamped02_vs_fast02'] = float(p_r_matched02)
    res['wilcoxon_r_amp_clamped002_vs_plain002'] = float(p_r_matched002)
    return res


def run_c99_real_parity_export():
    clean_100, _, _ = load_ecg_record('100', fs=FS, max_seconds=60.0)
    art_100, ref_100 = load_motion_artifact(fs=FS, max_samples=SEGMENT_LEN)
    d_100 = clean_100 + art_100 * artifact_scale(clean_100, art_100, 0.0)
    e_py, _, _ = run_filter(TriggerClampedNLMS(mu=0.002, trigger='amplitude', theta=3.0, hold=8), d_100, ref_100, taps=TAPS)

    prof_dir = CODEBASE_DIR / 'src' / 'profiling'
    harness_bin = prof_dir / 'profile_harness'
    harness_src = prof_dir / 'profile_harness.c'
    if not harness_bin.exists() or harness_src.stat().st_mtime > harness_bin.stat().st_mtime:
        subprocess.run(['make', '-C', str(prof_dir)], check=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = os.path.abspath(tmpdir)
        in_bin = os.path.join(tmp_path, 'parity_in.bin')
        ref_bin = os.path.join(tmp_path, 'parity_ref.bin')
        np.column_stack([d_100, ref_100]).astype(np.float64).tofile(in_bin)
        e_py.astype(np.float64).tofile(ref_bin)
        subprocess.run([str(harness_bin), in_bin, ref_bin], cwd=str(CODEBASE_DIR), check=True)


def main():
    coupled, x_ref = load_motion_artifact(fs=FS)
    records = load_ecg_records(fs=FS)

    payload = {
        'theta_hold_grid': run_theta_hold_grid(records, coupled, x_ref),
        'beat_stratification': run_beat_stratification_and_twave_audit(records, coupled, x_ref),
        'step_impulse_tests': run_step_and_impulse_tests(records, coupled, x_ref),
        'sampling_rate_scaling': run_sampling_rate_scaling_test(),
        'real_world_senssmarttech': run_real_world_senssmarttech_validation(),
    }
    write_json('extended_validation_results.json', payload)
    run_c99_real_parity_export()


if __name__ == '__main__':
    main()
