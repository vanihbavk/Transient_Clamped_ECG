import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from dsp.adaptive_filters import (
    ADAPTING,
    CLAMPED,
    STILL,
    AboulnasrMayyasVSS,
    ClampTrigger,
    FixedStepNLMS,
    HuberNLMS,
    ImuGatedNLMS,
    KwongJohnstonVSS,
    MaskClampedNLMS,
    RLS,
    SetMembershipNLMS,
    TriggerClampedNLMS,
    run_filter,
)
from dsp.gating import (
    depinto_buffered_mask,
    oracle_mask,
    pan_tompkins_buffered_mask,
    pan_tompkins_causal_mask,
    random_burst_mask,
    shifted_peak_mask,
)
from dsp.qrs_detection import PanTompkinsDetector


class TestClampTrigger(unittest.TestCase):
    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            ClampTrigger(mode='invalid_mode')

    def test_strict_ratio_bound(self):
        trig = ClampTrigger(mode='amplitude', theta=3.0, hold=8, alpha=1.0 / 16.0)
        for val in [1e-3, 1.0, 2.0, 100.0, 1e6]:
            trig.reset()
            ratio, clamped = trig.step(val)
            self.assertLessEqual(ratio, 16.0 + 1e-9)
            if val >= 2.0:
                self.assertTrue(clamped)

    def test_hold_duration_exact(self):
        trig = ClampTrigger(mode='amplitude', theta=3.0, hold=8, initial_envelope=0.25)
        _, c0 = trig.step(5.0)
        self.assertTrue(c0)
        clamps = [c0]
        for _ in range(12):
            _, c = trig.step(0.0)
            clamps.append(c)
        self.assertEqual(sum(clamps), 8)
        self.assertEqual(clamps[:8], [True] * 8)
        self.assertEqual(clamps[8:], [False] * 5)

    def test_step_transient_self_extinguishes_within_13_samples(self):
        for mult in (5.0, 100.0, 1000.0):
            trig = ClampTrigger(mode='amplitude', theta=3.0, hold=8, initial_envelope=0.25)
            clamps = [trig.step(0.25 * mult)[1] for _ in range(40)]
            self.assertLessEqual(sum(clamps), 13)
            self.assertFalse(any(clamps[13:]))

    def test_all_trigger_modes_run(self):
        for mode in ('amplitude', 'first_difference', 'curvature'):
            trig = ClampTrigger(mode=mode)
            ratios = [trig.step(x)[0] for x in np.sin(np.linspace(0, 4 * np.pi, 100))]
            self.assertEqual(len(ratios), 100)
            self.assertTrue(all(np.isfinite(ratios)))


class TestAdaptiveFiltersAndGating(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(0)
        n = 500
        t = np.arange(n) / 250.0
        self.clean = np.zeros(n)
        for p in (75, 250, 425):
            self.clean[p - 2:p + 3] += np.array([0.2, 0.7, 1.4, 0.6, 0.1])
        self.x_ref = 0.5 * np.sin(2.0 * np.pi * 2.0 * t) + 0.02 * rng.randn(n)
        self.d = self.clean + 0.8 * self.x_ref
        self.x_imu = np.abs(self.x_ref)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            run_filter(FixedStepNLMS(), np.zeros(20), np.zeros(10), taps=16)

    def test_all_filter_rules_produce_finite_outputs(self):
        mask = oracle_mask([75, 250, 425], len(self.d), fs=250.0)
        rules = [
            FixedStepNLMS(mu=0.002),
            TriggerClampedNLMS(mu=0.002, trigger='amplitude'),
            TriggerClampedNLMS(mu=0.002, trigger='first_difference'),
            TriggerClampedNLMS(mu=0.002, trigger='curvature'),
            MaskClampedNLMS(mask, mu=0.002),
            KwongJohnstonVSS(),
            AboulnasrMayyasVSS(),
            HuberNLMS(mu=0.002, adaptive=False),
            HuberNLMS(mu=0.002, adaptive=True),
            SetMembershipNLMS(),
            ImuGatedNLMS(self.x_imu, mu0=0.002, trigger='amplitude'),
            RLS(lam=0.998),
            RLS(lam=0.998, trigger='amplitude'),
        ]
        for rule in rules:
            e, mu_hist, phase_hist = run_filter(rule, self.d, self.x_ref, taps=16)
            self.assertEqual(len(e), len(self.d))
            self.assertTrue(np.all(np.isfinite(e)))
            self.assertTrue(np.all(np.isfinite(mu_hist)))
            self.assertTrue(set(np.unique(phase_hist)).issubset({CLAMPED, ADAPTING, STILL}))

    def test_gating_masks_and_short_random_burst(self):
        short_mask = random_burst_mask(10, seed=1, duty=0.9, hold=8)
        self.assertEqual(short_mask.shape, (10,))
        self.assertEqual(short_mask.dtype, bool)

        peaks = [75, 250, 425]
        for m in (
            oracle_mask(peaks, len(self.d)),
            shifted_peak_mask(peaks, len(self.d)),
            depinto_buffered_mask(self.d),
            pan_tompkins_buffered_mask(self.d),
            pan_tompkins_causal_mask(self.d),
        ):
            self.assertEqual(m.shape, self.d.shape)
            self.assertEqual(m.dtype, bool)

        det_peaks = PanTompkinsDetector(fs=250.0).detect(self.clean)
        self.assertTrue(len(det_peaks) >= 1)


class TestC99HarnessParity(unittest.TestCase):
    def test_c99_compile_and_python_parity(self):
        prof_dir = REPO_ROOT / 'src' / 'profiling'
        src_c = prof_dir / 'profile_harness.c'
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            (tmp_path / 'docs').mkdir()
            exe_path = tmp_path / 'profile_harness'
            subprocess.run(
                ['gcc', '-O3', '-Wall', '-Wextra', '-Wpedantic', '-std=c99', str(src_c), '-lm', '-o', str(exe_path)],
                check=True,
            )

            rng = np.random.RandomState(123)
            n = 2500
            t = np.arange(n) / 250.0
            d = 0.4 * np.sin(2.0 * np.pi * 1.5 * t) + 0.05 * rng.randn(n)
            for idx in range(100, n, 250):
                d[idx:idx + 5] += np.array([0.3, 1.2, 1.8, 0.8, -0.2])
            x_ref = 0.35 * np.sin(2.0 * np.pi * 1.5 * t + 0.1) + 0.02 * rng.randn(n)

            e_py, _, _ = run_filter(
                TriggerClampedNLMS(mu=0.002, trigger='amplitude', theta=3.0, hold=8),
                d,
                x_ref,
                taps=16,
            )

            in_bin = tmp_path / 'in.bin'
            ref_bin = tmp_path / 'ref.bin'
            np.column_stack([d, x_ref]).astype(np.float64).tofile(in_bin)
            e_py.astype(np.float64).tofile(ref_bin)

            subprocess.run([str(exe_path), str(in_bin), str(ref_bin)], cwd=str(tmp_path), check=True, capture_output=True)
            res = json.loads((tmp_path / 'docs' / 'profiling_results.json').read_text())

            self.assertTrue(res['ring_buffer_o1'])
            self.assertTrue(res['recursive_energy_verified'])
            self.assertTrue(res['q15_bitshift_verified'])
            self.assertLess(res['qext_1khz_max_error'], res['q15_1khz_naive_max_error'])
            self.assertEqual(res['real_parity_samples'], n)
            self.assertLess(res['real_parity_max_abs_diff'], 1e-4)
            self.assertLess(res['real_parity_rmse'], 1e-5)


if __name__ == '__main__':
    unittest.main()
