"""Software-only checks. Run: python -m unittest -v test_phase_df"""
import unittest
from unittest.mock import patch
import numpy as np
import phase_df_visual as p


class DirectionFinderTests(unittest.TestCase):
    def setUp(self):
        self.fs = 2_500_000
        self.t = np.arange(p.NUM_SAMPLES) / self.fs
        self.rng = np.random.default_rng(42)
        self.freq = p.TARGET_FREQ - 11_000

    def noise(self):
        return self.rng.normal(size=len(self.t)) + 1j * self.rng.normal(size=len(self.t))

    def tone(self, freq):
        return np.exp(2j * np.pi * (freq - p.RX_LO_FREQ) * self.t)

    def m(self, phi=0.0, freq=None, level0=40, level1=40, r=1, adc0=100):
        f = self.freq if freq is None else freq
        return p.Measurement(phi, f, level0, level1, adc0, 100, f, r)

    def test_tone_phase_and_frequency(self):
        s = self.tone(self.freq)
        m = p.analyze_samples(100*s + 40 + self.noise(),
                              15*s*np.exp(-0.7j) + 60j + self.noise(),
                              self.fs, p.RX_LO_FREQ)
        self.assertLess(abs(m.freq-self.freq), self.fs/p.NUM_SAMPLES)
        self.assertAlmostEqual(m.phi, .7, delta=.02)
        self.assertGreater(m.buffer_r, .99)
        self.assertIsNone(p.rejection_reason(m, p.RX_THRESHOLD_DB))

    def test_lock_keeps_original_tone(self):
        original = self.tone(self.freq)
        other = self.tone(p.TARGET_FREQ)
        rx0 = 20*original + 150*other + self.noise()
        rx1 = 20*original*np.exp(-.4j) + 150*other*np.exp(1j) + self.noise()
        broad = p.analyze_samples(rx0, rx1, self.fs, p.RX_LO_FREQ)
        locked = p.analyze_samples(rx0, rx1, self.fs, p.RX_LO_FREQ, self.freq)
        self.assertLess(abs(broad.freq-p.TARGET_FREQ), 200)
        self.assertLess(abs(locked.freq-self.freq), 200)
        self.assertAlmostEqual(locked.phi, .4, delta=.03)

    def test_lock_does_not_follow_other_signal_when_target_lost(self):
        other = 80*self.tone(p.TARGET_FREQ)
        m = p.analyze_samples(other+self.noise(), other+self.noise(),
                              self.fs, p.RX_LO_FREQ, self.freq)
        self.assertLess(abs(m.freq-self.freq), p.TRACK_HZ)
        self.assertIsNotNone(p.rejection_reason(m, p.RX_THRESHOLD_DB))

    def test_one_channel_missing(self):
        m = p.analyze_samples(100*self.tone(self.freq)+self.noise(), self.noise(),
                              self.fs, p.RX_LO_FREQ)
        self.assertIsNotNone(p.rejection_reason(m, p.RX_THRESHOLD_DB))

    def test_inconsistent_phase_buffer(self):
        s = self.tone(self.freq)
        offsets = np.repeat([0, np.pi/2, 0, np.pi/2], p.NUM_SAMPLES//4)
        m = p.analyze_samples(100*s+self.noise(), 100*s*np.exp(1j*offsets)+self.noise(),
                              self.fs, p.RX_LO_FREQ)
        self.assertLess(m.buffer_r, p.MIN_BUFFER_R)
        self.assertIsNotNone(p.rejection_reason(m, p.RX_THRESHOLD_DB))

    def test_calibration_consecutive_and_wrap(self):
        w = p.CalibrationWindow()
        for i in range(p.CAL_COUNT-1):
            self.assertIsNone(w.add(self.m(phi=3.13)))
        self.assertIsNone(w.add(self.m(level1=10)))
        self.assertEqual(len(w.samples), 0)
        for i in range(p.CAL_COUNT):
            cal = w.add(self.m(phi=(-3.13 if i % 2 else 3.13)))
        self.assertIsNotNone(cal)
        self.assertAlmostEqual(abs(cal.phi), np.pi, delta=.02)
        self.assertGreater(cal.r, .99)

    def test_calibration_drift_rejected(self):
        w = p.CalibrationWindow()
        for phi in np.linspace(0, .35, p.CAL_COUNT):
            result = w.add(self.m(phi=phi))
        self.assertIsNone(result)
        self.assertGreater(w.drift_deg, p.CAL_MAX_DRIFT_DEG)

    def test_phase_filter_rejects_jumps_and_hides_on_loss(self):
        f = p.PhaseFilter()
        for _ in range(p.FILTER_COUNT):
            phi, status = f.add(self.m(phi=.2))
        self.assertAlmostEqual(phi, .2)
        phi, status = f.add(self.m(phi=2.3))
        self.assertIsNone(phi)
        self.assertIn("Нестабильная", status)
        phi, status = f.add(self.m(level0=12))
        self.assertIsNone(phi)
        self.assertEqual(len(f.phases), 0)
        for _ in range(p.FILTER_MIN_COUNT-1):
            self.assertIsNone(f.add(self.m(phi=.7))[0])
        self.assertAlmostEqual(f.add(self.m(phi=.7))[0], .7)

    def test_sub_bin_frequency_estimate(self):
        # A non-bin-centered tone: interpolated estimate is closer than an FFT bin.
        frequency = p.TARGET_FREQ - 10963.5
        tone = self.tone(frequency)
        m = p.analyze_samples(100*tone+self.noise(), 40*tone+self.noise(),
                              self.fs, p.RX_LO_FREQ)
        self.assertLess(abs(m.freq-frequency), self.fs/p.NUM_SAMPLES/4)

    def test_tracking_follows_moving_phase_without_old_window_lag(self):
        f = p.PhaseFilter()
        values = np.deg2rad([0, 0, 0, 15, 30, 45, 60, 75])
        for i, phase in enumerate(values):
            phi, status = f.add(self.m(phi=phase), timestamp=i * .025)
        self.assertIsNone(status)
        self.assertEqual(f.mode, "движение")
        self.assertAlmostEqual(phi, values[-1], delta=np.deg2rad(2))

    def test_jump_requires_consistent_follow_up_and_gap_resets(self):
        f = p.PhaseFilter()
        for i in range(5):
            phi, status = f.add(self.m(phi=0), timestamp=i * .025)
        self.assertIsNone(status)
        self.assertIsNone(f.add(self.m(phi=1.5), timestamp=.125)[0])
        f.add(self.m(phi=1.5), timestamp=.15)
        phi, status = f.add(self.m(phi=1.5), timestamp=.175)
        self.assertIsNone(status)
        self.assertAlmostEqual(phi, 1.5, delta=.01)
        self.assertIsNone(f.add(self.m(phi=1.5), timestamp=.7)[0])

    def test_empirical_calibration_corrects_stable_bias_and_interpolates(self):
        zero = 2.8
        angles = [-60, -30, 0, 30, 60]
        # Example nonlinear response: physical angle differs from ideal phase model.
        deltas = np.deg2rad([-138, -80, 0, 76, 145])
        points = {angle:p.wrap(zero+delta) for angle,delta in zip(angles,deltas)}
        model = p.AngleModel(zero, points)
        for angle, phase in points.items():
            estimated, _ = model.estimate(phase)
            self.assertAlmostEqual(estimated, angle, delta=1e-8)
        m, _ = model.estimate(p.wrap(zero+np.deg2rad(38)))
        self.assertAlmostEqual(m, 15, delta=1e-8)
        self.assertIsNone(model.estimate(p.wrap(zero+np.deg2rad(160)))[0])

    def test_empirical_calibration_handles_reversed_sign(self):
        zero = -2.9
        model = p.AngleModel(zero, {-60:p.wrap(zero+2.4), 0:zero,
                                    60:p.wrap(zero-2.4)})
        self.assertAlmostEqual(model.estimate(p.wrap(zero-1.2))[0], 30, delta=1e-8)

    def test_empirical_calibration_rejects_nonmonotonic_data(self):
        with self.assertRaises(ValueError):
            p.AngleModel(0, {-60:-2, -30:.2, 0:0, 30:.8, 60:2})

    def test_angle_math(self):
        phi_cal = 3.0
        for angle in (-80, -45, 0, 30, 80):
            phase = 2*np.pi*p.D_ANT/p.WAVELENGTH*np.sin(np.deg2rad(angle))
            result, _ = p.phase_to_angle(p.wrap(phi_cal+phase), phi_cal)
            self.assertAlmostEqual(result, angle, delta=1e-8)
        self.assertIsNone(p.phase_to_angle(np.pi, 0)[0])


if __name__ == "__main__":
    unittest.main()
