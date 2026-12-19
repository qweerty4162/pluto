# -*- coding: utf-8 -*-
import time
from collections import deque
from typing import NamedTuple

import numpy as np

# --- НАСТРОЙКИ ---
URI = "usb:1.1.5"
TARGET_FREQ = int(1400.0e6)
RX_LO_FREQ = TARGET_FREQ + 200_000
RX_BANDWIDTH = int(1e6)
RX_GAIN = 55
D_ANT = 0.105
NUM_SAMPLES = 16384
C = 299792458.0
WAVELENGTH = C / TARGET_FREQ

SEARCH_HZ = 30_000          # Поиск при калибровке
TRACK_HZ = 3_000            # Узкая полоса вокруг найденной несущей
CAL_THRESHOLD_DB = 25
RX_THRESHOLD_DB = 25
ADC_LIMIT = 2040
SEGMENTS = 4                # Проверяем фазу в четырёх частях IQ-буфера
MIN_BUFFER_R = 0.95
CAL_COUNT = 20              # Требуем непрерывный стабильный участок
CAL_TIMEOUT_S = 30
CAL_MIN_R = 0.99
CAL_MAX_DRIFT_DEG = 8.0      # Разница фаз между первой и второй половиной
CAL_MAX_SPREAD_HZ = 1_500
FILTER_COUNT = 5
FILTER_MIN_COUNT = 3
FILTER_MIN_R = 0.98
FILTER_MAX_RESIDUAL_DEG = 24.0
RX_INTERVAL_S = 0.1
PRINT_INTERVAL_S = 0.5
ANGLE_SIGN = 1
ON_TARGET_DEG = 5


class Measurement(NamedTuple):
    phi: float
    freq: float
    level0: float
    level1: float
    adc0: float
    adc1: float
    wide_peak: float
    buffer_r: float


class Calibration(NamedTuple):
    phi: float
    freq: float
    r: float


def wrap(phi):
    return np.angle(np.exp(1j * phi))


def circular_stats(phases):
    vector = np.mean(np.exp(1j * np.asarray(phases)))
    return float(np.angle(vector)), float(abs(vector))


def adc_peak(iq):
    return max(np.max(np.abs(iq.real)), np.max(np.abs(iq.imag)))


def analyze_samples(rx0, rx1, sample_rate, lo_freq, locked_freq=None):
    """Ищет общий спектральный пик и оценивает фазу в нескольких подблоках."""
    rx0 = np.asarray(rx0)
    rx1 = np.asarray(rx1)
    n = len(rx0)
    if rx0.ndim != 1 or rx1.ndim != 1 or n != len(rx1) or n < SEGMENTS * 16:
        raise ValueError("Нужны два одномерных IQ-буфера одинакового размера")
    if not np.all(np.isfinite(rx0)) or not np.all(np.isfinite(rx1)):
        raise ValueError("IQ-буфер содержит NaN или Inf")

    adc0, adc1 = adc_peak(rx0), adc_peak(rx1)
    x0 = rx0 - np.mean(rx0)
    x1 = rx1 - np.mean(rx1)
    win = np.hanning(n)
    fft0 = np.fft.fft(x0 * win)
    fft1 = np.fft.fft(x1 * win)
    freqs = np.fft.fftfreq(n, d=1 / sample_rate)
    rf_freqs = lo_freq + freqs
    mag0 = np.abs(fft0)
    mag1 = np.abs(fft1)

    broad_mask = np.abs(rf_freqs - TARGET_FREQ) <= SEARCH_HZ
    signal_mask = broad_mask.copy()
    if locked_freq is not None:
        signal_mask &= np.abs(rf_freqs - locked_freq) <= TRACK_HZ
    # Фон всегда оцениваем вне полной полосы поиска, включая режим слежения.
    noise_mask = (
        (np.abs(freqs) < min(1e6, sample_rate * 0.4))
        & (np.abs(freqs) > 10_000)
        & ~broad_mask
    )
    if not np.any(signal_mask) or not np.any(noise_mask):
        raise ValueError("Целевая частота или полоса поиска вне диапазона")
    noise0 = max(np.median(mag0[noise_mask]), 1e-12)
    noise1 = max(np.median(mag1[noise_mask]), 1e-12)
    indices = np.flatnonzero(signal_mask)
    score = np.minimum(mag0[indices] / noise0, mag1[indices] / noise1)
    peak_idx = indices[np.argmax(score)]
    level0 = 20 * np.log10(max(mag0[peak_idx] / noise0, 1e-12))
    level1 = 20 * np.log10(max(mag1[peak_idx] / noise1, 1e-12))

    # Когерентная оценка тона на выбранном FFT-бине в каждой четверти буфера.
    # Общий временной сдвиг фазы сокращается в z0 * conj(z1).
    length = n // SEGMENTS
    kernel = np.hanning(length) * np.exp(
        -2j * np.pi * freqs[peak_idx] * np.arange(length) / sample_rate
    )
    z0 = x0[:length * SEGMENTS].reshape(SEGMENTS, length) @ kernel
    z1 = x1[:length * SEGMENTS].reshape(SEGMENTS, length) @ kernel
    cross = z0 * np.conj(z1)
    if np.any(np.abs(cross) < 1e-12):
        phi, buffer_r = 0.0, 0.0
    else:
        phi, buffer_r = circular_stats(np.angle(cross))

    wide_indices = np.flatnonzero(np.abs(freqs) > 10_000)
    wide_peak = rf_freqs[wide_indices[np.argmax(mag0[wide_indices])]]
    return Measurement(phi, rf_freqs[peak_idx], level0, level1,
                       adc0, adc1, wide_peak, buffer_r)


def rejection_reason(m, threshold):
    if max(m.adc0, m.adc1) >= ADC_LIMIT:
        return "Перегрузка АЦП"
    if min(m.level0, m.level1) < threshold:
        return "Слабый сигнал в RX0/RX1"
    if m.buffer_r < MIN_BUFFER_R:
        return "Нестабильная фаза в буфере"
    return None


class CalibrationWindow:
    """Скользящее окно непрерывных достоверных измерений."""
    def __init__(self):
        self.samples = deque(maxlen=CAL_COUNT)
        self.r = 0.0
        self.drift_deg = 0.0

    @property
    def locked_freq(self):
        if not self.samples:
            return None
        return float(np.median([m.freq for m in self.samples]))

    def add(self, m):
        if rejection_reason(m, CAL_THRESHOLD_DB):
            self.samples.clear()
            self.r = 0.0
            self.drift_deg = 0.0
            return None
        if self.samples and abs(m.freq - self.locked_freq) > CAL_MAX_SPREAD_HZ:
            self.samples.clear()
        self.samples.append(m)
        phases = np.asarray([x.phi for x in self.samples])
        phi, self.r = circular_stats(phases)
        if len(self.samples) < CAL_COUNT:
            return None
        half = len(phases) // 2
        left, _ = circular_stats(phases[:half])
        right, _ = circular_stats(phases[half:])
        self.drift_deg = abs(float(np.degrees(wrap(right - left))))
        spread = np.ptp([x.freq for x in self.samples])
        max_residual = np.max(np.abs(np.degrees(wrap(phases - phi))))
        if (self.r < CAL_MIN_R or self.drift_deg > CAL_MAX_DRIFT_DEG
                or spread > CAL_MAX_SPREAD_HZ or max_residual > 20):
            return None
        return Calibration(phi, self.locked_freq, self.r)


class PhaseFilter:
    """Отбрасывает сомнительные измерения, усредняет только согласованные фазы."""
    def __init__(self):
        self.phases = deque(maxlen=FILTER_COUNT)
        self.r = 0.0

    def add(self, m):
        reason = rejection_reason(m, RX_THRESHOLD_DB)
        if reason:
            self.phases.clear()
            self.r = 0.0
            return None, reason
        self.phases.append(m.phi)
        if len(self.phases) < FILTER_MIN_COUNT:
            return None, "Накопление измерений"
        phi, self.r = circular_stats(self.phases)
        residual = np.max(np.abs(np.degrees(wrap(np.asarray(self.phases) - phi))))
        if self.r < FILTER_MIN_R or residual > FILTER_MAX_RESIDUAL_DEG:
            return None, "Нестабильная фаза"
        return phi, None


def phase_to_angle(phi, phi_cal):
    delta_phi = wrap(phi - phi_cal)
    sin_theta = delta_phi * WAVELENGTH / (2 * np.pi * D_ANT)
    if abs(sin_theta) > 1:
        return None, delta_phi
    return np.degrees(np.arcsin(sin_theta)), delta_phi


def info(m):
    return (
        f"Кандидат: {m.freq / 1e6:.6f} МГц | "
        f"RX0: {m.level0:5.1f} дБ | RX1: {m.level1:5.1f} дБ | "
        f"R буфера: {m.buffer_r:.3f} | "
        f"АЦП: {m.adc0:4.0f}/{m.adc1:4.0f} | "
        f"Макс. пик RX0: {m.wide_peak / 1e6:.6f} МГц"
    )



class DirectionPlot:
    """Живой индикатор переднего сектора фазового пеленгатора."""

    def __init__(self):
        import matplotlib.pyplot as plt
        self.plt = plt
        self.sign = ANGLE_SIGN
        self.bg = "#101820"
        self.text = "#e7edf4"
        self.muted = "#a3b2c2"
        self.green = "#51e1a3"
        self.orange = "#ffba62"
        plt.ion()
        self.fig = plt.figure(figsize=(7.6, 5.7), facecolor=self.bg)
        manager = self.fig.canvas.manager
        if manager is not None:
            manager.set_window_title("Фазовый пеленгатор")
        self.ax = self.fig.add_axes([0.08, 0.18, 0.84, 0.56], facecolor=self.bg)
        self.ax.set_aspect("equal")
        self.ax.set_xlim(-1.25, 1.25)
        self.ax.set_ylim(-0.15, 1.19)
        self.ax.axis("off")

        theta = np.deg2rad(np.linspace(-90, 90, 361))
        for radius in (0.33, 0.66, 1.0):
            self.ax.plot(radius * np.sin(theta), radius * np.cos(theta),
                         color="#344656", linewidth=1.1)

        # Узкий сектор означает заданный допуск по углу.
        zone = np.deg2rad(np.linspace(-ON_TARGET_DEG, ON_TARGET_DEG, 41))
        self.ax.fill(np.r_[0, np.sin(zone), 0],
                     np.r_[0, np.cos(zone), 0],
                     color=self.green, alpha=0.16, linewidth=0)

        for deg in (-90, -60, -30, 0, 30, 60, 90):
            t = np.deg2rad(deg)
            self.ax.plot([0, np.sin(t)], [0, np.cos(t)],
                         color="#526675" if deg == 0 else "#293845",
                         linewidth=1.1, linestyle="--")
            label = "0°" if deg == 0 else f"{deg:+d}°"
            self.ax.text(1.13 * np.sin(t), 1.12 * np.cos(t),
                         label, color=self.muted, fontsize=11,
                         ha="center", va="center")

        # Горизонтальная линия — ось антенной базы.
        self.ax.plot([-1, 1], [0, 0], color="#8494a2", linewidth=2)
        self.ax.scatter([-0.96, 0.96], [0, 0], color="#8494a2", s=32, zorder=4)
        self.ax.text(0, -0.07, "Линия антенн", color=self.muted, fontsize=10,
                     ha="center", va="center")
        self.ax.scatter([0], [0], color=self.text, s=35, zorder=5)

        self.ray, = self.ax.plot([], [], color=self.orange, linewidth=3.8,
                                 marker="o", markevery=[1], markersize=8,
                                 solid_capstyle="round", zorder=6)
        self.angle_text = self.fig.text(0.5, 0.92, "—", color=self.text,
                                       ha="center", va="center",
                                       fontsize=36, fontweight="bold")
        self.status_text = self.fig.text(0.5, 0.81, "Ожидание сигнала",
                                        color=self.muted, ha="center", va="center",
                                        fontsize=15, fontweight="bold")
        self.metrics = self.fig.text(0.5, 0.115, "", color=self.text,
                                     ha="center", fontsize=10)
        self.footer = self.fig.text(
            0.5, 0.042,
            "Передняя полусфера  •  заднее направление неоднозначно\n"
            "I — изменить знак   |   Q — выход",
            color=self.muted, ha="center", fontsize=9
        )
        self.fig.canvas.mpl_connect("key_press_event", self._key)
        plt.show(block=False)

    def _key(self, event):
        if event.key and event.key.lower() == "i":
            self.sign *= -1
            print(f"Знак направления: {self.sign:+d}")
        elif event.key and event.key.lower() == "q":
            self.close()

    def is_open(self):
        return self.plt.fignum_exists(self.fig.number)

    def close(self):
        self.plt.close(self.fig)

    def update(self, angle, m=None, message=None):
        """angle — исходный угол, None — нет достоверного измерения."""
        if angle is None:
            self.ray.set_visible(False)
            self.angle_text.set_text("—")
            self.angle_text.set_color(self.muted)
            self.status_text.set_text(message or "Нет сигнала")
            self.status_text.set_color(self.muted)
        else:
            angle = self.sign * float(angle)
            t = np.deg2rad(angle)
            color = self.green if abs(angle) <= ON_TARGET_DEG else self.orange
            self.ray.set_data([0, np.sin(t)], [0, np.cos(t)])
            self.ray.set_color(color)
            self.ray.set_visible(True)
            self.angle_text.set_text(f"{angle:+.1f}°")
            self.angle_text.set_color(color)
            if abs(angle) <= ON_TARGET_DEG:
                status = "В ЦЕЛЕВОМ СЕКТОРЕ"
            else:
                direction = "ВПРАВО" if angle > 0 else "ВЛЕВО"
                status = f"ПОВЕРНИТЕ БАЗУ {direction} НА {abs(angle):.1f}°"
            self.status_text.set_text(status)
            self.status_text.set_color(color)

        if m is not None:
            self.metrics.set_text(f"RX0  {m[2]:.1f} дБ    |    RX1  {m[3]:.1f} дБ"
                                  f"    |    {m[1] / 1e6:.6f} МГц    |    R={m.buffer_r:.2f}")
        else:
            self.metrics.set_text("")
        self.fig.canvas.draw_idle()

def run(visual=True):
    import adi

    if visual:
        import matplotlib
        backend = str(matplotlib.get_backend()).lower()
        if "inline" in backend or backend == "agg":
            raise RuntimeError(
                "Для живого окна в Spyder сначала выполните %matplotlib qt "
                "в IPython Console, затем запустите файл."
            )

    sdr = None
    plot = None
    try:
        print(f"Подключение к Pluto+ по адресу {URI}...")
        sdr = adi.ad9361(uri=URI)
        sdr.rx_enabled_channels = [0, 1]
        # Не записываем sample_rate: на Tezuka запись FIR вызывала Errno 22.
        sdr.rx_lo = RX_LO_FREQ
        sdr.rx_rf_bandwidth = RX_BANDWIDTH
        sdr.rx_buffer_size = NUM_SAMPLES
        sdr.gain_control_mode_chan0 = "manual"
        sdr.gain_control_mode_chan1 = "manual"
        sdr.rx_hardwaregain_chan0 = RX_GAIN
        sdr.rx_hardwaregain_chan1 = RX_GAIN

        sample_rate = int(sdr.sample_rate)
        lo_freq = int(sdr.rx_lo)
        print(f"RX LO: {lo_freq / 1e6:.6f} МГц | Fs: {sample_rate / 1e6:.3f} Мвыб/с")
        print(f"Цель: {TARGET_FREQ / 1e6:.6f} МГц | Поиск ±{SEARCH_HZ / 1e3:.0f} кГц")
        time.sleep(0.2)
        for _ in range(5):
            data = sdr.rx()
        if len(data) != 2 or any(len(ch) != NUM_SAMPLES for ch in data):
            raise RuntimeError("Не получены два IQ-буфера ожидаемого размера")
        print(f"RX0: {len(data[0])} | RX1: {len(data[1])} отсчётов")

        def measure(locked_freq=None):
            rx0, rx1 = sdr.rx()
            return analyze_samples(rx0, rx1, sample_rate, lo_freq, locked_freq)

        input("\nРасположите разрешённый тестовый источник на 0°, "
              "зафиксируйте оборудование и нажмите Enter...")
        for _ in range(5):
            sdr.rx()
        cal_window = CalibrationWindow()
        deadline = time.monotonic() + CAL_TIMEOUT_S
        last_print = -float("inf")
        calibration = None

        # Калибровка завершается только после достаточно длинного стабильного окна.
        while time.monotonic() < deadline:
            tick = time.monotonic()
            m = measure(cal_window.locked_freq)
            calibration = cal_window.add(m)
            if calibration is not None:
                break
            if tick - last_print >= PRINT_INTERVAL_S:
                print(f"Калибровка {len(cal_window.samples):02d}/{CAL_COUNT} | "
                      f"R={cal_window.r:.3f} | "
                      f"дрейф={cal_window.drift_deg:.1f}° | {info(m)}")
                last_print = tick
            time.sleep(max(0.001, RX_INTERVAL_S - (time.monotonic() - tick)))

        if calibration is None:
            print("Калибровка не пройдена: за отведённое время не получен "
                  "непрерывный стабильный участок. Проверьте RX и повторите тест.")
            return

        print(f"Калибровка завершена: {np.degrees(calibration.phi):+.1f}° | "
              f"R={calibration.r:.3f} | "
              f"Несущая: {calibration.freq / 1e6:.6f} МГц | "
              f"Слежение ±{TRACK_HZ / 1e3:.0f} кГц\n")

        phase_filter = PhaseFilter()
        plot = DirectionPlot() if visual else None
        last_print = -float("inf")
        while plot is None or plot.is_open():
            tick = time.monotonic()
            # После калибровки не переключаемся на иной пик в широкой полосе.
            m = measure(calibration.freq)
            phi, status = phase_filter.add(m)
            angle_deg = None
            if phi is not None:
                angle_deg, delta_phi = phase_to_angle(phi, calibration.phi)
                if angle_deg is None:
                    status = "Недостоверный угол"
            if plot is not None:
                plot.update(angle_deg, m, status)
            if tick - last_print >= PRINT_INTERVAL_S:
                if angle_deg is None:
                    print(f"{status} | R окна: {phase_filter.r:.3f} | {info(m)}")
                else:
                    sign = plot.sign if plot is not None else ANGLE_SIGN
                    print(f"Угол: {sign * angle_deg:+6.1f}° | "
                          f"dPhi: {np.degrees(delta_phi):+6.1f}° | "
                          f"R окна: {phase_filter.r:.3f} | {info(m)}")
                last_print = tick
            remaining = max(0.001, RX_INTERVAL_S - (time.monotonic() - tick))
            if plot is None:
                time.sleep(remaining)
            elif plot.is_open():
                plot.plt.pause(remaining)
        print("\nОкно закрыто. Пеленгатор остановлен.")
    except KeyboardInterrupt:
        print("\nПеленгатор остановлен.")
    finally:
        if plot is not None:
            plot.close()
        if sdr is not None:
            try:
                sdr.rx_destroy_buffer()
            except Exception as e:
                print(f"Не удалось освободить RX-буфер: {e}")


if __name__ == "__main__":
    run()
