# -*- coding: utf-8 -*-
import time
import numpy as np

# --- НАСТРОЙКИ ---
URI = "usb:1.1.5"
TARGET_FREQ = int(1400.0e6)       # Частота ожидаемого сигнала
RX_LO_FREQ = TARGET_FREQ + 200_000
RX_BANDWIDTH = int(1e6)           # Частоту дискретизации считываем с платы
RX_GAIN = 55
D_ANT = 0.105                     # м
NUM_SAMPLES = 16384

SEARCH_HZ = 30_000                # Поиск в пределах ±30 кГц от TARGET_FREQ
CAL_THRESHOLD_DB = 25
RX_THRESHOLD_DB = 25
ANGLE_SIGN = 1                   # +1 или -1: проверить на известном направлении справа
ON_TARGET_DEG = 5                 # Допуск индикатора, не гарантия точности
ADC_LIMIT = 2040                  # Предупреждение для сырых 12-битных IQ
C = 299792458.0
WAVELENGTH = C / TARGET_FREQ

def adc_peak(iq):
    # Проверяем I и Q отдельно, а не модуль комплексного отсчёта.
    return max(np.max(np.abs(iq.real)), np.max(np.abs(iq.imag)))

def analyze_samples(rx0, rx1, sample_rate, lo_freq):
    """Фаза, частота кандидата, уровни пика над фоном RX0/RX1 и пики АЦП."""
    n = len(rx0)
    if n != len(rx1) or n == 0:
        raise ValueError("RX0 и RX1 должны иметь одинаковый ненулевой размер")
    peak_adc0, peak_adc1 = adc_peak(rx0), adc_peak(rx1)

    # Удаление DC и окно Ханна.
    win = np.hanning(n)
    fft0 = np.fft.fft((rx0 - np.mean(rx0)) * win)
    fft1 = np.fft.fft((rx1 - np.mean(rx1)) * win)
    freqs = np.fft.fftfreq(n, d=1 / sample_rate)
    rf_freqs = lo_freq + freqs
    mag0 = np.abs(fft0)
    mag1 = np.abs(fft1)

    # Ищем сигнал только около ожидаемой частоты.
    signal_mask = np.abs(rf_freqs - TARGET_FREQ) <= SEARCH_HZ
    # Фон оцениваем в центральной части спектра без DC и целевого сигнала.
    noise_mask = (
        (np.abs(freqs) < min(1e6, sample_rate * 0.4))
        & (np.abs(freqs) > 10_000)
        & ~signal_mask
    )
    if not np.any(signal_mask) or not np.any(noise_mask):
        raise ValueError("Целевая частота или полоса поиска вне диапазона")

    noise0 = max(np.median(mag0[noise_mask]), 1e-12)
    noise1 = max(np.median(mag1[noise_mask]), 1e-12)

    # Один и тот же частотный бин должен быть сильным в обоих RX.
    indices = np.flatnonzero(signal_mask)
    score = np.minimum(mag0[indices] / noise0, mag1[indices] / noise1)
    peak_idx = indices[np.argmax(score)]
    level0 = 20 * np.log10(max(mag0[peak_idx] / noise0, 1e-12))
    level1 = 20 * np.log10(max(mag1[peak_idx] / noise1, 1e-12))
    phi = np.angle(fft0[peak_idx] * np.conj(fft1[peak_idx]))

    # Помогает увидеть, если самая сильная несущая находится вне маски.
    wide_indices = np.flatnonzero(np.abs(freqs) > 10_000)
    wide_peak = rf_freqs[wide_indices[np.argmax(mag0[wide_indices])]]
    return phi, rf_freqs[peak_idx], level0, level1, peak_adc0, peak_adc1, wide_peak

def phase_to_angle(phi, phi_cal):
    delta_phi = np.angle(np.exp(1j * (phi - phi_cal)))
    sin_theta = delta_phi * WAVELENGTH / (2 * np.pi * D_ANT)
    if abs(sin_theta) > 1:
        return None, delta_phi
    return np.degrees(np.arcsin(sin_theta)), delta_phi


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
                                  f"    |    {m[1] / 1e6:.6f} МГц")
        else:
            self.metrics.set_text("")
        self.fig.canvas.draw_idle()

def run():
    import adi
    import matplotlib

    # Inline-графики Spyder — статические; для живого окна нужен GUI backend.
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
        # Не записываем sample_rate: на этой прошивке запись FIR вызывала Errno 22.
        sdr.rx_lo = RX_LO_FREQ
        sdr.rx_rf_bandwidth = RX_BANDWIDTH
        sdr.rx_buffer_size = NUM_SAMPLES
        sdr.gain_control_mode_chan0 = "manual"
        sdr.gain_control_mode_chan1 = "manual"
        sdr.rx_hardwaregain_chan0 = RX_GAIN
        sdr.rx_hardwaregain_chan1 = RX_GAIN

        # Считываем реально применённые настройки.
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

        def get_phase_diff():
            rx0, rx1 = sdr.rx()
            return analyze_samples(rx0, rx1, sample_rate, lo_freq)

        def info(m):
            _, freq, level0, level1, adc0, adc1, wide_peak = m
            return (
                f"Кандидат: {freq / 1e6:.6f} МГц | "
                f"RX0: {level0:5.1f} дБ | RX1: {level1:5.1f} дБ | "
                f"АЦП: {adc0:4.0f}/{adc1:4.0f} | "
                f"Макс. пик RX0: {wide_peak / 1e6:.6f} МГц"
            )

        def is_overload(m):
            return max(m[4], m[5]) >= ADC_LIMIT

        def is_detected(m, threshold):
            return min(m[2], m[3]) >= threshold and not is_overload(m)

        # 2. Калибровка: известный сигнал, угол 0° (перпендикулярно базе).
        input("\nРасположите разрешённый тестовый источник на направлении 0° и нажмите Enter...")
        # Отбрасываем несколько буферов, накопленных во время ожидания.
        for _ in range(5):
            sdr.rx()
        cal_phases = []
        for i in range(15):
            m = get_phase_diff()
            print(f"Калибровка {i + 1:02d}/15 | {info(m)}")
            if is_detected(m, CAL_THRESHOLD_DB):
                cal_phases.append(m[0])
            time.sleep(0.05)

        if len(cal_phases) < 5:
            print("Ошибка калибровки: недостаточно измерений с хорошим сигналом в обоих RX без перегрузки.")
            return

        cal_vector = np.mean(np.exp(1j * np.asarray(cal_phases)))
        consistency = abs(cal_vector)
        if consistency < 0.90:
            print(f"Ошибка калибровки: нестабильная фаза (R={consistency:.2f}).")
            return

        phi_cal = np.angle(cal_vector)
        print(f"Калибровка завершена: {np.degrees(phi_cal):+.1f}° | "
              f"R={consistency:.2f} | Принято {len(cal_phases)}/15\n")

        # 3. Живой график. Измерения без сглаживания, вывод в CMD/Spyder — реже.
        plot = DirectionPlot()
        last_print = -float("inf")
        while plot.is_open():
            tick = time.monotonic()
            m = get_phase_diff()
            angle_deg = None
            if is_overload(m):
                status = "Перегрузка АЦП"
            elif not is_detected(m, RX_THRESHOLD_DB):
                status = "Сигнал не подтверждён"
            else:
                angle_deg, delta_phi = phase_to_angle(m[0], phi_cal)
                status = "Недостоверный угол"
            plot.update(angle_deg, m, status)
            if tick - last_print >= 0.5:
                if angle_deg is None:
                    print(f"{status} | {info(m)}")
                else:
                    print(f"Угол: {plot.sign * angle_deg:+6.1f}° | "
                          f"dPhi: {np.degrees(delta_phi):+6.1f}° | {info(m)}")
                last_print = tick

            # Сохраняем рабочую задержку приёмного цикла (не 0.5 с).
            # GUI-события обрабатываются во время паузы.
            remaining = max(0.001, 0.1 - (time.monotonic() - tick))
            if plot.is_open():
                plot.plt.pause(remaining)
        print("\nОкно закрыто. Пеленгатор остановлен.")
    except KeyboardInterrupt:
        print("\nПеленгатор остановлен.")
    except Exception as e:
        print(f"Ошибка: {type(e).__name__}: {e}")
        raise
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
