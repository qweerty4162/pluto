# -*- coding: utf-8 -*-
import time
import numpy as np
import iio
print(iio.scan_contexts())
# --- НАСТРОЙКИ ---
URI = "usb:1.1.5"
TARGET_FREQ = int(1400.0e6)       # Частота ожидаемого сигнала
RX_LO_FREQ = TARGET_FREQ + 200_000
SAMPLE_RATE = int(3e6)
RX_GAIN = 55
D_ANT = 0.105                     # м
NUM_SAMPLES = 16384

SEARCH_HZ = 30_000                # Поиск в пределах ±30 кГц от TARGET_FREQ
CAL_THRESHOLD_DB = 15
RX_THRESHOLD_DB = 12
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

def run():
    import adi

    sdr = None
    try:
        print(f"Подключение к Pluto+ по адресу {URI}...")
        sdr = adi.ad9361(uri=URI)
        sdr.rx_enabled_channels = [0, 1]
        # sdr.sample_rate = SAMPLE_RATE
        sdr.rx_lo = RX_LO_FREQ
        sdr.rx_rf_bandwidth = int(1e6)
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

        # 3. Основной цикл пеленгации без сглаживания.
        while True:
            m = get_phase_diff()
            if is_overload(m):
                print(f"Возможная перегрузка АЦП | {info(m)}")
            elif not is_detected(m, RX_THRESHOLD_DB):
                print(f"Сигнал не подтверждён обоими RX | {info(m)}")
            else:
                angle_deg, delta_phi = phase_to_angle(m[0], phi_cal)
                if angle_deg is None:
                    print(f"Недостоверный угол | dPhi: {np.degrees(delta_phi):+.1f}° | {info(m)}")
                else:
                    print(f"Угол: {angle_deg:+6.1f}° | dPhi: {np.degrees(delta_phi):+6.1f}° | {info(m)}")
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nПеленгатор остановлен.")
    except Exception as e:
        print(f"Ошибка: {type(e).__name__}: {e}")
        raise
    finally:
        if sdr is not None:
            try:
                sdr.rx_destroy_buffer()
            except Exception as e:
                print(f"Не удалось освободить RX-буфер: {e}")

if __name__ == "__main__":
    run()
