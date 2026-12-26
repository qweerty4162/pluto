# -*- coding: utf-8 -*-
"""Графический интерфейс фазового пеленгатора."""
import numpy as np
from phase_df_v2 import ANGLE_SIGN, run as run_algorithm

ON_TARGET_DEG = 5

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

    def pause(self, seconds):
        self.plt.pause(seconds)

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


def run():
    """Проверяем backend, затем запускаем алгоритм с нашим окном."""
    import matplotlib
    backend = str(matplotlib.get_backend()).lower()
    if "inline" in backend or backend == "agg":
        raise RuntimeError(
            "Для живого окна в Spyder сначала выполните %matplotlib qt "
            "в IPython Console, затем запустите файл."
        )
    run_algorithm(plot_factory=DirectionPlot)


if __name__ == "__main__":
    run()
