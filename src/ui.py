import tkinter as tk
from tkinter import messagebox, ttk

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy.signal import spectrogram

from src.dataset import build_dataset
from src.generator import AMPLITUDE_RANGES, generate_uzdg_signal
from src.inference import load_model, predict
from src.train import train_model

MODEL_PATH = "models/uzdg_model.pth"


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("УЗДГ + ИИ")
        self.geometry("1250x850")

        self.model = None
        self.signal = None

        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill=tk.BOTH, expand=True)

        self.create_analysis_tab()
        self.create_training_tab()

    def create_analysis_tab(self):
        tab = ttk.Frame(self.tabs)
        self.tabs.add(tab, text="Анализ сигнала")

        self.feed = tk.StringVar(value="Грубый корм")

        ctrl = ttk.Frame(tab)
        ctrl.pack(pady=10)

        ttk.Combobox(
            ctrl,
            values=list(AMPLITUDE_RANGES.keys()),
            textvariable=self.feed,
            state="readonly",
        ).grid(row=0, column=0, padx=5)

        ttk.Button(ctrl, text="Сгенерировать", command=self.gen).grid(
            row=0, column=1, padx=5
        )
        ttk.Button(ctrl, text="Загрузить модель", command=self.load).grid(
            row=0, column=2, padx=5
        )
        ttk.Button(ctrl, text="Распознать", command=self.infer).grid(
            row=0, column=3, padx=5
        )

        self.fig1, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(9, 6))
        self.canvas1 = FigureCanvasTkAgg(self.fig1, master=tab)
        self.canvas1.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def create_training_tab(self):
        tab = ttk.Frame(self.tabs)
        self.tabs.add(tab, text="Обучение ИИ")

        ttk.Label(tab, text="Амплитудные диапазоны классов", font=("Arial", 14)).pack(
            pady=5
        )

        for feed, (a1, a2) in AMPLITUDE_RANGES.items():
            ttk.Label(tab, text=f"{feed}: {a1} – {a2}").pack()

        self.fig2, (self.ax_sig, self.ax_hist) = plt.subplots(2, 1, figsize=(9, 6))
        self.canvas2 = FigureCanvasTkAgg(self.fig2, master=tab)
        self.canvas2.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        ttk.Button(
            tab, text="Показать обучающие данные", command=self.show_training
        ).pack(pady=5)
        ttk.Button(tab, text="Обучить модель", command=self.train).pack(pady=5)

    def gen(self):
        t, self.signal, _ = generate_uzdg_signal(self.feed.get())
        self.ax1.clear()
        self.ax1.plot(t, self.signal)
        self.ax1.set_title("Амплитуда УЗДГ")

        self.ax2.clear()
        f, ts, Sxx = spectrogram(self.signal, fs=1000)
        self.ax2.pcolormesh(ts, f, Sxx, shading="gouraud")
        self.ax2.set_title("Спектрограмма")

        self.canvas1.draw()

    def show_training(self):
        _, _, meta = build_dataset(samples=50)
        self.ax_sig.clear()
        self.ax_hist.clear()

        for feed in AMPLITUDE_RANGES.keys():
            amps = [m["amplitude"] for m in meta if m["feed"] == feed]
            sigs = [m["signal"] for m in meta if m["feed"] == feed]

            for s in sigs[:10]:
                self.ax_sig.plot(s, alpha=0.4)

            self.ax_hist.hist(amps, bins=20, alpha=0.6, label=feed)

        self.ax_sig.set_title("Сигналы обучения (по классам)")
        self.ax_hist.set_title("Распределение амплитуд по классам")
        self.ax_hist.legend()
        self.canvas2.draw()

    def train(self):
        self.model = train_model(MODEL_PATH)
        messagebox.showinfo("Готово", "Модель обучена")

    def load(self):
        self.model = load_model(MODEL_PATH)
        messagebox.showinfo("Готово", "Модель загружена")

    def infer(self):
        if self.model is None or self.signal is None:
            return
        label, prob = predict(self.model, self.signal)
        messagebox.showinfo("Результат", f"{label}\nВероятность: {prob:.2f}")
