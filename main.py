import sys
import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf

# Исправление кракозябр в консоли Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

# =========================================================
# ОБЩИЕ НАСТРОЙКИ
# =========================================================
fs = 16000          # Частота дискретизации, Гц
dur = 2.0           # Длительность сигнала, сек
t = np.arange(int(fs * dur)) / fs

fm = 5.0            # Частота модуляции, Гц (тремоло и вибрато)
m_depth = 0.6       # Глубина модуляции для тремоло

def plot_spectrum(sig, title, color, ax_time, ax_freq, xlim=(300, 600)):
    """Вспомогательная функция для отрисовки осциллограммы и спектра"""
    # Осциллограмма (первые 0.3 сек)
    ax_time.plot(t, sig, color=color, linewidth=0.8)
    ax_time.set_xlim(0, 0.3)
    ax_time.set_title(f'{title} — осциллограмма')
    ax_time.grid(alpha=0.4)
    ax_time.set_ylabel('Амплитуда')

    # Спектр (БПФ)
    N = 8192
    w = np.hanning(N)
    X = np.fft.rfft(sig[:N] * w)
    f = np.fft.rfftfreq(N, 1/fs)
    A = 2 * np.abs(X) / np.sum(w)
    S_db = 20 * np.log10(A + 1e-12)

    ax_freq.plot(f, S_db, color=color, linewidth=0.8)
    ax_freq.set_xlim(xlim)
    ax_freq.set_ylim(-100, 5)
    ax_freq.set_title(f'{title} — спектр')
    ax_freq.grid(alpha=0.4)
    ax_freq.set_ylabel('дБ')
    ax_freq.set_xlabel('Частота, Гц')

# =========================================================
# ЧАСТЬ 1: ТОН (эталонный сигнал для проверки теории)
# =========================================================
print("Генерация сигналов (ТОН)...")
tone = 0.7 * np.sin(2 * np.pi * 440 * t)

# 1. Тремоло (АМ)
tremolo = tone * (1 + m_depth * np.cos(2 * np.pi * fm * t))

# 2. Кольцевая модуляция (АМ без несущей)
ring = tone * np.cos(2 * np.pi * fm * t)

# 3. Вибрато (ЧМ через переменную задержку)
# Задержка меняется от 8.5 мс до 11.5 мс (d0 +/- depth)
d0 = 0.010 * fs           # 10 мс
depth = 0.0015 * fs       # +/- 1.5 мс
n = np.arange(len(tone))
# Индекс чтения с учетом синусоидальной задержки
idx = n - (d0 + depth * np.sin(2 * np.pi * fm * n / fs))
# Интерполяция для получения дробных индексов
vibrato = np.interp(idx, np.arange(len(tone)), tone)

# Отрисовка
fig1, axs1 = plt.subplots(4, 2, figsize=(14, 10))
fig1.suptitle('Вариант 16. Часть 1: Тон (440 Гц)', fontsize=16)

plot_spectrum(tone,    'Исходный тон', 'black',     axs1[0, 0], axs1[0, 1])
plot_spectrum(tremolo, 'Тремоло',      'tab:blue',  axs1[1, 0], axs1[1, 1])
plot_spectrum(ring,    'Кольцевая',    'tab:green', axs1[2, 0], axs1[2, 1])
plot_spectrum(vibrato, 'Вибрато',      'tab:red',   axs1[3, 0], axs1[3, 1])

plt.tight_layout()
plt.savefig('variant16_tone.png', dpi=120)
print("Графики для тона сохранены в 'variant16_tone.png'")

# Вывод теории в консоль
def get_level_db(sig, freq):
    N = 8192
    w = np.hanning(N)
    X = np.fft.rfft(sig[:N] * w)
    f = np.fft.rfftfreq(N, 1/fs)
    A = 2 * np.abs(X) / np.sum(w)
    S_db = 20 * np.log10(A + 1e-12)
    return S_db[np.argmin(np.abs(f - freq))]

print("\n--- Сравнение с теорией (для тона 440 Гц) ---")
print(f"Тремоло (m={m_depth}):")
print(f"  Несущая (440 Гц): {get_level_db(tremolo, 440):.1f} дБ")
print(f"  Боковая (445 Гц): {get_level_db(tremolo, 445):.1f} дБ")
print(f"  Теория для боковой: -10.5 дБ от несущей")
print(f"Кольцевая модуляция:")
print(f"  Несущая (440 Гц): {get_level_db(ring, 440):.1f} дБ (должна быть очень тихой)")
print(f"  Боковая (445 Гц): {get_level_db(ring, 445):.1f} дБ")
print(f"Вибрато:")
print(f"  Несущая (440 Гц): {get_level_db(vibrato, 440):.1f} дБ")
print(f"  Боковая (445 Гц): {get_level_db(vibrato, 445):.1f} дБ")

# Сохранение аудиофайлов (чтобы можно было послушать)
sf.write('tone_original.wav', tone.astype(np.float32), fs)
sf.write('tone_tremolo.wav', tremolo.astype(np.float32), fs)
sf.write('tone_ring.wav', ring.astype(np.float32), fs)
sf.write('tone_vibrato.wav', vibrato.astype(np.float32), fs)
print("\nАудиофайлы сохранены в папке с кодом.")

# =========================================================
# ЧАСТЬ 2: РЕЧЬ (имитация голоса)
# =========================================================
print("\nГенерация сигналов (РЕЧЬ)...")
# Синтез гласного звука (основной тон 120 Гц + обертоны)
f0 = 120.0
speech = sum((1.0 / k) * np.sin(2 * np.pi * f0 * k * t) for k in range(1, 8))
speech = speech / np.max(np.abs(speech)) * 0.8  # Нормализация

# Применяем те же эффекты к "речи"
tremolo_s = speech * (1 + m_depth * np.cos(2 * np.pi * fm * t))
ring_s = speech * np.cos(2 * np.pi * fm * t)
idx_s = n - (d0 + depth * np.sin(2 * np.pi * fm * n / fs))
vibrato_s = np.interp(idx_s, np.arange(len(speech)), speech)

# Отрисовка спектрограмм (STFT) для речи
fig2, axs2 = plt.subplots(4, 1, figsize=(10, 10), sharex=True, sharey=True)
fig2.suptitle('Вариант 16. Часть 2: Спектрограммы речи', fontsize=16)

signals_s = [speech, tremolo_s, ring_s, vibrato_s]
titles_s = ['Исходная речь', 'Тремоло (АМ)', 'Кольцевая модуляция', 'Вибрато (ЧМ)']
colors_s = ['black', 'tab:blue', 'tab:green', 'tab:red']

from scipy import signal as scipy_signal

for i, (s, ttl, c) in enumerate(zip(signals_s, titles_s, colors_s)):
    f_s, t_s, Z = scipy_signal.stft(s, fs, window='hann', nperseg=512, noverlap=256)
    Z_db = 20 * np.log10(np.abs(Z) + 1e-12)
    # Рисуем спектрограмму
    im = axs2[i].pcolormesh(t_s, f_s, Z_db, shading='gouraud', cmap='inferno', vmin=-100, vmax=0)
    axs2[i].set_title(ttl)
    axs2[i].set_ylabel('Частота, Гц')
    axs2[i].set_ylim(0, 3000) # Ограничиваем частоты для наглядности

axs2[-1].set_xlabel('Время, с')
fig2.colorbar(im, ax=axs2.ravel().tolist(), label='Уровень, дБ')
plt.savefig('variant16_speech.png', dpi=120)
print("Спектрограммы речи сохранены в 'variant16_speech.png'")

# Сохранение аудиофайлов речи
sf.write('speech_original.wav', speech.astype(np.float32), fs)
sf.write('speech_tremolo.wav', tremolo_s.astype(np.float32), fs)
sf.write('speech_ring.wav', ring_s.astype(np.float32), fs)
sf.write('speech_vibrato.wav', vibrato_s.astype(np.float32), fs)

print("\nГотово! Все графики и аудиофайлы сохранены в папке с кодом.")
# Показываем графики на экране
plt.show()