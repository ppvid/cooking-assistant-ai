#!/usr/bin/env python3
"""죠리 목소리의 '갈라짐'(쉰 소리) 줄이기: 목소리 배음 사이에 낀 거친 성분만 줄인다.

모음처럼 음높이가 있는 구간에서 음높이(f0)를 찾고, 그 정수배(배음) 자리는 그대로 두고 배음 사이 주파수만 깎는다.
자음·쉬는 구간(음높이 없음)은 건드리지 않는다. 음높이가 빠르게 바뀌는 곳과 4.5kHz 위는 약하게 처리해 금속성 소리를 막는다.

  python jori_harmonic.py 입력.wav 출력.wav [--depth -8]
"""
import argparse

import librosa
import numpy as np
from scipy import ndimage, signal

N_FFT, HOP = 2048, 256


def harmonic_enhance(x, sr, depth_db=-8.0, full_hz=3000.0, stop_hz=4500.0):
    """depth_db: 배음 사이를 깎는 깊이(음수, 클수록 세게)."""
    floor = 10 ** (depth_db / 20)
    x16 = librosa.resample(x, orig_sr=sr, target_sr=16000)
    f0, voiced, _ = librosa.pyin(x16, fmin=100, fmax=700, sr=16000, frame_length=1024, hop_length=HOP * 16000 // sr)
    _, _, Z = signal.stft(x, sr, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary="even", padded=True)
    frames = Z.shape[1]
    f0 = np.interp(np.arange(frames), np.arange(len(f0)), np.nan_to_num(f0, nan=0.0))
    voiced = np.interp(np.arange(frames), np.arange(len(voiced)), voiced.astype(float)) > 0.5
    freqs = np.fft.rfftfreq(N_FFT, 1 / sr)

    # 음높이가 빨리 변하는 프레임(긴 창에서 배음이 번진다)은 약하게
    logf = np.log(np.maximum(f0, 1.0))
    slope = np.abs(np.gradient(logf))
    steady = np.clip(1 - (slope - 0.01) / 0.03, 0, 1)
    # 주파수가 높을수록 약하게(full_hz까지 온전히, stop_hz에서 0)
    band = np.clip((stop_hz - freqs) / (stop_hz - full_hz), 0, 1)

    G = np.ones(Z.shape)
    for t in np.flatnonzero(voiced & (f0 > 0)):
        h = freqs / f0[t]
        d = np.abs(h - np.round(h))                                 # 가장 가까운 배음까지 거리(0~0.5)
        keep = np.clip((0.33 - d) / (0.33 - 0.12), 0, 1)             # 0.12 안은 그대로, 0.33 밖은 바닥
        g = floor + (1 - floor) * (0.5 - 0.5 * np.cos(np.pi * keep))
        g[freqs < f0[t] * 0.6] = 1.0                                 # 첫 배음 아래 낮은 소리는 그대로
        strength = steady[t] * band
        G[:, t] = 1 - strength * (1 - g)
    G = ndimage.uniform_filter1d(G, 3, axis=1)
    _, y = signal.istft(Z * G, sr, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary=True)
    y = y[: len(x)]
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return y.astype(np.float32)


def main():
    import soundfile as sf

    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--depth", type=float, default=-8.0)
    a = ap.parse_args()
    x, sr = sf.read(a.src, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    sf.write(a.dst, harmonic_enhance(x, sr, a.depth), sr, subtype="PCM_16")


if __name__ == "__main__":
    main()
