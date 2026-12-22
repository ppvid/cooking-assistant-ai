#!/usr/bin/env python3
"""죠리 합성 음성 잡음 제거 후처리.

사용:  python3 jori_denoise.py 입력.wav 출력.wav [--level xxstrong]

레벨(약 -> 강):
  mild     알파 1.2, 바닥 0.30
  strong   알파 2.5, 바닥 0.12
  xstrong  알파 4.0, 바닥 0.06   (좋아졌지만 약한 잡음이 남음)
  xxstrong 알파 6.0, 바닥 0.03   <- 시험에서 잡음이 안 느껴졌음 (기본값)

방식: 파일 전체에서 주파수별 잡음 바닥(하위 15%)을 추정해 그보다 약한 성분을 줄이는
스펙트럼 게이팅. 목소리 크기는 거의 바뀌지 않는다.
"""
import argparse
import numpy as np
from scipy import ndimage, signal
from scipy.io import wavfile

LEVELS = {
    "mild": (1.2, 0.30),
    "strong": (2.5, 0.12),
    "xstrong": (4.0, 0.06),
    "xxstrong": (6.0, 0.03),
}


def denoise(x, sr, alpha, gmin, pct=15, nper=1024, tsm=3):
    hop = nper // 4
    _, _, Z = signal.stft(x, sr, nperseg=nper, noverlap=nper - hop)
    P = np.abs(Z) ** 2
    N = ndimage.uniform_filter1d(np.percentile(P, pct, axis=1), 5)
    snr = P / (N[:, None] * alpha + 1e-12)
    G = np.maximum(np.clip(1 - 1 / np.maximum(snr, 1e-6), 0, 1), gmin)
    G = ndimage.uniform_filter1d(G, tsm, axis=1)
    G = ndimage.uniform_filter1d(G, 3, axis=0)
    _, y = signal.istft(Z * G, sr, nperseg=nper, noverlap=nper - hop)
    return y[: len(x)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--level", default="xxstrong", choices=LEVELS)
    a = ap.parse_args()

    sr, x = wavfile.read(a.src)
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = x.astype(np.float32) / 32768
    y = denoise(x, sr, *LEVELS[a.level])
    peak = np.abs(y).max()
    if peak > 0.9:
        y *= 0.9 / peak
    wavfile.write(a.dst, sr, (np.clip(y, -1, 1) * 32767).astype(np.int16))
    print(f"{a.src} -> {a.dst} ({a.level})")


if __name__ == "__main__":
    main()
