#!/usr/bin/env python3
"""죠리 목소리로 문장을 합성한다 (맥에서 Colab 없이).

실행은 gptsovits 환경의 파이썬으로:
  /opt/anaconda3/envs/gptsovits/bin/python output/voice/jori_say.py "합성할 문장" -o 결과.wav
  /opt/anaconda3/envs/gptsovits/bin/python output/voice/jori_say.py --file 문장들.txt -o 폴더/   # 줄마다 한 파일

기본으로 잡음 제거(xxstrong)까지 적용한다. --raw 를 주면 제거 전 파일(_raw.wav)도 같이 저장한다.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "gpt-sovits-mac", "GPT-SoVITS")
MODELS = os.path.join(HERE, "models", "jori_v2")
REF_WAV = os.path.join(MODELS, "jori_003.wav")
REF_TEXT = "먼저 어떤 요리를 하고 싶은지 알려주세요. 냉장고에 있는 재료로도 괜찮아요."
# 목소리 설정: (참조 음성, 참조 대사, temperature, top_k). "basic"이 앱이 쓰는 원래 설정이다.
# "clear"는 학습 녹음 중 가장 맑은 조각(jori_069)을 참조로 쓰고 차분하게 뽑는다. 2026-10-22 비교에서 갈라지는 구간이 줄었다
# (문장 3개×시드 3개 평균 HNR 7.5→8.2dB, 가장 거친 20% 구간 2.1→3.6dB, output/jori-voice-qr/compare/try_refs.py).
VOICES = {
    "basic": (REF_WAV, REF_TEXT, 1.0, 15),
    "clear": (os.path.join(MODELS, "jori_069.wav"), "가운데에 소복하게 쌓으면 더 먹음직스러워 보여요.", 0.6, 5),
}

START_DIR = os.getcwd()  # 출력 경로는 실행한 위치 기준으로 해석한다
os.chdir(ENGINE)  # 엔진이 상대경로로 모델을 찾는다
sys.path.insert(0, ENGINE)
sys.path.insert(0, os.path.join(ENGINE, "GPT_SoVITS"))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from jori_denoise import LEVELS, denoise  # noqa: E402


def load_engine(device):
    from TTS_infer_pack.TTS import TTS, TTS_Config

    cfg = {
        "custom": {
            "device": device,
            "is_half": False,
            "version": "v2Pro",
            "bert_base_path": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
            "cnhuhbert_base_path": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
            "t2s_weights_path": os.path.join(MODELS, "jori-e15.ckpt"),
            "vits_weights_path": os.path.join(MODELS, "jori_e8_s184.pth"),
        }
    }
    return TTS(TTS_Config(cfg))


def synth(engine, text, seed, voice="basic", lang="ko"):          # lang: 읽을 글의 언어("ko" 또는 "en"). 참조 음성은 늘 한국어다
    ref_wav, ref_text, temperature, top_k = VOICES[voice]
    params = {
        "text": text,
        "text_lang": lang,
        "ref_audio_path": ref_wav,
        "prompt_text": ref_text,
        "prompt_lang": "ko",
        "top_k": top_k,
        "top_p": 1,
        "temperature": temperature,
        "text_split_method": "cut5",
        "batch_size": 1,
        "speed_factor": 1.0,
        "fragment_interval": 0.3,
        "seed": seed,
        "parallel_infer": False,
        "repetition_penalty": 1.35,
    }
    chunks = []
    sr = 32000
    for sr, audio in engine.run(params):
        chunks.append(audio)
    return sr, np.concatenate(chunks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?", help="합성할 문장")
    ap.add_argument("--file", help="줄마다 한 문장인 텍스트 파일")
    ap.add_argument("-o", "--out", default="jori_out.wav")
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"])
    ap.add_argument("--level", default="xxstrong", choices=list(LEVELS) + ["none"])
    ap.add_argument("--seed", type=int, default=-1)
    ap.add_argument("--raw", action="store_true", help="잡음 제거 전 파일도 저장")
    a = ap.parse_args()
    a.out = os.path.join(START_DIR, a.out)
    if a.file:
        a.file = os.path.join(START_DIR, a.file)

    if a.file:
        lines = [l.strip() for l in open(a.file, encoding="utf8") if l.strip()]
        os.makedirs(a.out, exist_ok=True)
        targets = [(os.path.join(a.out, f"jori_{i:02d}.wav"), t) for i, t in enumerate(lines, 1)]
    elif a.text:
        targets = [(a.out, a.text)]
    else:
        ap.error("문장 또는 --file 이 필요합니다")

    t0 = time.time()
    engine = load_engine(a.device)
    print(f"엔진 로딩 {time.time() - t0:.1f}s (device={a.device})")

    for path, text in targets:
        t1 = time.time()
        sr, audio = synth(engine, text, a.seed)
        x = audio.astype(np.float32) / 32768 if audio.dtype == np.int16 else audio.astype(np.float32)
        if a.raw or a.level == "none":
            raw_path = path if a.level == "none" else path.replace(".wav", "_raw.wav")
            sf.write(raw_path, x, sr, subtype="PCM_16")
        if a.level != "none":
            y = denoise(x, sr, *LEVELS[a.level])
            peak = np.abs(y).max()
            if peak > 0.9:
                y *= 0.9 / peak
            sf.write(path, y, sr, subtype="PCM_16")
        print(f"{path}  ({len(x) / sr:.1f}초 분량, {time.time() - t1:.1f}s)  {text}")


if __name__ == "__main__":
    main()
