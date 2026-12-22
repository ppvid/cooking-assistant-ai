#!/usr/bin/env python3
"""2차 녹음(대본 v2 74문장)을 문장 하나씩 잘라 GPT-SoVITS 학습 데이터로 만든다.

  /opt/anaconda3/envs/gptsovits/bin/python output/voice/rec2/make_dataset.py rec2/wav/take08.wav

1. 받아쓰기(단어 시각) → 대본 문장과 글자 단위로 맞춰 문장마다 시작·끝 시각을 찾는다.
2. 경계는 가까운 쉼(소리 작은 구간)으로 옮기고 앞뒤 0.12초 여유를 둔다(옆 문장을 넘지 않게).
3. 100Hz 아래를 걸러(지난 학습과 같게) dataset/jori2_NNN.wav로 저장한다.
4. 라벨은 받아쓰기가 아니라 대본 문장이고, 숫자는 읽은 대로 한글로 풀어 쓴다(jori_voice.speakable).
   → dataset.list (이름|jori|ko|문장), 문장별 점검표 check.json
"""
import difflib
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "RefrigerAI-dist" / "backend"))
from app.services.jori_voice import speakable  # noqa: E402

SCRIPT = HERE.parent / "jori_voice_script_v2.md"
OUT = HERE / "dataset"
PAD = 0.12


def script_sentences():
    """'## 0. 기준 문장'부터 '## 녹음 후'까지의 번호 붙은 줄(앞쪽 녹음 안내 번호는 건너뛴다)."""
    rows, inside = [], False
    for line in SCRIPT.read_text(encoding="utf-8").splitlines():
        if line.startswith("## 0."):
            inside = True
        elif line.startswith("## 녹음 후"):
            inside = False
        m = re.match(r"^(\d+)\.\s+(.+)$", line.strip())
        if inside and m:
            rows.append((int(m.group(1)), m.group(2).strip()))
    return rows


def chars(s):
    return re.sub(r"[^가-힣0-9a-zA-Z]", "", s)


def words_with_times(path):
    from faster_whisper import WhisperModel
    m = WhisperModel("mobiuslabsgmbh/faster-whisper-large-v3-turbo", device="cpu", compute_type="int8")
    segs, _ = m.transcribe(str(path), language="ko", beam_size=5, word_timestamps=True, vad_filter=False,
                           condition_on_previous_text=False)
    return [(w.start, w.end, w.word) for s in segs for w in s.words]


def pauses(x, sr):
    """소리가 작은 20ms 칸(쉼) 표시. 기준은 녹음의 잡음 바닥 + 15dB."""
    n = int(sr * 0.02)
    f = len(x) // n
    db = 20 * np.log10(np.sqrt((x[: f * n].reshape(f, n) ** 2).mean(1)) + 1e-9)
    return db < np.percentile(db, 10) + 15, n


def snap(t, quiet, n, sr, direction, limit=0.35):
    """t에서 direction(-1 앞, +1 뒤)으로 limit초 안의 첫 쉼 칸으로 옮긴다. 없으면 그대로."""
    i = int(t * sr / n)
    for k in range(int(limit / 0.02)):
        j = i + direction * k
        if 0 <= j < len(quiet) and quiet[j]:
            return j * n / sr
    return t


def main():
    wav = HERE.parent / sys.argv[1] if not Path(sys.argv[1]).is_absolute() else Path(sys.argv[1])
    x, sr = sf.read(wav, dtype="float32")
    sents = script_sentences()
    assert len(sents) == 74, len(sents)
    words = words_with_times(wav)

    # 받아쓰기 글자열과 대본 글자열을 맞춘다
    asr, owner = "", []
    for i, (_, _, w) in enumerate(words):
        c = chars(w)
        asr += c
        owner += [i] * len(c)
    ref, bounds = "", []
    for _, s in sents:
        a = len(ref)
        ref += chars(s)
        bounds.append((a, len(ref)))
    sm = difflib.SequenceMatcher(None, ref, asr, autojunk=False)
    ref2asr = {}
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            ref2asr[blk.a + k] = blk.b + k

    quiet, n = pauses(x, sr)
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*.wav"):
        f.unlink()
    sos = signal.butter(4, 100, "hp", fs=sr, output="sos")
    spans = []
    for (num, text), (a, b) in zip(sents, bounds):
        hits = [ref2asr[k] for k in range(a, b) if k in ref2asr]
        if not hits:
            spans.append(None)
            continue
        w0, w1 = owner[min(hits)], owner[max(hits)]
        spans.append([words[w0][0], words[w1][1], len(hits) / (b - a)])
    # 경계를 쉼으로 옮기고 이웃과 겹치지 않게 한다
    for i, sp in enumerate(spans):
        if sp is None:
            continue
        sp[0] = snap(sp[0], quiet, n, sr, -1)
        sp[1] = snap(sp[1], quiet, n, sr, +1)
    rows, check = [], []
    for i, ((num, text), sp) in enumerate(zip(sents, spans)):
        if sp is None:
            check.append({"no": num, "text": text, "problem": "녹음에서 못 찾음"})
            continue
        prev_end = next((s[1] for s in reversed(spans[:i]) if s), 0.0)
        next_start = next((s[0] for s in spans[i + 1:] if s), len(x) / sr)
        t0 = max(sp[0] - PAD, (prev_end + sp[0]) / 2, 0.0)          # 앞 문장과 가까우면 둘 사이 가운데에서 자른다
        t1 = min(sp[1] + PAD, (sp[1] + next_start) / 2, len(x) / sr)
        clip = signal.sosfiltfilt(sos, x[int(t0 * sr): int(t1 * sr)]).astype(np.float32)
        name = f"jori2_{num:03d}.wav"
        sf.write(OUT / name, clip, sr, subtype="PCM_16")
        label = speakable(text)
        rows.append(f"{name}|jori|ko|{label}")
        check.append({"no": num, "file": name, "start": round(t0, 2), "end": round(t1, 2), "matched": round(sp[2], 2), "text": text, "label": label})
    (HERE / "dataset.list").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (HERE / "check.json").write_text(json.dumps(check, ensure_ascii=False, indent=1), encoding="utf-8")
    durs = [c["end"] - c["start"] for c in check if "end" in c]
    print(f"조각 {len(rows)}개, 합계 {sum(durs):.0f}초, 가장 짧은 {min(durs):.1f}초, 가장 긴 {max(durs):.1f}초")
    for c in check:
        if c.get("matched", 0) < 0.8 or "problem" in c:
            print("  확인 필요:", c["no"], c.get("matched"), c["text"])


if __name__ == "__main__":
    main()
