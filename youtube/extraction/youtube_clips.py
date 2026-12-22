"""유튜브에서 가져온 레시피의 각 조리 단계가 영상의 어느 구간인지 찾는다.

자막·받아쓰기에는 문장마다 시각이 있고, 정리된 단계 글은 모델이 다시 쓴 글이라 글자 그대로 맞지 않는다. 그래서 두 글의 겹치는
글자 쌍(2글자)으로 비슷한 정도를 재고, 단계 순서와 영상 순서가 같다는 전제로 가장 잘 맞는 구간 나눔을 고른다.
확신이 없는 단계에는 구간을 붙이지 않는다(화면은 그 단계에서 구간 반복을 하지 않는다).
"""
from __future__ import annotations

import re

CHUNK_SECONDS = 6.0          # 자막 조각이 너무 잘면 이 길이쯤으로 묶어서 본다
MIN_SHARED = 3               # 한 구간이 단계와 최소 이만큼의 글자 쌍을 나눠 가져야 한다
MIN_CLIP, MAX_CLIP = 6.0, 180.0
_KEEP = re.compile("[가-힣A-Za-z0-9]+")


def _grams(text: str) -> set[str]:
    out = set()
    for word in _KEEP.findall(text or ""):
        out.update(word[i:i + 2] for i in range(len(word) - 1)) if len(word) > 1 else out.add(word)
    return out


def caption_timeline(events: list) -> list[dict]:
    """유튜브 json3 자막 사건 → [{start, end, text}] (초)."""
    out = []
    for e in events or []:
        text = "".join(s.get("utf8", "") for s in (e.get("segs") or [])).strip()
        if not text or text == "\n" or not isinstance(e.get("tStartMs"), (int, float)):
            continue
        start = e["tStartMs"] / 1000
        out.append({"start": round(start, 2), "end": round(start + (e.get("dDurationMs") or 2000) / 1000, 2), "text": text})
    return out


def _chunks(timeline: list[dict]) -> list[dict]:
    out: list[dict] = []
    for seg in sorted((s for s in timeline if s.get("text")), key=lambda s: s["start"]):
        if out and seg["start"] - out[-1]["start"] < CHUNK_SECONDS and seg["start"] - out[-1]["end"] < 2.5:
            out[-1]["end"] = max(out[-1]["end"], seg["end"])
            out[-1]["text"] += " " + seg["text"]
        else:
            out.append({"start": float(seg["start"]), "end": float(seg["end"]), "text": seg["text"]})
    for i, c in enumerate(out[:-1]):          # 자동 자막은 끝 시각이 다음 줄과 겹친다
        c["end"] = min(c["end"], out[i + 1]["start"]) if out[i + 1]["start"] > c["start"] else c["end"]
    return out


def align(steps: list[str], timeline: list[dict], duration: float = 0) -> list[dict | None]:
    """단계 글마다 {start, end}(초) 또는 None. 단계 순서대로 영상 앞에서 뒤로 겹치지 않게 고른다."""
    chunks = _chunks(timeline)
    K, N = len(steps), len(chunks)
    if not K or not N:
        return [None] * K
    step_grams = [_grams(s) for s in steps]
    seen: dict[str, int] = {}
    for g in step_grams:
        for x in g:
            seen[x] = seen.get(x, 0) + 1
    # 여러 단계에 다 나오는 말(재료 이름 등)은 덜 친다.
    weight = {x: 1.0 / n for x, n in seen.items()}
    chunk_grams = [_grams(c["text"]) for c in chunks]
    sim = [[sum(weight[x] for x in sg & cg) for cg in chunk_grams] for sg in step_grams]
    cut = [max(0.6, 0.12 * sum(weight[x] for x in sg)) for sg in step_grams]          # 이보다 덜 닮은 조각은 구간에 넣으면 손해
    prefix = [[0.0] * (N + 1) for _ in range(K)]
    for k in range(K):
        for n in range(N):
            prefix[k][n + 1] = prefix[k][n] + sim[k][n] - cut[k]
    NEG = float("-inf")
    # best[k][j]: 단계 k까지를 조각 j 앞까지에 놓았을 때의 최고 점수. 단계는 비워 둘 수 있다(구간 없음).
    best = [[0.0] * (N + 1) for _ in range(K + 1)]
    pick: list[list[tuple[int, int] | None]] = [[None] * (N + 1) for _ in range(K + 1)]
    for k in range(1, K + 1):
        run_best, run_i = NEG, 0          # max over i of best[k-1][i] - prefix[k-1][i]
        for j in range(N + 1):
            best[k][j], pick[k][j] = best[k - 1][j], None
            if j:
                if best[k][j - 1] > best[k][j]:
                    best[k][j], pick[k][j] = best[k][j - 1], pick[k][j - 1]
                cand = best[k - 1][j - 1] - prefix[k - 1][j - 1]
                if cand > run_best:
                    run_best, run_i = cand, j - 1
                score = run_best + prefix[k - 1][j]
                if score > best[k][j]:
                    best[k][j], pick[k][j] = score, (run_i, j)
    spans: list[tuple[int, int] | None] = [None] * K
    j = N
    for k in range(K, 0, -1):
        span = pick[k][j]
        spans[k - 1] = span
        if span:
            j = span[0]
    out: list[dict | None] = []
    for k, span in enumerate(spans):
        shared = len(step_grams[k] & set().union(*chunk_grams[span[0]:span[1]])) if span else 0
        # 겹치는 글자 쌍이 너무 적거나 단계 글의 일부(15% 미만)만 닮았으면 우연으로 본다.
        if not span or shared < MIN_SHARED or (shared < 8 and shared < 0.15 * len(step_grams[k])):
            out.append(None)
            continue
        start = max(0.0, chunks[span[0]]["start"] - 1.0)
        end = chunks[span[1] - 1]["end"] + 1.0
        out.append({"start": start, "end": end})
    # 구간 끝은 다음 구간 시작을 넘지 않게, 너무 짧으면 조금 늘리고 너무 길면 자른다.
    later = None
    for k in range(K - 1, -1, -1):
        clip = out[k]
        if not clip:
            continue
        limit = later if later is not None else (duration or clip["end"] + MIN_CLIP)
        clip["end"] = min(max(clip["end"], clip["start"] + MIN_CLIP), max(limit, clip["start"] + 2), clip["start"] + MAX_CLIP)
        if duration:
            clip["end"] = min(clip["end"], duration)
        if clip["end"] - clip["start"] < 2:
            out[k] = None
            continue
        clip["start"], clip["end"] = round(clip["start"], 1), round(clip["end"], 1)
        later = clip["start"]
    return out
