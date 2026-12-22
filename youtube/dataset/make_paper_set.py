"""논문 본 실험 세트 만들기 (수동 자막 전용 정답셋에서).

1) 근접 중복: 같은 채널 안에서 두 영상의 자막 줄(공백 제거, 12자 이상)이 작은 쪽 기준 30% 이상 겹치면,
   **줄이 더 많은 쪽(다른 영상을 품은 모음·재편집 영상)을 뺀다.** 길이가 같으면 단계가 적은 쪽을 뺀다.
   한 요리만 다룬 영상을 남기려는 것이다. 여러 영상에 흔히 나오는 인사말 같은 줄(3편 이상)은 겹침 계산에서 뺀다.
2) 채널당 상한: 채널마다 최대 CAP편. 고르는 순서는 설명란 글 단계 있음 > 단계 수 > 고정 난수.
3) 채널 단위 무작위 분할: 같은 채널은 늘 같은 쪽(학습/검증/평가)에 들어가게 나누기를 N번 한다.
   평가·검증은 각각 영상 수의 약 10% 이상이 되도록 채널을 무작위로 뽑아 채운다.

실행: python3 tools/youtube_dataset/make_paper_set.py [--cap 15] [--splits 30] [--seed 20261124]
입력: datasets/youtube-timeline-manual/ground_truth.jsonl
출력: datasets/youtube-timeline-manual/paper_set/{selection.json, splits.json, README.md}
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "datasets" / "youtube-timeline-manual" / "ground_truth.jsonl"
OUT = ROOT / "datasets" / "youtube-timeline-manual" / "paper_set"


def lines_of(v: dict) -> list[str]:
    out = []
    for t in v["timeline"]:
        for s in t["segments"]:
            x = re.sub(r"\s+", "", s["text"])
            if len(x) >= 12:
                out.append(x)
    return out


def has_written_steps(v: dict) -> bool:
    return len([s for s in v.get("description_steps", []) if isinstance(s, str) and len(s) >= 10]) >= 3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=15)
    ap.add_argument("--splits", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--dup", type=float, default=0.3)
    ap.add_argument("--src", default=str(SRC), help="정답셋 jsonl 경로")
    ap.add_argument("--out", default=str(OUT), help="결과 폴더")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    src, out = Path(a.src), Path(a.out)

    vids = [json.loads(l) for l in src.open(encoding="utf-8")]
    by_id = {v["video_id"]: v for v in vids}
    L = {v["video_id"]: set(lines_of(v)) for v in vids}

    # 여러 영상에 흔히 나오는 줄(인사말 등)은 겹침 계산에서 뺀다.
    freq = Counter(x for s in L.values() for x in s)
    common = {x for x, c in freq.items() if c >= 3}
    core = {k: s - common for k, s in L.items()}

    # 1) 같은 채널 안 근접 중복: 더 큰 쪽(모음·재편집)을 뺀다
    by_ch = defaultdict(list)
    for v in vids:
        by_ch[v["channel"]].append(v["video_id"])
    dup_pairs, drop = [], {}
    for ch, ids in by_ch.items():
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                x, y = ids[i], ids[j]
                p, q = core[x], core[y]
                if not p or not q:
                    continue
                r = len(p & q) / min(len(p), len(q))
                if r < a.dup:
                    continue
                big, small = (x, y) if (len(p), -by_id[x]["quality"]["n_steps"]) > (len(q), -by_id[y]["quality"]["n_steps"]) else (y, x)
                dup_pairs.append({"dropped": big, "kept": small, "channel": ch, "overlap": round(r, 3),
                                  "dropped_title": by_id[big]["title"], "kept_title": by_id[small]["title"]})
                drop.setdefault(big, small)
    kept = [k for k in by_id if k not in drop]
    dropped_dup = [{"video_id": k, "contains": v, "channel": by_id[k]["channel"], "title": by_id[k]["title"]}
                   for k, v in drop.items()]

    # 2) 채널당 상한
    kept_by_ch = defaultdict(list)
    for k in kept:
        kept_by_ch[by_id[k]["channel"]].append(k)
    selected, dropped_cap = [], []
    for ch, ids in kept_by_ch.items():
        rng.shuffle(ids)
        ids.sort(key=lambda vid: (not has_written_steps(by_id[vid]), -by_id[vid]["quality"]["n_steps"]))
        selected += ids[: a.cap]
        dropped_cap += [{"video_id": x, "channel": ch} for x in ids[a.cap:]]
    selected.sort()

    # 3) 채널 단위 무작위 분할 N번
    sel_by_ch = defaultdict(list)
    for k in selected:
        sel_by_ch[by_id[k]["channel"]].append(k)
    chans = sorted(sel_by_ch)
    n_total = len(selected)
    target = max(1, round(n_total * 0.10))
    splits = []
    for s in range(a.splits):
        order = chans[:]
        rng.shuffle(order)
        test, val, train = [], [], []
        nt = nv = 0
        for ch in order:
            n = len(sel_by_ch[ch])
            if nt < target:
                test.append(ch); nt += n
            elif nv < target:
                val.append(ch); nv += n
            else:
                train.append(ch)
        splits.append({
            "split": s,
            "test_channels": test, "val_channels": val, "train_channels": train,
            "n_test": nt, "n_val": nv, "n_train": n_total - nt - nv,
        })

    out.mkdir(parents=True, exist_ok=True)
    sel_info = []
    for k in selected:
        v = by_id[k]
        sel_info.append({"video_id": k, "channel": v["channel"], "title": v["title"],
                         "n_steps": v["quality"]["n_steps"], "has_written_steps": has_written_steps(v)})
    summary = {
        "source": src.name, "cap": a.cap, "seed": a.seed, "dup_threshold": a.dup,
        "input_videos": len(vids), "near_duplicate_pairs": len(dup_pairs),
        "dropped_near_duplicate": len(dropped_dup), "dropped_by_cap": len(dropped_cap),
        "selected_videos": len(selected), "selected_channels": len(chans),
        "selected_with_written_steps": sum(x["has_written_steps"] for x in sel_info),
        "per_channel": dict(Counter(x["channel"] for x in sel_info).most_common()),
    }
    (out / "selection.json").write_text(json.dumps({
        "summary": summary, "selected": sel_info, "near_duplicate_pairs": dup_pairs,
        "dropped_near_duplicate": dropped_dup, "dropped_by_cap": dropped_cap,
    }, ensure_ascii=False, indent=1), "utf-8")
    (out / "splits.json").write_text(json.dumps({
        "how": "같은 채널은 늘 같은 쪽. 평가·검증은 각각 영상 수 약 10% 이상이 되도록 채널을 무작위로 채움",
        "seed": a.seed, "splits": splits,
    }, ensure_ascii=False, indent=1), "utf-8")
    nt = [s["n_test"] for s in splits]
    (out / "README.md").write_text(
        "# 논문 본 실험 세트\n\n"
        f"- 입력 {len(vids)}편 → 근접 중복으로 {len(dropped_dup)}편 제외 → 채널당 최대 {a.cap}편으로 {len(dropped_cap)}편 제외 → **{len(selected)}편 · {len(chans)}개 채널**\n"
        f"- 그중 설명란에 글로 쓴 단계(생성 정답)가 있는 영상: {summary['selected_with_written_steps']}편\n"
        f"- 채널 단위 무작위 분할 {a.splits}번(`splits.json`), 평가 쪽 영상 수 {min(nt)}~{max(nt)}편\n"
        f"- 다시 만들기: `python3 make_paper_set.py --src <정답셋 jsonl> --out <결과 폴더> --cap {a.cap} --splits {a.splits} --seed {a.seed}`\n",
        "utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("test sizes", min(nt), max(nt), "mean", round(sum(nt) / len(nt), 1))
    print("dup pairs", dup_pairs[:10])


if __name__ == "__main__":
    main()
