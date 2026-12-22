#!/usr/bin/env python3
"""낱말 사전 때문에 재료에서 빠진 이름을 모아 검수용 목록으로 쓴다(네트워크 없음).
  python3 review_vocab.py        → datasets/youtube-timeline/vocab_review.tsv  (이름\\t영상 수)
진짜 재료가 섞여 있으면 build_vocab.py의 EXTRA에 추가하고 build_vocab.py → pipeline.py build 순으로 다시 돌린다."""
import collections, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import desc_parser as dp

OUT = Path(__file__).resolve().parents[2] / "datasets" / "youtube-timeline"


def main():
    sink: list = []
    dp.REVIEW_SINK = sink
    per_video = collections.defaultdict(set)
    n = 0
    for f in sorted((OUT / "raw" / "meta").glob("*.json")):
        m = json.loads(f.read_text("utf-8"))
        if m.get("error"):
            continue
        steps = [t for t in dp.parse_timestamps(m.get("description") or "", m.get("duration")) if t["kind"] == "step"]
        if len(steps) < 4:           # 정답셋 후보(타임라인 있는 영상)만 본다
            continue
        n += 1
        before = len(sink)
        dp.parse_ingredients(m.get("description") or "")
        for name in sink[before:]:
            per_video[name].add(m["id"])
    rows = sorted(per_video.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    (OUT / "vocab_review.tsv").write_text("\n".join(f"{k}\t{len(v)}" for k, v in rows) + "\n", "utf-8")
    print(f"타임라인 영상 {n}개에서 사전 때문에 빠진 이름 {len(rows)}종 → vocab_review.tsv")


if __name__ == "__main__":
    main()
