#!/usr/bin/env python3
"""재료 오파싱 점검. 정답셋 영상의 캐시된 설명란을 현재 파서로 다시 읽어 의심 항목 수를 센다(네트워크 없음).
  python3 audit_ingredients.py [--before ground_truth.jsonl]   # --before: 저장된 정답셋의 재료와 나란히 비교"""
import argparse, collections, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import desc_parser as dp

OUT = Path(__file__).resolve().parents[2] / "datasets" / "youtube-timeline"


def flags(it: dict) -> list[str]:
    n, f = it["name"], []
    if re.search(r"[^\w\s()\[\]/·,.\-~%&'+:’]", n): f.append("symbol")
    if not re.search(r"[가-힣A-Za-z]", n): f.append("noletter")
    if len(n) >= 18: f.append("long")
    if re.search(r"계량|준비|재료|만들|방법|레시피|영상|구독|링크|http|www|@|#|문의|협찬", n): f.append("keyword")
    if it["amount"] is None and re.search(r"(?:기|요|다)[.!?~]*$", n) and not re.search(r"고기$", n): f.append("verb_end")
    if n.count(")") != n.count("(") or n.count("]") != n.count("["): f.append("bracket")
    if re.search(r"[A-Za-z]{3,}", n) and not re.search(r"[가-힣]", n): f.append("latin_only")
    return f


def report(label, items):
    c = collections.Counter(x for it in items for x in flags(it))
    bad = sum(1 for it in items if flags(it))
    noamt = sum(1 for it in items if it["amount"] is None)
    print(f"{label}: 항목 {len(items)}  의심 {bad} ({bad/max(len(items),1):.1%})  분량없음 {noamt} ({noamt/max(len(items),1):.0%})  {dict(c)}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--before"); ap.add_argument("--show", type=int, default=0)
    a = ap.parse_args()
    ids, before = [], []
    src = Path(a.before) if a.before else OUT / "ground_truth.jsonl"
    for l in src.open(encoding="utf-8"):
        r = json.loads(l); ids.append(r["video_id"]); before += r["ingredients"]
    after = []
    for v in ids:
        m = json.loads((OUT / "raw" / "meta" / f"{v}.json").read_text("utf-8"))
        after += dp.parse_ingredients(m.get("description") or "")
    report("저장본(이전)", before); report("현재 파서   ", after)
    if a.show:
        names = collections.Counter(it["name"] for it in after if it["amount"] is None)
        print("분량 없는 항목 상위:", names.most_common(a.show))
        print("남은 의심:", [(it["name"], it["amount"]) for it in after if flags(it)][:a.show])

if __name__ == "__main__":
    main()
