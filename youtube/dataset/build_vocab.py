#!/usr/bin/env python3
"""재료 낱말 목록(ingredient_vocab.txt)을 만든다. 분량이 없는 줄이 정말 재료인지 가릴 때 파서가 쓴다.
출처: (1) 프로젝트 재료 사전 tools/ingredients/out/ingredients.json (이름·같은 이름·오타 표기)
      (2) 이 데이터셋에서 분량이 붙은 재료 이름 중 2번 이상 나온 것(분량이 있으면 거의 재료다)
  python3 build_vocab.py"""
import collections, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import desc_parser as dp  # noqa: E402


EXTRA = """숙주 스위트콘 옥수수 고기 멸치 새우 오징어 조개 어묵 상추 깻잎 미나리 시금치 부추 브로콜리 양송이 표고 팽이 느타리 피망
파프리카 셀러리 아보카도 바나나 딸기 사과 레몬 라임 키위 포도 복숭아 블루베리 파인애플 망고 생강 대파 쪽파 청양 홍고추 청각 다시다 연두 미원
올리브 마시멜로 하리보 오레오 다이제 오예스 얼그레이 건크렌베리 크랜베리 코팅초콜릿 커버춰 스프링클 이스트 젤라틴 바닐라 에센스 익스트랙 추출물
사워크림 휘핑크림 생크림 연유 요거트 두유 아몬드 호두 피칸 캐슈 해바라기씨 건포도 시나몬 카카오 말차 흑임자 쑥 꿀 물 밥 깨 김 쌀 떡 파
초코펜 닭안심 광어 단무지 빼빼로 몰트 율피 명란 검정깨 통깨 슈가 시트 초코코팅 초코청크 제누와즈 크러스트""" .split()


def main():
    terms = set(EXTRA)
    d = json.loads((ROOT / "tools/ingredients/out/ingredients.json").read_text("utf-8"))
    for label, v in d["ingredients"].items():
        for t in [label, v.get("label"), *(v.get("same_as") or []), *(v.get("typos") or [])]:
            if t:
                terms.add(re.sub(r"\(.*?\)", "", t).strip())
    cnt = collections.Counter()
    for l in (ROOT / "datasets/youtube-timeline/ground_truth.jsonl").open(encoding="utf-8"):
        for it in json.loads(l)["ingredients"]:
            if it["amount"]:
                cnt[re.sub(r"\(.*?\)", "", it["name"]).strip()] += 1
    for n, c in cnt.items():
        if c >= 2 and not dp._is_noise(n, n, "x"):
            terms.add(n)
    terms = sorted(t.replace(" ", "") for t in terms if t and 1 <= len(t) <= 14)
    (HERE / "ingredient_vocab.txt").write_text("\n".join(sorted(set(terms))) + "\n", "utf-8")
    print(len(set(terms)), "terms")


if __name__ == "__main__":
    main()
