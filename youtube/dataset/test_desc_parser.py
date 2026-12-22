"""설명란 파서 시험. 실행: python3 -I -m unittest test_desc_parser (이 폴더에서)"""
import unittest

import desc_parser as dp

KURLY = """김치볶음밥은 잘 익은 김치와 베이컨을 함께 볶아 ...

⏰ 타임스탬프
00:03 재료 소개
00:07 대파, 베이컨 썰기
00:15 대파, 베이컨 볶기
00:40 완성

📝 레시피 정보
- 인원: 2인분
- 재료수: 11가지

🧂 필수 재료 (11가지)
- 신김치 1종이컵(160g)
- 베이컨(소시지/햄 등 대체 가능) 65g
- 밥 1공기
- 통깨 약간

👩‍🍳 조리 순서 (11단계)
1. 가위를 사용해 신김치를 먹기 좋은 크기로 잘라주세요.
2. 베이컨은 채 썰고, 대파는 송송 썰어줍니다.
"""


class Timestamps(unittest.TestCase):
    def test_basic(self):
        ts = dp.parse_timestamps(KURLY, 44)
        self.assertEqual([t["start"] for t in ts], [3, 7, 15, 40])
        self.assertEqual(ts[0]["kind"], "ingredients")
        self.assertEqual(ts[1]["kind"], "step")
        self.assertEqual(ts[-1]["kind"], "outro")

    def test_hour_format_and_tail_style(self):
        d = "[00:00] 인트로\n[1:02:30] 간 맞추기\n[1:10:00] 완성"
        ts = dp.parse_timestamps(d, 4500)
        self.assertEqual([t["start"] for t in ts], [0, 3750, 4200])

    def test_ratio_is_not_timestamp(self):
        self.assertEqual(dp.parse_timestamps("물 1:10 비율로 섞기\n설탕 1:1", 600), [])

    def test_non_monotonic_block_split(self):
        d = "00:10 가\n00:20 나\n00:30 다\n본문\n00:05 라\n00:15 마"
        self.assertEqual([t["description"] for t in dp.parse_timestamps(d, 600)], ["가", "나", "다"])

    def test_beyond_duration_ignored(self):
        d = "00:10 가\n00:20 나\n99:00 다"
        self.assertEqual(len(dp.parse_timestamps(d, 120)), 2)


class Ingredients(unittest.TestCase):
    def test_section_and_amount(self):
        its = dp.parse_ingredients(KURLY)
        self.assertEqual([i["name"] for i in its], ["신김치", "베이컨(소시지/햄 등 대체 가능)", "밥", "통깨"])
        self.assertEqual(its[0]["amount"], "1종이컵(160g)")
        self.assertEqual(its[3]["amount"], "약간")

    def test_inline_header_and_commas(self):
        its = dp.parse_ingredients("재료: 양파 1개, 대파 1대, 간장 2큰술\n\n본문입니다")
        self.assertEqual([(i["name"], i["amount"]) for i in its], [("양파", "1개"), ("대파", "1대"), ("간장", "2큰술")])

    def test_servings_not_ingredient(self):
        its = dp.parse_ingredients("[재료] (2인분)\n밀떡 200g\n재료(6인분)\n조청 6큰술")
        self.assertEqual([i["name"] for i in its], ["밀떡", "조청"])

    def test_count_line_is_not_header(self):
        its = dp.parse_ingredients("재료수: 11가지\n시간: 25분")
        self.assertEqual(its, [])

    def test_noise_lines_dropped(self):
        d = "[재료]\n▸ 닭 다리 3개\n━━━━━━━━━━\n👉\n계량☆☆\n#홈베이킹 #쿠키\n교보문고\n넣고 섞기\n220℃로 오븐 예열\n핑크 거품기\n양파 반 개\n밥 1공기\n재료 : 간장 3큰술"
        its = dp.parse_ingredients(d)
        self.assertEqual([(i["name"], i["amount"]) for i in its],
                         [("닭 다리", "3개"), ("양파", "반 개"), ("밥", "1공기"), ("간장", "3큰술")])

    def test_english_duplicates_removed_when_korean_exists(self):
        d = "[재료]\n양파 1개\n대파 1대\n간장 2큰술\nOnion 1\nGreen onion 1 stalk"
        self.assertEqual([i["name"] for i in dp.parse_ingredients(d)], ["양파", "대파", "간장"])

    def test_notice_and_sentence_lines_dropped_when_no_amount(self):
        d = "📝 재료\n✔ 요거트 350g\n✔ 계란 4개\n✔ 소금 2꼬집\n🎂 사용한 틀\n🔥 굽는 온도\n❄️ 맛있게 먹는 팁\n고양이 그릇\n딸기맛\n버터 약불에 녹이고\n도파민 폭발하는 참치비빔국수"
        self.assertEqual([i["name"] for i in dp.parse_ingredients(d)], ["요거트", "계란", "소금"])

    def test_ad_line_with_colon_dropped(self):
        d = "[재료]\n양파 1개\n포토 리뷰: 네이버페이 포인트 1,000원\n식용색소(food coloring)(선택사항)"
        self.assertEqual([i["name"] for i in dp.parse_ingredients(d)], ["양파", "식용색소(food coloring)(선택사항)"])

    def test_dish_names_dropped_but_store_bought_bases_kept(self):
        d = "[재료]\n양파 1개\n봄동 뼈해장국\n갈비찜\n초간단 오예스 초코케이크\n보름달빵\n오예스\n버섯 등등"
        self.assertEqual([i["name"] for i in dp.parse_ingredients(d)], ["양파", "보름달빵", "오예스", "버섯"])

    def test_unknown_ingredient_kept_by_suffix_and_unit_case(self):
        d = "[재료]\n닭안심\n초록색 초코펜\n곰돌이 꿀\n물 400mL\n굽는 온도"
        its = dp.parse_ingredients(d)
        self.assertEqual([(i["name"], i["amount"]) for i in its],
                         [("닭안심", None), ("초록색 초코펜", None), ("곰돌이 꿀", None), ("물", "400mL")])

    def test_unitless_number_becomes_amount(self):
        its = dp.parse_ingredients("[재료]\n감자 1000\n당근 63\n국간장 1 (큰술)\n소금\n김가루\n시나몬 파우더")
        self.assertEqual([(i["name"], i["amount"]) for i in its],
                         [("감자", "1000"), ("당근", "63"), ("국간장", "1 (큰술)"), ("소금", None), ("김가루", None), ("시나몬 파우더", None)])

    def test_numbered_steps(self):
        self.assertEqual(len(dp.parse_numbered_steps(KURLY)), 2)


if __name__ == "__main__":
    unittest.main()
