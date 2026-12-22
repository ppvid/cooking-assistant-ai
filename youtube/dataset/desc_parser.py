"""유튜브 설명란에서 타임스탬프 단계·재료 목록·번호 순서를 뽑는다. 네트워크·외부 패키지 없음(표준 라이브러리만).

핵심 함수
  parse_timestamps(description, duration) -> list[dict]   # 타임라인(가장 긴 단조 증가 블록)
  parse_ingredients(description)          -> list[dict]   # 재료 목록
  parse_numbered_steps(description)       -> list[str]    # "1. ..." 형태 조리 순서(참고용)
"""
from __future__ import annotations

import re

# ── 타임스탬프 ────────────────────────────────────────────────────────────
# 줄 맨 앞(이모지·기호·괄호 몇 글자 허용)에 mm:ss 또는 h:mm:ss가 오고 그 뒤에 설명이 오는 줄.
_TS_LINE = re.compile(
    r"^[^\w\n]{0,6}"                       # ▶ ⏰ - [ ( 같은 앞 장식
    r"(?P<ts>(?:\d{1,2}:)?\d{1,2}:\d{2})"  # 01:20 / 1:02:30
    r"[^\w\n]{0,3}"                         # ] ) - : . 같은 뒤 장식
    r"\s*(?P<text>.*?)\s*$"
)
# 줄 끝에 타임스탬프가 붙는 형식("양파 썰기 01:20")도 받는다.
_TS_TAIL = re.compile(r"^(?P<text>.+?)[\s\-–—:·]*[\[\(]?(?P<ts>(?:\d{1,2}:)?\d{1,2}:\d{2})[\]\)]?\s*$")

_INTRO = ("인트로", "오프닝", "intro", "opening", "시작", "소개", "안녕")
_INGR = ("재료", "준비물", "준비", "ingredients")
_OUTRO = ("완성", "시식", "먹방", "마무리", "엔딩", "ending", "outro", "끝", "시청", "구독", "플레이팅", "담기", "결과")


def ts_to_seconds(ts: str) -> int:
    parts = [int(p) for p in ts.split(":")]
    sec = 0
    for p in parts:
        sec = sec * 60 + p
    return sec


def seconds_to_ts(sec: float) -> str:
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def classify_label(text: str) -> str:
    """단계 이름이 요리 동작인지, 인트로·재료소개·완성 같은 구간인지 가볍게 나눈다. step / intro / ingredients / outro"""
    t = text.lower().replace(" ", "")
    if any(k in t for k in _INGR) and not any(v in t for v in ("썰", "다듬", "손질", "볶", "끓", "넣", "섞", "굽", "튀", "삶")):
        return "ingredients"
    if len(t) <= 8 and any(k in t for k in _INTRO):
        return "intro"
    if len(t) <= 10 and any(k in t for k in _OUTRO):
        return "outro"
    return "step"


def _clean_label(text: str) -> str:
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"^[\s\-–—:·•▶▷►●○■□★☆✔✅⏰\.\)\]]+", "", text)
    text = re.sub(r"[\s\-–—:·]+$", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _scan_lines(description: str) -> list[dict]:
    rows = []
    for no, raw in enumerate(description.splitlines()):
        line = raw.strip()
        if not line:
            rows.append({"line": no, "blank": True})
            continue
        m = _TS_LINE.match(line)
        if m:
            text = _clean_label(m.group("text"))
        else:
            m = _TS_TAIL.match(line)
            text = _clean_label(m.group("text")) if m else ""
        if m and text and not re.fullmatch(r"[\d:\s]+", text):
            rows.append({"line": no, "sec": ts_to_seconds(m.group("ts")), "text": text, "blank": False})
        else:
            rows.append({"line": no, "blank": False, "other": True})
    return rows


def parse_timestamps(description: str, duration: int | float | None = None) -> list[dict]:
    """설명란에서 타임라인을 읽는다. 타임스탬프 줄이 이어진 덩어리 중 가장 긴 단조 증가 블록을 쓴다(빈 줄은 건너뜀).
    영상 길이를 넘는 값, 거꾸로 가는 값은 블록을 끊는다. 단계가 2개 미만이면 빈 리스트."""
    rows = _scan_lines(description or "")
    blocks: list[list[dict]] = []
    cur: list[dict] = []
    last = -1
    for r in rows:
        if r.get("blank"):
            continue
        if r.get("other"):
            if cur:
                blocks.append(cur)
                cur, last = [], -1
            continue
        if duration and r["sec"] > duration + 2:
            continue
        if cur and r["sec"] < last:
            blocks.append(cur)
            cur = []
        cur.append(r)
        last = r["sec"]
    if cur:
        blocks.append(cur)
    if not blocks:
        return []
    best = max(blocks, key=len)
    if len(best) < 2:
        return []
    # 같은 초가 연달아 나오면 앞의 것만 남긴다
    out, seen = [], set()
    for r in best:
        if r["sec"] in seen:
            continue
        seen.add(r["sec"])
        out.append({"start": r["sec"], "description": r["text"], "kind": classify_label(r["text"])})
    return out


# ── 재료 ─────────────────────────────────────────────────────────────────
_ING_HEADER = re.compile(
    r"^[^\w\n]{0,6}(?:\[|【|<|\()?\s*"
    r"(?P<h>[^\n:：\]】>)]{0,12}?(?:재료|준비물|양념장?|소스|육수|반죽|속재료|토핑|ingredients?)[^\n:：\]】>)]{0,10}?)"
    r"\s*(?:\]|】|>|\))?\s*[:：]?\s*(?P<rest>.*)$",
    re.IGNORECASE,
)
_OTHER_HEADER = re.compile(
    r"^[^\w\n]{0,6}(?:\[|【|<|\()?\s*(?:조리\s*순서|만드는\s*(?:법|방법)|레시피\s*순서|요리\s*순서|조리\s*방법|타임\s*스탬프|타임라인|"
    r"목차|챕터|chapters?|timestamps?|how\s*to|directions?|instructions?|팁|tip|영상\s*(?:구독|소개)|구독|문의|협찬|광고|bgm|music|sns|instagram|"
    r"레시피\s*정보|영양)",
    re.IGNORECASE,
)
_UNITS = (
    r"kg|Kg|KG|g|G|mg|ml|mL|ML|ℓ|l|L|cc|컵|종이컵|큰술|큰\s*술|작은술|작은\s*술|스푼|숟가락|숟갈|T|t|Ts|ts|tbsp|tsp|cup|"
    r"개|알|쪽|줌|꼬집|장|마리|모|봉지|봉|캔|대|뿌리|줄기|단|인분|조각|공기|토막|포기|통|병|팩|그릇|스틱|방울|줄|판|근|덩이|컨|리터|밀리|그램|그람|가닥|송이|잎|뿌|"
    r"톨|마디|주먹|묶음|수저|국자|바퀴|티스푼|테이블스푼|티스픈|큼술|국그릇|꼬집|술|포|호"
)
_AMOUNT = re.compile(
    rf"(?P<amt>(?:약\s*)?\d+(?:[./]\d+)?(?:\s*[~\-]\s*\d+(?:[./]\d+)?)?(?:\s*[½¼¾])?\s*(?:{_UNITS})(?:\s*\([^)]*\))?"
    rf"|[½¼¾]\s*(?:{_UNITS})"
    rf"|(?:한|두|세|네|다섯|여섯|반)\s*(?:{_UNITS})"
    r"|약간|조금|소량|적당량|적당히|넉넉히|넉넉하게|많이|듬뿍|톡톡+|기호에\s*따라|취향\s*껏|취향에\s*따라|한\s*줌|한\s*꼬집)(?:\s*\([^)]*\))?\s*$"
)
_BULLET = re.compile(r"^[\s\-–—•·▪▫◦●○■□▶▷►✔✅☑✓*+①-⑳⓵-⓾❶-❿]+|^\d+[\.\)]\s+(?=\D)")


def _split_top_level(line: str) -> list[str]:
    """쉼표·가운뎃점으로 나누되 괄호 안은 쪼개지 않는다."""
    parts, depth, buf = [], 0, []
    for ch in line:
        if ch in "([{（":
            depth += 1
        elif ch in ")]}）":
            depth = max(0, depth - 1)
        if ch in ",、·" and depth == 0:
            parts.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


# 재료가 아닌 줄(광고·링크·소제목·조리 동작)을 걸러 내는 규칙
_NOISE_EXACT = {
    "재료", "양념", "레시피", "준비", "만들기", "목록", "정보", "사전준비", "사전작업", "준비물", "오븐", "굽기", "반죽",
    "팁", "참고", "요약", "단백질", "에어프라이어", "재료목록", "레시피요약", "준비재료", "필요한재료", "영상속재료", "기타", "메모",
}
_NOISE_SUB = re.compile(
    r"계량|교보문고|예스24|알라딘|쿠팡|인스타|네이버|멤버십|구독|카페|블로그|링크|협찬|문의|후원|광고|"
    r"영상|목록|추가|분할|기본맛|오븐온도|준비$|방법|준비사항|참고사항|타임라인|레시피|발효|휴지|questions|→|보관|해동|주의사항|영상\s*순서|만드는\s*과정|자세한\s*레시피|딴집|댓글|식구님|여러분|안녕|품번|기준|"
    r"˚|℃|°|\d\s*분\b|\d\s*cm|×|\*\s*\d|enjoy|!|"
    r"instagram|youtube|kakao|contact|membership|subscribe|"
    r"레시피\s*요약|만드는\s*법|만들기\s*과정|재료\s*(?:목록|정보|소개)",
    re.IGNORECASE,
)
_ACTION_END = re.compile(
    r"(?:섞|넣|담|치|굽|만들|나누|붓|젓|끓이|볶|썰|자르|부치|데우|식히|뒤집|올리|바르|펴|짜|쳐|뿌리|말아|감싸|재우|씻|불리|풀|녹이|익히|삶|튀기|찌|굴리|누르|밀|자|두|하|주)"
    r"\S*기$|(?:이후|하세요|해주세요|합니다|주세요)$"
    r"|(?<!고)기$|(?:게요|니다|라서|까지|에서|해서)\W*$|[\^♡]"
)
_AMOUNTISH = re.compile(rf"\d|{_UNITS}|약간|조금|적당|넉넉|듬뿍|기호|취향|반\s*(?:개|컵|병|근|줌)|한\s*(?:줌|꼬집|컵|개)|to taste|pinch", re.IGNORECASE)


_NOISE_NOAMT = re.compile(
    r"연구|활용|리뷰|구매|안내|이벤트|할인|기념|저작권|공동|챕터|질문|꿀팁|도구|클래스|상식|추천|합계|총합|금액|리스트|버전|"
    r"포인트|조건|온도|시간|순서|마무리|성형|팬닝|도안|조리법|요리$|밥$"
)
_EQUIP = re.compile(r"(?:틀|팬|그릇|몰드|깍지|스크래퍼|박스|상자|조명|가랜드|스푼|붓|컵|도시락통|간장통|포장용기|뚜껑)(?:\s*[\(\d].*)?$|\s체$|맛$|(?:이고|히고|이고)$|다면$")


def _is_noise(name: str, raw: str, amount: str | None = None) -> bool:
    import unicodedata
    if amount is None and (_NOISE_NOAMT.search(name) or _EQUIP.search(name)):
        return True
    if amount is None and re.search(r"(?:찌개|해장국|탕|찜|볶음|조림|덮밥|비빔밥|비빔국수|케이크|케익|토스트|샌드위치|전골)$|[가-힣]{2,}국$|^구이$", name):
        return True                                       # 요리 이름(봄동 뼈해장국·갈비찜…)은 재료가 아니다
    if amount is None and (re.match(r"^(?:도|로|를|을|은|는|가|와|과|에|의|용|만)\s", name)
                           or re.search(r"(?:하는|하고|해서|나눠|폭발|스피드|달콤함|오픈)|[가-힣]{2,}으로\b|하나로|[가-힣]로\s*$", name)):
        return True                                       # 문장 조각·요리 제목
    norm = unicodedata.normalize("NFKC", raw)           # 𝙸𝚗𝚜𝚝𝚊𝚐𝚛𝚊𝚖 같은 장식 글꼴을 풀어서 본다
    if re.search(r"#|@|https?://|www\.|\.com|\.kr|네이버|쿠팡|교보문고|예스24|알라딘|인스타|구독|협찬|문의|리뷰|포인트|이벤트|할인|\d[\d,]*\s*원", norm):
        return True                                       # 광고·링크·가격 줄은 이름이 아니라 줄 전체로 본다
    if _NOISE_SUB.search(unicodedata.normalize("NFKC", name)):
        return True
    if re.search(r"(?:거품기|스패[츌출]러|주걱|오븐|반죽기|믹서|저울|냄비|소금통|유산지|호일|채반|분쇄기|블렌더|밀대|[사각머핀]틀)$", name):
        return True                                       # 조리 도구는 재료가 아니다
    if name in ("기", "개", "및") or re.match(r"^\d+\s+[A-Za-z]", name):
        return True
    squeezed = re.sub(r"[\W_]+", "", name)
    if squeezed in _NOISE_EXACT:
        return True
    if name.count(")") != name.count("(") or name.count("]") != name.count("[") or re.match(r"^[\)\]]", name):
        return True                                       # "목록)" 처럼 머리글이 잘려 남은 조각
    if re.search(r"\d+(?:[./]\d+)?\s*(?:" + _UNITS + r")(?![A-Za-z])", name) or re.search(r"\s\+\s", name):
        return True                                       # 이름 안에 분량·'+'가 섞인 합성 줄
    return False


_VOCAB: list[str] | None = None
REVIEW_SINK: list | None = None   # review_vocab.py가 리스트를 넣으면 사전 검사에서 빠진 이름이 쌓인다


def _vocab() -> list[str]:
    """ingredient_vocab.txt(build_vocab.py가 만듦). 없으면 빈 목록 → 이 검사를 건너뛴다."""
    global _VOCAB
    if _VOCAB is None:
        from pathlib import Path
        p = Path(__file__).with_name("ingredient_vocab.txt")
        _VOCAB = [w for w in p.read_text("utf-8").split() if w] if p.exists() else []
    return _VOCAB


# 사전에 없는 재료도 이런 말로 끝나면 재료로 본다(김가루·시나몬 파우더·코셔솔트·참기름·비엔나소세지…)
_ING_SUFFIX = re.compile(
    r"(?:가루|파우더|분말|소금|솔트|오일|기름|유|즙|청|액젓|액|장|소스|케첩|케찹|잼|크림|치즈|버터|초콜릿|초코|쿠키|살|고기|육|햄|소세지|소시지|베이컨|스팸|"
    r"김|밥|면|국수|사리|떡|빵|묵|두부|콩|팥|깨|씨앗|잎|채|순|뿌리|버섯|마늘|고추|파|양파|식초|와인|우유|술|스파이스|시럽|젤리|캔디|"
    r"마시멜로우?|색소|꿀|밤|슈가|시트|초코펜|코팅|청크|안심|광어|단무지|올리브|토마토|감자|고구마|호박|오이|배추|양배추|당근|무|쌀|밀|보리|귀리|오트밀|견과|호두|아몬드|땅콩|커피|차|티백|얼그레이)$"
)


def known_ingredient(name: str) -> bool:
    """이름에 재료 낱말이 들어 있는가. 한 글자 낱말(물·밥·깨…)은 이름 전체가 같을 때만, 두 글자 이상은 부분 일치."""
    voc = _vocab()
    if not voc:
        return True
    flat = re.sub(r"\(.*?\)", "", name).replace(" ", "") or name.replace(" ", "")
    if _ING_SUFFIX.search(flat):
        return True
    for w in voc:
        if len(w) == 1:
            if flat == w:
                return True
        elif w in flat:
            return True
    return False


def _parse_item(text: str, section: str | None) -> dict | None:
    text = re.sub(r"https?://\S+", "", text)
    text = _BULLET.sub("", text).strip()
    text = re.sub(r"^(?:재료|양념|준비물)\s*[:：]\s*", "", re.sub(r"^[^\w(\[]+", "", text)).strip()
    text = re.sub(r"^영상\s*속\s*[\"“”]?", "", text).replace("”", "").strip()  # ▸ 👉 ☆ ️ 같은 앞 장식 제거(\w는 한글·영문·숫자)
    if not text or len(text) > 60 or not re.search(r"[가-힣A-Za-z]", text):
        return None                                       # 구분선(=== ━━━ ㅡㅡㅡ)·이모지만 있는 줄
    m = _AMOUNT.search(text)
    if m:
        name, amount = text[: m.start()].strip(" :-–—·*"), re.sub(r"\s+", " ", m.group("amt")).strip()
    else:
        # "양파 : 1개", "간장 - 2큰술" 같은 구분자 형식. 분량처럼 보일 때만 분리한다.
        mm = re.match(r"^(?P<n>[^:：\-–—]{1,30})\s*[:：\-–—]\s*(?P<a>.+)$", text)
        if mm and len(mm.group("a")) <= 25 and _AMOUNTISH.search(mm.group("a")):
            name, amount = mm.group("n").strip(), mm.group("a").strip()
        else:
            name, amount = text.strip(" :-–—·*"), None
    if amount is None:
        mu = re.match(r"^(?P<n>\D+?)\s+(?P<a>\d+(?:[./~]\d+)?\s*\((?:" + _UNITS + r")\))$", name)
        if mu:
            name, amount = mu.group("n").strip(), mu.group("a")
    if amount is None:
        mn = re.match(r"^(?P<n>\D+?)\s+(?P<a>\d+(?:[./~]\d+)?)$", name)   # "감자 1000" → 이름 감자, 분량 1000(단위 생략)
        if mn:
            name, amount = mn.group("n").strip(), mn.group("a")
    name = re.sub(r"[\s*:：\-–—]+$", "", name).replace('"', "").replace("“", "").replace("”", "")
    name = re.sub(r"\s*등등?$", "", name)                  # "버섯 등등"
    name = re.sub(r"[^\w)\]]+$", "", name)                # 뒤에 붙은 이모지·기호
    if not name or re.fullmatch(r"[\d\s.,~\-/]+", name) or len(name) > 30 or re.match(r"^\d", name):
        return None
    # "(2인분)", "재료(6인분)", "[소스]" 같은 머리글·분량 표기는 재료가 아니다
    if re.fullmatch(r"[\(\[]?\s*\d+\s*(?:인분|인|~\s*\d+\s*인분)\s*[\)\]]?", name) or re.match(r"^[\(\[]", name) or re.search(r"(?:재료|준비물|양념장?)\s*[\(\[]", name) or re.fullmatch(r"(?:재료|준비물|양념장?|소스)\s*[:：]?", name):
        return None
    if _is_noise(name, text, amount):
        return None
    # 분량이 없는데 문장·조리 동작처럼 생겼으면(본문 줄이 섞여 든 경우) 재료가 아니다
    if amount is None and (len(name.split()) >= 4 or re.search(r"(?:요|다|까|죠|네)[.!?~]*$", name) or _ACTION_END.search(name)):
        return None
    # 분량이 없으면 재료 낱말이 들어 있어야 한다(굽는 온도·사용한 틀·맛있게 먹는 팁 같은 안내 줄 제거)
    if amount is None and not known_ingredient(name):
        if REVIEW_SINK is not None:
            REVIEW_SINK.append(name)   # 사전 검수용: 사전 때문에 빠진 이름을 모아 본다(review_vocab.py)
        return None
    return {"name": name, "amount": amount, "raw": text, "section": section}


def parse_ingredients(description: str) -> list[dict]:
    """'재료' 같은 머리글 아래 줄들을 {name, amount, raw, section}으로 읽는다. 빈 줄이 두 번 나오거나 다른 머리글이 나오면 끝."""
    items: list[dict] = []
    section: str | None = None
    active = False
    blank_run = 0
    for raw in (description or "").splitlines():
        line = raw.strip()
        if not line:
            blank_run += 1
            if blank_run >= 2:
                active = False
            continue
        blank_run = 0
        if _TS_LINE.match(line) and not _ING_HEADER.match(line):
            active = False
            continue
        if _OTHER_HEADER.match(line):
            active = False
            continue
        h = _ING_HEADER.match(line)
        if h and re.search(r"재료\s*(?:수|비|값|가격)|준비\s*시간", line):
            h = None  # "재료수: 11가지" 같은 정보 줄은 머리글이 아니다
        # 머리글은 짧은 줄이어야 한다("양념을 넣고 볶아주세요" 같은 문장은 머리글이 아님)
        if h and len(h.group("h").strip()) <= 14 and (not h.group("rest") or len(line) <= 120) and not re.search(r"(?:세요|해요|합니다|습니다|입니다|어요|아요)\W*$", line):
            section = re.sub(r"[\s\[\]【】<>()（）]+", " ", h.group("h")).strip()
            section = re.sub(r"^(?:[\d]+[.)]|[①-⑳⓵-⓾❶-❿])\s*", "", section).strip(" *=:") or section
            active = True
            rest = h.group("rest").strip()
            if re.fullmatch(r"[\(\[]?\s*\d+\s*(?:가지|개|종|종류)?\s*[\)\]]?", rest):
                rest = ""  # "필수 재료 (11가지)"의 개수 표기
            if rest:
                for piece in _split_top_level(rest):
                    it = _parse_item(piece, section)
                    if it:
                        items.append(it)
            continue
        if not active:
            continue
        # 번호가 붙은 긴 문장은 조리 순서이므로 재료 구간이 끝난 것으로 본다
        if re.match(r"^\d+[\.\)]\s+\S", line) and len(line) > 28:
            active = False
            continue
        pieces = _split_top_level(line) if _count_amounts(line) > 1 else [line]
        for piece in pieces:
            it = _parse_item(piece, section)
            if it:
                items.append(it)
    # 한국어 목록이 있으면 같은 설명란의 영어 번역 목록(한글 없는 이름)은 중복이므로 뺀다
    if sum(1 for it in items if re.search(r"[가-힣]", it["name"])) >= 3:
        items = [it for it in items if re.search(r"[가-힣]", it["name"])]
    # 중복 제거(이름+분량)
    seen, out = set(), []
    for it in items:
        key = (it["name"], it["amount"])
        if key not in seen:
            seen.add(key)
            out.append(it)
    return out


def _count_amounts(line: str) -> int:
    return len(re.findall(rf"\d+(?:[./]\d+)?\s*(?:{_UNITS})|약간|적당량", line))


# ── 번호 순서(참고용) ─────────────────────────────────────────────────────
def parse_numbered_steps(description: str) -> list[str]:
    """'1. ...' 형식으로 이어진 조리 순서(타임스탬프가 없어도 있는 경우가 많다). 가장 긴 번호 덩어리를 돌려준다."""
    blocks: list[list[str]] = []
    cur: list[str] = []
    expect = 1
    for raw in (description or "").splitlines():
        line = raw.strip()
        m = re.match(r"^[^\w\n]{0,3}(\d{1,2})[\.\)]\s*(.+)$", line)
        if m and int(m.group(1)) == expect and not _TS_LINE.match(line):
            cur.append(m.group(2).strip())
            expect += 1
        elif not line:
            continue
        else:
            if cur:
                blocks.append(cur)
            cur, expect = [], 1
            m2 = re.match(r"^[^\w\n]{0,3}1[\.\)]\s*(.+)$", line)
            if m2:
                cur, expect = [m2.group(1).strip()], 2
    if cur:
        blocks.append(cur)
    best = max(blocks, key=len, default=[])
    return best if len(best) >= 2 else []
