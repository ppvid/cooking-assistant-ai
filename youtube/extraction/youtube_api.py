"""
app/api/youtube.py
유튜브 영상 URL → 설명글·자막(없으면 소리 받아쓰기) → 로컬 모델 레시피 정리 → 냉장고 스마트 매칭

  POST /youtube/extract   { user_id, url }
        → 영상의 설명글과 한국어 자막(없으면 소리를 받아 적은 글)을 읽고, 로컬 모델이
          제목/채널/요약/재료(계량)/조리 순서를 정리한다. 영상 화면은 보지 않는다.
          정리한 재료를 KG 표준명으로 정규화(match_to_kg)한 뒤 사용자 FridgeStock과 대조해
          보유(in_stock)/부족(missing)으로 나누고, 부족 재료에는 mini_substitutes.csv 기반 대체재를 붙인다.

응답 status:
  OK              정상 추출
  INVALID_URL     유튜브 링크가 아님
  EXTRACT_FAILED  영상에서 재료를 추출하지 못함 (reason에 이유)

외부 API·키가 필요 없다. 추출 방법은 app/services/youtube_local.py 참고. (2026-10-05: Gemini 사용을 모두 걷어냈다.)
"""

import os
import re
import csv
import json
import time
import threading
import uuid
from collections import OrderedDict, deque
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from app.security import acting_user
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from app.database import SessionLocal, FridgeStock
from app.services import youtube_local
from app.services.kg_matching import match_to_kg

load_dotenv()

router = APIRouter(prefix="/youtube", tags=["youtube"])

# data/mini_substitutes.csv 경로 (app/api → ../../data)
_SUBS_CSV = Path(__file__).resolve().parents[2] / "data" / "mini_substitutes.csv"

# 유튜브 영상 ID 추출 (watch?v=, youtu.be/, shorts/, embed/)
# 영상 하나를 정리하는 데 이 맥에서 30~100초가 걸린다. 같은 영상을 다시 누르면 저장해 둔 결과를 쓰고(하루),
# 새로 정리하는 횟수는 사람마다 한 시간에 JORI_YOUTUBE_PER_HOUR번(기본 12)까지만 받는다.
_LIMIT_PER_HOUR = int(os.getenv("JORI_YOUTUBE_PER_HOUR", "12"))
_CACHE_SECONDS, _CACHE_MAX = 24 * 3600, 60
_cache: "OrderedDict[str, tuple[float, dict, str]]" = OrderedDict()
_calls: dict[int, deque] = {}


def _cached(vid: str) -> tuple[dict, str] | None:
    hit = _cache.get(vid)
    if not hit or time.time() - hit[0] > _CACHE_SECONDS:
        _cache.pop(vid, None)
        return None
    _cache.move_to_end(vid)
    return json.loads(json.dumps(hit[1])), hit[2]


def _remember(vid: str, parsed: dict, source: str) -> None:
    _cache[vid] = (time.time(), json.loads(json.dumps(parsed)), source)
    while len(_cache) > _CACHE_MAX:
        _cache.popitem(last=False)


def _allow_peek(user: int) -> bool:
    """시작 때 한도를 미리 확인만 한다(실제로 세는 건 _extract가 한다)."""
    window = _calls.get(user, deque())
    return sum(1 for t in window if time.time() - t <= 3600) < _LIMIT_PER_HOUR


def _allow(user: int) -> bool:
    window = _calls.setdefault(user, deque())
    while window and time.time() - window[0] > 3600:
        window.popleft()
    if len(window) >= _LIMIT_PER_HOUR:
        return False
    window.append(time.time())
    return True


_YT_RE = re.compile(r"(?:youtu\.be/|[?&]v=|/shorts/|/embed/)([\w-]{11})")


# ─────────────────────────────────────────────
# 요청/응답 스키마
# ─────────────────────────────────────────────
class ExtractRequest(BaseModel):
    user_id: int | None = None               # ignored for a signed-in cook: the token decides
    url: str


class VideoInfo(BaseModel):
    url: str
    video_id: str | None = None
    title: str
    channel: str
    thumbnail_url: str | None = None


class StockItem(BaseModel):
    name: str
    amount: str


class MissingItem(BaseModel):
    name: str
    amount: str
    substitute: str | None = None
    substitute_in_fridge: bool = False


class StepItem(BaseModel):
    title: str
    body: str
    sec: int = 0
    start: float | None = None   # 이 단계가 나오는 영상 구간(초). 찾지 못했으면 없다
    end: float | None = None


class Nutrition(BaseModel):
    kcal: int = 0
    protein_g: int = 0
    cost_krw: int = 0
    minutes: int = 0


class IngredientItem(BaseModel):
    name: str
    amount: str
    amount_known: bool = True     # 영상에서 분량이 나왔는지(False면 "적당량"으로 채운 것)


class ExtractResponse(BaseModel):
    status: str
    reason: str = ""      # 추출하지 못했을 때 사용자에게 보여 줄 이유
    reason_code: str = "" # 화면이 구분할 실패 종류: private / collection / no_text / no_recipe / info / model
    source: str = ""      # 어디서 정리했는지: captions / captions-asr / captions-ytdlp / whisper / description
    confidence: str = ""  # good(자막) / careful(자동 자막·소리 받아쓰기) / weak(설명글만)
    notes: list[str] = [] # 화면에 조심할 점으로 보여 줄 문장들
    ingredients: list[IngredientItem] = []   # 영상에 나온 순서대로(보유/부족 구분 없음 — 모바일 앱에는 냉장고가 없다)
    video: VideoInfo | None = None
    summary: list[str] = []
    match_rate: int = 0
    in_stock: list[StockItem] = []
    missing: list[MissingItem] = []
    steps: list[StepItem] = []
    nutrition: Nutrition = Nutrition()


# ─────────────────────────────────────────────
# 대체재 사전 (mini_substitutes.csv): ingredient_a → 최고 유사도 ingredient_b
# ─────────────────────────────────────────────
@lru_cache(maxsize=1)
def _substitute_map() -> dict[str, str]:
    best: dict[str, tuple[str, float]] = {}
    try:
        with open(_SUBS_CSV, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                a = (row.get("ingredient_a") or "").strip()
                b = (row.get("ingredient_b") or "").strip()
                if not a or not b:
                    continue
                try:
                    sim = float(row.get("final_similarity") or 0)
                except ValueError:
                    sim = 0.0
                if a not in best or sim > best[a][1]:
                    best[a] = (b, sim)
    except FileNotFoundError:
        return {}
    return {a: b for a, (b, _) in best.items()}


def _suggest_substitute(name: str, fridge_set: set[str]) -> tuple[str | None, bool]:
    """부족 재료 → (대체재, 그 대체재가 냉장고에 있는지)."""
    subs = _substitute_map()
    cand = subs.get(name)
    if not cand:
        return None, False
    return cand, (cand in fridge_set)


# ─────────────────────────────────────────────
# 영상 → 레시피 (로컬)
# ─────────────────────────────────────────────
def _video_id(url: str) -> str | None:
    m = _YT_RE.search(url or "")
    return m.group(1) if m else None


def _as_int(v) -> int:
    """'320', '320kcal', 3.0, None → 안전하게 정수로. 실패 시 0."""
    if v is None:
        return 0
    if isinstance(v, (int, float)):
        return int(v)
    m = re.search(r"\d[\d,]*", str(v))
    return int(m.group(0).replace(",", "")) if m else 0


# ─────────────────────────────────────────────
# 추출 → 응답
# ─────────────────────────────────────────────
CONFIDENCE = {"captions": "good", "captions-ytdlp": "good", "captions-asr": "careful", "whisper": "careful", "description": "weak"}
SOURCE_NOTES = {"captions-asr": "자동 자막을 바탕으로 정리했어요. 재료 이름이 틀릴 수 있어요.",
                "whisper": "영상 소리를 받아 적어 정리했어요. 재료 이름이 틀릴 수 있어요.",
                "description": "설명글만으로 정리했어요. 영상에서 말로 알려 주는 내용은 빠졌을 수 있어요."}


def _notes(source: str, ingredients: list, steps: list) -> list[str]:
    notes = [SOURCE_NOTES[source]] if source in SOURCE_NOTES else []
    unknown = sum(1 for i in ingredients if not i.amount_known)
    if ingredients and unknown / len(ingredients) >= 0.5:
        notes.append("분량이 절반 넘게 안 나와요. 요리 전에 확인해 주세요.")
    if len(steps) < 3:
        notes.append("조리 순서가 짧게 정리됐어요. 영상을 함께 보면서 만들어 보세요.")
    return notes


def _failed(error: youtube_local.LocalExtractError, source: str = "") -> ExtractResponse:
    return ExtractResponse(status="EXTRACT_FAILED", reason=str(error), reason_code=error.code, source=source)


def _respond(parsed: dict, source: str, vid: str, url: str, user: int) -> ExtractResponse:
    ingredients = [i for i in (parsed.get("ingredients") or []) if isinstance(i, dict)]
    if not ingredients:
        return _failed(youtube_local.LocalExtractError("영상의 설명과 말에서 재료를 찾지 못했어요.", "no_recipe"), source)

    title = (parsed.get("title") or "유튜브 레시피").strip()
    channel = (parsed.get("channel") or "요리 채널").strip()
    summary = [str(s).strip() for s in (parsed.get("summary") or []) if str(s).strip()]

    # 조리 단계 (제목/설명/타이머초)
    steps: list[StepItem] = []
    for st in (parsed.get("steps") or []):
        s_title = str(st.get("title") or "").strip()
        s_body = str(st.get("body") or "").strip()
        if not (s_title or s_body):
            continue
        steps.append(StepItem(title=s_title or "조리", body=s_body, sec=_as_int(st.get("minutes")) * 60))
    # 단계마다 영상 구간(자막·받아쓰기 시각과 맞춰 본다). 못 찾은 단계는 그대로 둔다.
    try:
        from app.services.youtube_clips import align
        timeline = [{"start": x[0], "end": x[1], "text": x[2]} for x in (parsed.get("_timeline") or [])]
        for step, clip in zip(steps, align([f"{s.title} {s.body}" for s in steps], timeline, float(parsed.get("_seconds") or 0))):
            if clip:
                step.start, step.end = clip["start"], clip["end"]
    except Exception:
        pass

    # 영양/비용 추정치
    n = parsed.get("nutrition") or {}
    nutrition = Nutrition(
        kcal=_as_int(n.get("kcal")), protein_g=_as_int(n.get("protein_g")),
        cost_krw=_as_int(n.get("cost_krw")), minutes=_as_int(n.get("minutes")),
    )

    # 사용자 냉장고 재고 로드 (KG 표준명 집합)
    db = SessionLocal()
    try:
        stocks = db.query(FridgeStock).filter(FridgeStock.user_id == user).all()
        fridge_set = {s.ingredient_name for s in stocks}
    finally:
        db.close()

    # 영상 순서의 재료 목록(모바일용)은 영상에 나온 이름 그대로 둔다. 재료 이름을 지식 그래프 이름으로 맞추는 match_to_kg는
    # 냉장고 재료용이라 "다진 마늘"→"마", "쪽파"→"대파", "김치국물"→"김"처럼 뜻이 바뀐다(시험 재료 330개 중 102개).
    # 보유/부족 분류(웹 앱의 냉장고 대조)에만 표준 이름을 쓴다.
    in_stock: list[StockItem] = []
    missing: list[MissingItem] = []
    listed: list[IngredientItem] = []
    seen: set[str] = set()
    seen_std: set[str] = set()
    for ing in ingredients:
        raw = " ".join(str(ing.get("name") or "").split())
        said = str(ing.get("amount") or "").strip()
        amount = said or "적당량"
        if not raw:
            continue
        if raw not in seen:
            seen.add(raw)
            known = ing.get("amount_known")
            listed.append(IngredientItem(name=raw, amount=amount,
                amount_known=known if type(known) is bool else bool(said) and said != "적당량"))
        match = match_to_kg(raw)
        std = match[0] if match else raw
        if std in seen_std:
            continue
        seen_std.add(std)
        if std in fridge_set:
            in_stock.append(StockItem(name=std, amount=amount))
        else:
            sub, in_fridge = _suggest_substitute(std, fridge_set)
            missing.append(MissingItem(name=std, amount=amount, substitute=sub, substitute_in_fridge=in_fridge))

    total = len(in_stock) + len(missing)
    match_rate = round(len(in_stock) / total * 100) if total else 0
    return ExtractResponse(
        status="OK", source=source, confidence=CONFIDENCE.get(source, "careful"),
        notes=_notes(source, listed, steps) + [n for n in parsed.get("_quantity_notes", []) if isinstance(n, str)],
        ingredients=listed,
        video=VideoInfo(url=url, video_id=vid, title=title, channel=channel, thumbnail_url=f"https://img.youtube.com/vi/{vid}/hqdefault.jpg"),
        summary=summary, match_rate=match_rate, in_stock=in_stock, missing=missing, steps=steps, nutrition=nutrition,
    )


def _extract(vid: str, user: int, progress=None) -> tuple[dict, str]:
    """(정리한 레시피, 글 출처). 같은 영상은 하루 동안 저장해 둔 결과를 쓰고, 새로 정리하는 횟수는 사람마다 제한한다.
    영상 탓에 못 하면 LocalExtractError, 이 기능을 지금 못 쓰면 LocalUnavailable, 너무 자주면 HTTPException 429."""
    hit = _cached(vid)
    if hit:
        return hit
    if not _allow(user):
        raise HTTPException(status_code=429, detail="유튜브 가져오기를 너무 자주 했어요. 잠시 후 다시 해 주세요.")
    parsed = youtube_local.extract_local(vid, progress)
    source = parsed.pop("_source", "local")
    _remember(vid, parsed, source)
    return parsed, source


UNAVAILABLE = "유튜브 가져오기를 지금은 쓸 수 없어요. 잠시 후 다시 해 주세요."


# ─────────────────────────────────────────────
# 엔드포인트
# ─────────────────────────────────────────────
@router.post("/extract", response_model=ExtractResponse,
             summary="유튜브 영상 → 레시피 추출 (끝날 때까지 기다린다. 앱은 아래 /jobs를 쓴다)")
async def extract_recipe(req: ExtractRequest, request: Request):
    vid = _video_id(req.url)
    if not vid:
        return ExtractResponse(status="INVALID_URL")
    user = acting_user(request, req.user_id)
    try:
        parsed, source = await run_in_threadpool(_extract, vid, user)
    except youtube_local.LocalExtractError as error:
        return _failed(error, "local")
    except youtube_local.LocalUnavailable:
        raise HTTPException(status_code=503, detail=UNAVAILABLE)
    return await run_in_threadpool(_respond, parsed, source, vid, req.url, user)


# 긴 작업(30~100초)이라 앱은 작업을 만들고 진행 단계를 물어본다. 단계: queued → info → captions → (speech) → writing → done
JOB_KEEP_SECONDS = 3600
_jobs: dict[str, dict] = {}


def _work(job_id: str, vid: str, url: str, user: int) -> None:
    job = _jobs[job_id]
    set_stage = lambda stage: job.update(stage=stage)
    try:
        parsed, source = _extract(vid, user, set_stage)
        job.update(response=_respond(parsed, source, vid, url, user).model_dump(), status="done", stage="done")
    except youtube_local.LocalExtractError as error:
        job.update(response=_failed(error, "local").model_dump(), status="done", stage="done")
    except youtube_local.LocalUnavailable:
        job.update(status="failed", stage="failed", error=UNAVAILABLE)
    except HTTPException as error:
        job.update(status="failed", stage="failed", error=str(error.detail))
    except Exception:
        job.update(status="failed", stage="failed", error="유튜브 가져오기에 실패했어요. 잠시 후 다시 해 주세요.")


@router.post("/jobs", summary="유튜브 영상 → 레시피 추출 작업 시작")
async def start_job(req: ExtractRequest, request: Request):
    user = acting_user(request, req.user_id)
    now = time.time()
    for key in [k for k, j in _jobs.items() if now - j["at"] > JOB_KEEP_SECONDS]:
        _jobs.pop(key, None)
    vid = _video_id(req.url)
    job_id = uuid.uuid4().hex
    if not vid:
        _jobs[job_id] = {"user": user, "at": now, "status": "done", "stage": "done", "response": ExtractResponse(status="INVALID_URL").model_dump()}
    else:
        if not _cached(vid) and not _allow_peek(user):
            raise HTTPException(status_code=429, detail="유튜브 가져오기를 너무 자주 했어요. 잠시 후 다시 해 주세요.")
        _jobs[job_id] = {"user": user, "at": now, "status": "running", "stage": "queued"}
        threading.Thread(target=_work, args=(job_id, vid, req.url, user), daemon=True).start()
    return {"job_id": job_id}


class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=12000)


def _work_text(job_id: str, text: str, user: int) -> None:
    job = _jobs[job_id]
    try:
        parsed = youtube_local.extract_text(text, lambda stage: job.update(stage=stage))
        response = _respond(parsed, "text", "", "", user)
        if response.video:
            response.video.thumbnail_url = None
            response.video.video_id = None
        job.update(response=response.model_dump(), status="done", stage="done")
    except youtube_local.LocalExtractError as error:
        job.update(response=_failed(error, "text").model_dump(), status="done", stage="done")
    except youtube_local.LocalUnavailable:
        job.update(status="failed", stage="failed", error=UNAVAILABLE)
    except Exception:
        job.update(status="failed", stage="failed", error="글을 요리 카드로 바꾸지 못했어요. 잠시 후 다시 해 주세요.")


@router.post("/text-jobs", summary="직접 적은 글 → 레시피 정리 작업 시작(진행은 /jobs/{id}로 묻는다)")
async def start_text_job(req: TextRequest, request: Request):
    user = acting_user(request, None)
    if not _allow(user):
        raise HTTPException(status_code=429, detail="유튜브 가져오기를 너무 자주 했어요. 잠시 후 다시 해 주세요.")
    job_id = uuid.uuid4().hex
    _jobs[job_id] = {"user": user, "at": time.time(), "status": "running", "stage": "queued"}
    threading.Thread(target=_work_text, args=(job_id, req.text, user), daemon=True).start()
    return {"job_id": job_id}


@router.get("/jobs/{job_id}", summary="유튜브 추출 작업의 진행 단계와 결과")
async def job_status(job_id: str, request: Request):
    user = acting_user(request, None)
    job = _jobs.get(job_id)
    if not job or job["user"] != user:
        raise HTTPException(status_code=404, detail="작업을 찾지 못했어요.")
    return {"job_id": job_id, "status": job["status"], "stage": job["stage"], "response": job.get("response"), "error": job.get("error")}
