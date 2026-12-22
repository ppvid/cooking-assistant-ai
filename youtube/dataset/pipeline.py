#!/usr/bin/env python3
"""요리 유튜브 타임라인 데이터셋 자동 구축 파이프라인 (Phase 1).

  1) discover  검색어·채널·영상 시드에서 후보를 모으고, 설명란에 타임스탬프+재료가 있는 채널을 골라 영상을 늘린다.
  2) fetch     통과한 영상의 한국어 자막(수동 우선, 없으면 자동 생성)을 타임스탬프와 함께 내려받는다.
  3) build     [시각 + 단계 설명 + 그 구간 자막] 정답셋 JSON을 만들고 품질 검사로 걸러 낸다.
  4) run       위 셋을 차례로. 모든 단계는 디스크에 캐시해서 다시 돌리면 이어서 한다.

사용 예
  python3 pipeline.py run --max-candidates 150
  python3 pipeline.py discover --channel https://www.youtube.com/@채널핸들 --query "자취 요리 레시피"
  python3 pipeline.py build            # 임계값만 바꿔서 정답셋 다시 만들기(네트워크 안 씀)

환경 변수 (선택)
  YT_PROXY_URL   자막 요청이 IP 차단될 때 쓸 프록시 (http://user:pass@host:port)
  YT_COOKIES     yt-dlp용 쿠키 파일(봇 확인에 걸릴 때)
  YTDLP          yt-dlp 실행 파일 경로
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import desc_parser as dp  # noqa: E402

VERSION = "1.0"
HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE.parents[1] / "datasets" / "youtube-timeline"

DEFAULT_CONFIG = {
    "queries": [
        "레시피 타임스탬프 재료 계량",
        "집밥 레시피 재료 만드는 법 00:00",
        "초간단 요리 레시피 재료 목록",
        "자취 요리 레시피",
        "백종원 레시피",
        "한식 반찬 레시피 재료",
        "찌개 국 레시피 재료 순서",
        "볶음 요리 레시피 재료 순서",
        "면 요리 파스타 레시피 재료",
        "에어프라이어 레시피 재료",
        "디저트 베이킹 레시피 재료",
        "도시락 레시피 재료",
    ],
    "channels": [],            # 반드시 포함할 채널 URL(@핸들 또는 /channel/UC...)
    "videos": [],              # 반드시 포함할 영상 ID/URL
    "per_query": 25,           # 검색어당 후보 수
    "per_channel": 30,         # 선정 채널에서 늘릴 최근 영상 수
    "max_candidates": 1500,     # 후보 영상 총량 상한
    "channel_min_hits": 1,     # 채널 선정: 설명 조건을 통과한 영상이 최소 이만큼
    "max_expand_channels": 40, # 확장할 채널 수 상한(통과 영상 많은 순)
    "channel_min_rate": 0.5,   # 채널 선정: 조사한 영상 중 통과 비율
    "channel_min_manual_hits": 0,  # 채널 선정: 설명 조건 통과 영상 중 수동 자막(언어 무관)이 있는 영상 최소 수. 0이면 안 봄
    "languages": ["ko", "ko-KR"],
    "allow_generated": True,   # 수동 자막이 없을 때 자동 생성 자막 허용
    "meta_workers": 2,
    "meta_delay": [0.8, 2.0],        # 메타 요청 사이 대기(초). 너무 빠르면 IP가 막힌다
    "transcript_delay": [1.0, 2.5],  # 자막 요청 사이 대기(초)
    "filters": {
        "min_steps": 4,             # 요리 단계(인트로·완성 제외) 최소 개수
        "min_ingredients": 3,
        "min_desc_hangul_ratio": 0.15,   # 설명란이 한국어인지(영어 영상에 한국어 번역 자막이 붙은 경우 제외)
        "min_transcript_hangul_ratio": 0.5,  # 자막 본문이 한국어인지(외국어 영상의 한국어 번역 자막 제외)
        "max_duration": 3600,
        "min_transcript_coverage": 0.6,  # 단계 중 자막이 붙은 비율
        "min_mean_align": 0.15,          # 단계 설명 단어가 그 구간 자막에 나오는 평균 비율
        "min_segment_chars": 8,
        "align_margin_sec": 5,
    },
    "include_segments": True,
}


# ── 공용 ─────────────────────────────────────────────────────────────────
def log(*a):
    print(*a, file=sys.stderr, flush=True)


def load_config(path: str | None) -> dict:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    p = Path(path) if path else HERE / "config.json"
    if p.exists():
        user = json.loads(p.read_text("utf-8"))
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg


def ytdlp() -> str:
    return os.getenv("YTDLP") or shutil.which("yt-dlp") or "/opt/anaconda3/bin/yt-dlp"


class RateLimited(Exception):
    """YouTube가 요청을 막고 있다(봇 확인·429). 영상 탓이 아니므로 캐시하지 않고 잠시 쉬어야 한다."""


def run_json(args: list[str], timeout: int = 90):
    extra = ["--cookies", os.environ["YT_COOKIES"]] if os.getenv("YT_COOKIES") else []
    r = subprocess.run([ytdlp(), "--no-warnings", *extra, *args], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0 or not r.stdout.strip():
        msg = (r.stderr or "yt-dlp failed").strip().splitlines()[-1][:300]
        if re.search(r"Sign in to confirm|HTTP Error 429|Too Many Requests|rate.?limit", msg, re.I):
            raise RateLimited(msg)
        raise RuntimeError(msg)
    return json.loads(r.stdout)


def vid_from(s: str) -> str | None:
    m = re.search(r"(?:v=|youtu\.be/|shorts/)([\w-]{11})", s) or re.fullmatch(r"([\w-]{11})", s.strip())
    return m.group(1) if m else None


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), "utf-8")
    tmp.replace(path)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return default


class Paths:
    def __init__(self, out: Path):
        self.out = out
        self.meta = out / "raw" / "meta"
        self.transcript = out / "raw" / "transcript"
        self.candidates = out / "candidates.json"
        self.channels = out / "channels.json"
        self.gt_dir = out / "ground_truth"
        self.gt_jsonl = out / "ground_truth.jsonl"
        self.rejected = out / "rejected.jsonl"
        self.report_json = out / "report.json"
        self.report_md = out / "report.md"


# ── 1) 후보 수집 ─────────────────────────────────────────────────────────
KEEP_META = ("id", "title", "channel", "channel_id", "channel_url", "uploader", "duration", "upload_date", "language",
             "view_count", "like_count", "categories", "tags", "description", "webpage_url")


def search(query: str, n: int) -> list[dict]:
    # http로 시작하면 검색 결과 URL 그대로(예: 자막(CC) 필터 sp=EgIoAQ%3D%3D를 붙인 YouTube 검색 주소)
    if query.startswith("http"):
        d = run_json(["--flat-playlist", "-J", "--playlist-end", str(n), query], timeout=120)
    else:
        d = run_json(["--flat-playlist", "-J", f"ytsearch{n}:{query}"], timeout=120)
    return [e for e in d.get("entries", []) if e and e.get("id")]


def list_channel(url: str, n: int) -> list[dict]:
    url = url.rstrip("/")
    if not url.endswith("/videos"):
        url += "/videos"
    d = run_json(["--flat-playlist", "-J", "--playlist-end", str(n), url], timeout=120)
    ch_id = d.get("channel_id") or d.get("uploader_id")
    return [{**e, "channel_id": e.get("channel_id") or ch_id, "channel": e.get("channel") or d.get("channel")}
            for e in d.get("entries", []) if e and e.get("id")]


def fetch_meta(paths: Paths, vid: str) -> dict:
    f = paths.meta / f"{vid}.json"
    cached = read_json(f)
    if cached is not None:
        return cached
    try:
        d = run_json(["-J", "--skip-download", "--no-playlist", f"https://www.youtube.com/watch?v={vid}"], timeout=120)
        meta = {k: d.get(k) for k in KEEP_META}
        meta["has_subtitles"] = bool(d.get("subtitles"))
        meta["has_auto_captions"] = bool(d.get("automatic_captions"))
        meta["ytdlp_chapters"] = [{"start": c.get("start_time"), "title": c.get("title")} for c in (d.get("chapters") or [])]
    except Exception as e:  # 비공개·삭제 등은 영구 실패로 캐시
        msg = str(e)
        if re.search(r"private|unavailable|removed|terminated|not available|members", msg, re.I):
            meta = {"id": vid, "error": msg}
        else:
            raise
    write_json(f, meta)
    return meta


def analyze_description(meta: dict, cfg: dict) -> dict:
    """설명란이 '타임스탬프 + 재료' 조건을 만족하는지 본다."""
    desc = meta.get("description") or ""
    steps = dp.parse_timestamps(desc, meta.get("duration"))
    ings = dp.parse_ingredients(desc)
    n_steps = sum(1 for s in steps if s["kind"] == "step")
    f = cfg["filters"]
    letters = re.findall(r"[가-힣A-Za-z]", desc)
    ko_ratio = len(re.findall(r"[가-힣]", desc)) / len(letters) if letters else 0.0
    return {"n_timeline": len(steps), "n_steps": n_steps, "n_ingredients": len(ings), "ko_ratio": round(ko_ratio, 2),
            "ok": n_steps >= f["min_steps"] and len(ings) >= f["min_ingredients"] and ko_ratio >= f["min_desc_hangul_ratio"]}


def get_metas(paths: Paths, cfg: dict, ids: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    todo = [v for v in ids if not (paths.meta / f"{v}.json").exists()]
    log(f"  메타데이터: 캐시 {len(ids) - len(todo)} / 새로 받기 {len(todo)}")

    state = {"limited": 0}

    def one(v):
        if state["limited"] >= 3:   # 차단 중이면 더 두드리지 않는다
            return v, None
        try:
            time.sleep(random.uniform(*cfg["meta_delay"]))
            m = fetch_meta(paths, v)
            state["limited"] = 0
            return v, m
        except RateLimited as e:
            state["limited"] += 1
            log(f"    ! {v} 요청 제한({state['limited']}/3): {str(e)[:80]}")
            return v, None
        except Exception as e:
            log(f"    ! {v} 메타 실패: {str(e)[:100]}")
            return v, None

    with ThreadPoolExecutor(max_workers=cfg["meta_workers"]) as ex:
        for i, (v, m) in enumerate(ex.map(one, ids), 1):
            if m and not m.get("error"):
                out[v] = m
            if i % 25 == 0:
                log(f"    {i}/{len(ids)}")
    if state["limited"] >= 3:
        raise SystemExit("YouTube가 요청을 제한 중입니다. 잠시(수십 분) 뒤 같은 명령을 다시 실행하면 캐시 이후부터 이어서 받습니다. 계속되면 YT_COOKIES(쿠키 파일)·YT_PROXY_URL을 설정하세요.")
    return out


def discover(paths: Paths, cfg: dict, args) -> None:
    log("[1/3] 후보 수집")
    cand: dict[str, dict] = {}

    def add(e: dict, origin: str):
        vid = e.get("id")
        if vid and vid not in cand and len(cand) < cfg["max_candidates"]:
            cand[vid] = {"channel_id": e.get("channel_id"), "channel": e.get("channel"), "origin": origin}

    for v in cfg["videos"]:
        vid = vid_from(v)
        if vid:
            add({"id": vid}, "seed_video")
    for url in cfg["channels"]:
        try:
            for e in list_channel(url, cfg["per_channel"]):
                add(e, "seed_channel")
            log(f"  채널 시드 {url}")
        except Exception as e:
            log(f"  ! 채널 {url} 실패: {e}")
    for q in cfg["queries"]:
        try:
            for e in search(q, cfg["per_query"]):
                add(e, f"search:{q}")
        except Exception as e:
            log(f"  ! 검색 '{q}' 실패: {e}")
        log(f"  검색 '{q}' → 누적 후보 {len(cand)}")
    write_json(paths.candidates, cand)

    # 후보 메타를 받아 채널별로 설명란 조건 통과율을 센다.
    log("[2/3] 후보 설명란 조사 → 채널 선정")
    metas = get_metas(paths, cfg, list(cand))
    stats: dict[str, dict] = defaultdict(lambda: {"probed": 0, "ok": 0, "ok_manual": 0, "name": None, "url": None, "ok_ids": []})
    for vid, m in metas.items():
        cid = m.get("channel_id") or cand[vid].get("channel_id") or "?"
        s = stats[cid]
        s["name"] = m.get("channel") or s["name"]
        s["url"] = m.get("channel_url") or s["url"]
        s["probed"] += 1
        if analyze_description(m, cfg)["ok"]:
            s["ok"] += 1
            s["ok_manual"] += bool(m.get("has_subtitles"))
            s["ok_ids"].append(vid)
    selected = []
    for cid, s in sorted(stats.items(), key=lambda kv: (-kv[1]["ok"], -kv[1]["ok"] / max(kv[1]["probed"], 1))):
        s["rate"] = round(s["ok"] / s["probed"], 3) if s["probed"] else 0
        forced = any(c.get("origin") == "seed_channel" and c.get("channel_id") == cid for c in cand.values())
        s["selected"] = forced or (s["ok"] >= cfg["channel_min_hits"] and s["rate"] >= cfg["channel_min_rate"]
                                   and s["ok_manual"] >= cfg.get("channel_min_manual_hits", 0))
        if s["selected"] and len(selected) < cfg["max_expand_channels"]:
            selected.append(cid)
        else:
            s["selected"] = False
    write_json(paths.channels, dict(sorted(stats.items(), key=lambda kv: -kv[1]["ok"])))
    log(f"  채널 {len(stats)}개 중 {len(selected)}개 선정")

    # 선정 채널의 최근 영상으로 늘린다.
    log("[3/3] 선정 채널 영상 확장")
    added = 0
    for cid in selected:
        if cid == "?" or len(cand) >= cfg["max_candidates"]:
            continue
        try:
            for e in list_channel(f"https://www.youtube.com/channel/{cid}", cfg["per_channel"]):
                if e["id"] not in cand:
                    add(e, "expanded")
                    added += 1
        except Exception as e:
            log(f"  ! 확장 실패 {cid}: {str(e)[:100]}")
    write_json(paths.candidates, cand)
    log(f"  확장으로 +{added} → 후보 {len(cand)}")
    get_metas(paths, cfg, list(cand))
    # 확장분까지 포함해 채널 통계를 다시 쓴다.
    refresh_channel_stats(paths, cfg)


def refresh_channel_stats(paths: Paths, cfg: dict) -> None:
    prev = read_json(paths.channels, {}) or {}
    stats: dict[str, dict] = defaultdict(lambda: {"probed": 0, "ok": 0, "name": None, "url": None})
    for f in paths.meta.glob("*.json"):
        m = read_json(f)
        if not m or m.get("error"):
            continue
        cid = m.get("channel_id") or "?"
        s = stats[cid]
        s["name"], s["url"] = m.get("channel") or s["name"], m.get("channel_url") or s["url"]
        s["probed"] += 1
        s["ok"] += analyze_description(m, cfg)["ok"]
    for cid, s in stats.items():
        s["rate"] = round(s["ok"] / s["probed"], 3) if s["probed"] else 0
        s["selected"] = bool(prev.get(cid, {}).get("selected"))
    write_json(paths.channels, dict(sorted(stats.items(), key=lambda kv: -kv[1]["ok"])))


# ── 2) 자막 ──────────────────────────────────────────────────────────────
class Blocked(Exception):
    pass


def fetch_transcript(vid: str, cfg: dict) -> dict:
    """수동 자막 우선, 없으면 자동 생성(허용 시). 영구 실패는 {"error":...}로, 일시 차단은 Blocked 예외."""
    from youtube_transcript_api import YouTubeTranscriptApi
    from youtube_transcript_api import _errors as E

    proxy = os.getenv("YT_PROXY_URL")
    if proxy:
        from youtube_transcript_api.proxies import GenericProxyConfig
        api = YouTubeTranscriptApi(proxy_config=GenericProxyConfig(http_url=proxy, https_url=proxy))
    else:
        api = YouTubeTranscriptApi()
    langs = cfg["languages"]
    try:
        tl = api.list(vid)
        try:
            t, kind = tl.find_manually_created_transcript(langs), "manual"
        except E.NoTranscriptFound:
            if not cfg["allow_generated"]:
                return {"video_id": vid, "error": "no_manual_ko"}
            t, kind = tl.find_generated_transcript(langs), "generated"
        fetched = t.fetch()
    except E.TranscriptsDisabled:
        return {"video_id": vid, "error": "disabled"}
    except E.NoTranscriptFound:
        return {"video_id": vid, "error": "no_ko"}
    except (E.VideoUnavailable, E.VideoUnplayable, E.AgeRestricted, E.InvalidVideoId):
        return {"video_id": vid, "error": "unavailable"}
    except (E.RequestBlocked, E.IpBlocked) as e:
        raise Blocked("IP 차단")
    snippets = [{"start": round(s.start, 2), "duration": round(s.duration, 2), "text": s.text} for s in fetched]
    return {"video_id": vid, "type": kind, "language": t.language_code, "snippets": snippets}


def fetch_all_transcripts(paths: Paths, cfg: dict, only_ok_desc: bool = True) -> None:
    log("[자막] 설명 조건 통과 영상의 한국어 자막 받기")
    ids = []
    for f in sorted(paths.meta.glob("*.json")):
        m = read_json(f)
        if not m or m.get("error"):
            continue
        if only_ok_desc and not analyze_description(m, cfg)["ok"]:
            continue
        lang = (m.get("language") or "ko")
        if not lang.startswith("ko"):
            continue
        if not (m.get("has_subtitles") or m.get("has_auto_captions")):
            write_json(paths.transcript / f"{m['id']}.json", {"video_id": m["id"], "error": "no_caption_tracks"})
            continue
        if not cfg["allow_generated"] and not m.get("has_subtitles"):
            # 수동 자막만 받을 때, 메타에 수동 자막이 하나도 없으면 자막 요청을 보내지 않는다.
            write_json(paths.transcript / f"{m['id']}.json", {"video_id": m["id"], "error": "no_manual_subs_meta"})
            continue
        ids.append(m["id"])
    todo = [v for v in ids if not (paths.transcript / f"{v}.json").exists()]
    log(f"  대상 {len(ids)} / 새로 받기 {len(todo)}")
    blocks = 0
    for i, v in enumerate(todo, 1):
        try:
            rec = fetch_transcript(v, cfg)
            blocks = 0
        except Blocked as e:
            blocks += 1
            wait = min(300, 20 * 2 ** blocks)
            log(f"  ! 요청 차단({blocks}) {str(e)[:80]} → {wait}초 대기")
            if blocks >= 3:
                log("  ! 계속 차단돼 중단합니다. 나중에 다시 run 하거나 YT_PROXY_URL을 설정하세요.")
                return
            time.sleep(wait)
            continue
        except Exception as e:
            log(f"  ! {v} 자막 실패(재시도 대상): {str(e)[:100]}")
            continue
        write_json(paths.transcript / f"{v}.json", rec)
        tag = rec.get("error") or f"{rec['type']} {len(rec['snippets'])}줄"
        log(f"  [{i}/{len(todo)}] {v} {tag}")
        time.sleep(random.uniform(*cfg["transcript_delay"]))


# ── 3) 정답셋 ────────────────────────────────────────────────────────────
_NOISE = re.compile(r"\[[^\]]{1,12}\]|\([^)]{1,8}\)|[♪♬♩]+|>>+|​")


def clean_text(t: str) -> str:
    return re.sub(r"\s+", " ", _NOISE.sub(" ", t.replace("\n", " "))).strip()


_TOKEN = re.compile(r"[가-힣A-Za-z0-9]+")


def align_score(description: str, window_text: str) -> float | None:
    """단계 설명의 단어(앞 2글자)가 그 구간 자막에 얼마나 나오는지. 설명이 너무 짧으면 None."""
    toks = [t for t in _TOKEN.findall(description) if len(t) >= 2]
    if not toks:
        return None
    text = window_text.replace(" ", "")
    hit = sum(1 for t in toks if t[:2] in text)
    return round(hit / len(toks), 3)


def build_record(meta: dict, tr: dict, cfg: dict) -> dict:
    f = cfg["filters"]
    duration = meta.get("duration") or 0
    desc = meta.get("description") or ""
    steps = dp.parse_timestamps(desc, duration)
    ings = dp.parse_ingredients(desc)
    snippets = [{**s, "text": clean_text(s["text"])} for s in tr["snippets"]]
    snippets = [s for s in snippets if s["text"]]
    last_end = max((s["start"] + s["duration"] for s in snippets), default=0)
    video_end = duration or last_end

    timeline = []
    for i, st in enumerate(steps):
        end = steps[i + 1]["start"] if i + 1 < len(steps) else max(video_end, st["start"] + 1)
        segs = [s for s in snippets if st["start"] <= s["start"] + s["duration"] / 2 < end]
        margin = f["align_margin_sec"]
        near = " ".join(s["text"] for s in snippets if st["start"] - margin <= s["start"] + s["duration"] / 2 < end + margin)
        text = " ".join(s["text"] for s in segs)
        row = {
            "index": i, "start": st["start"], "end": end, "start_ts": dp.seconds_to_ts(st["start"]),
            "description": st["description"], "kind": st["kind"],
            "transcript_text": text,
            "align_score": align_score(st["description"], near) if st["kind"] == "step" else None,
        }
        if cfg["include_segments"]:
            row["segments"] = [{"start": s["start"], "duration": s["duration"], "text": s["text"]} for s in segs]
        timeline.append(row)

    core = [t for t in timeline if t["kind"] == "step"]
    with_text = [t for t in core if len(t["transcript_text"].replace(" ", "")) >= f["min_segment_chars"]]
    coverage = round(len(with_text) / len(core), 3) if core else 0.0
    aligns = [t["align_score"] for t in core if t["align_score"] is not None]
    mean_align = round(sum(aligns) / len(aligns), 3) if aligns else 0.0

    all_text = "".join(s["text"] for s in snippets)
    letters = re.findall(r"[가-힣A-Za-z]", all_text)
    tr_ko = round(len(re.findall(r"[가-힣]", all_text)) / len(letters), 3) if letters else 0.0

    reasons = []
    if tr_ko < f["min_transcript_hangul_ratio"]:
        reasons.append(f"transcript_hangul<{f['min_transcript_hangul_ratio']} ({tr_ko})")
    if len(core) < f["min_steps"]:
        reasons.append(f"steps<{f['min_steps']} ({len(core)})")
    if len(ings) < f["min_ingredients"]:
        reasons.append(f"ingredients<{f['min_ingredients']} ({len(ings)})")
    if duration and duration > f["max_duration"]:
        reasons.append("too_long")
    if coverage < f["min_transcript_coverage"]:
        reasons.append(f"transcript_coverage<{f['min_transcript_coverage']} ({coverage})")
    if mean_align < f["min_mean_align"]:
        reasons.append(f"mean_align<{f['min_mean_align']} ({mean_align})")

    return {
        "video_id": meta["id"],
        "url": f"https://www.youtube.com/watch?v={meta['id']}",
        "title": meta.get("title"), "channel": meta.get("channel"), "channel_id": meta.get("channel_id"),
        "duration": duration, "upload_date": meta.get("upload_date"),
        "transcript": {"type": tr["type"], "language": tr["language"], "n_snippets": len(snippets),
                       "chars": sum(len(s["text"]) for s in snippets),
                       "hangul_ratio": tr_ko},
        "ingredients": ings,
        "description_steps": dp.parse_numbered_steps(desc),
        "timeline": timeline,
        "quality": {"n_steps": len(core), "n_ingredients": len(ings), "transcript_coverage": coverage,
                    "mean_align": mean_align, "passed": not reasons, "reasons": reasons},
        "source": {"pipeline_version": VERSION, "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds")},
    }


def build_all(paths: Paths, cfg: dict) -> dict:
    log("[정답셋] 설명란 타임라인 × 자막 매칭")
    paths.gt_dir.mkdir(parents=True, exist_ok=True)
    for old in paths.gt_dir.glob("*.json"):
        old.unlink()
    passed, rejected = [], []
    counts: Counter = Counter()
    for f in sorted(paths.meta.glob("*.json")):
        m = read_json(f)
        if not m or m.get("error"):
            counts["meta_error"] += 1
            continue
        counts["videos"] += 1
        da = analyze_description(m, cfg)
        if not da["ok"]:
            counts["desc_no_timeline_or_ingredients"] += 1
            continue
        counts["desc_ok"] += 1
        tr = read_json(paths.transcript / f"{m['id']}.json")
        if tr is None:
            counts["transcript_not_fetched"] += 1
            continue
        if tr.get("error"):
            counts[f"transcript_{tr['error']}"] += 1
            continue
        rec = build_record(m, tr, cfg)
        if rec["quality"]["passed"]:
            passed.append(rec)
            write_json(paths.gt_dir / f"{rec['video_id']}.json", rec)
        else:
            rejected.append({k: rec[k] for k in ("video_id", "url", "title", "channel")} | {"quality": rec["quality"]})
    with paths.gt_jsonl.open("w", encoding="utf-8") as fh:
        for r in passed:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with paths.rejected.open("w", encoding="utf-8") as fh:
        for r in rejected:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts["built"] = len(passed) + len(rejected)
    counts["passed"] = len(passed)
    counts["rejected_quality"] = len(rejected)
    report(paths, counts, passed, rejected)
    return dict(counts)


def report(paths: Paths, counts: Counter, passed: list[dict], rejected: list[dict]) -> None:
    by_ch = Counter(r["channel"] for r in passed)
    steps = sum(r["quality"]["n_steps"] for r in passed)
    reasons = Counter(re.sub(r"\s*\(.*\)", "", x) for r in rejected for x in r["quality"]["reasons"])
    gen = Counter(r["transcript"]["type"] for r in passed)
    rep = {"counts": dict(counts), "passed_videos": len(passed), "passed_steps": steps,
           "transcript_type": dict(gen), "reject_reasons": dict(reasons), "by_channel": dict(by_ch.most_common())}
    write_json(paths.report_json, rep)
    md = ["# 유튜브 타임라인 정답셋 보고서", "",
          f"- 정답셋 통과 영상 **{len(passed)}개**, 단계 **{steps}개**",
          f"- 자막 종류: {dict(gen)}", "", "## 단계별 개수", ""]
    md += [f"- {k}: {v}" for k, v in counts.items()]
    md += ["", "## 품질 검사 탈락 사유", ""] + [f"- {k}: {v}" for k, v in reasons.most_common()]
    md += ["", "## 채널별 통과", ""] + [f"- {k}: {v}" for k, v in by_ch.most_common()]
    paths.report_md.write_text("\n".join(md) + "\n", "utf-8")
    log("\n".join(md))


# ── CLI ──────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["discover", "fetch", "build", "run"])
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--config")
    ap.add_argument("--query", action="append", help="검색어 추가(여러 번 가능). 지정하면 기본 검색어를 대체")
    ap.add_argument("--channel", action="append", help="반드시 포함할 채널 URL")
    ap.add_argument("--video", action="append", help="반드시 포함할 영상 ID/URL")
    ap.add_argument("--per-query", type=int)
    ap.add_argument("--per-channel", type=int)
    ap.add_argument("--max-candidates", type=int)
    ap.add_argument("--manual-only", action="store_true", help="수동 자막만 허용")
    ap.add_argument("--no-segments", action="store_true", help="정답셋에 자막 줄 단위 구간을 넣지 않음")
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.query:
        cfg["queries"] = a.query
    if a.channel:
        cfg["channels"] += a.channel
    if a.video:
        cfg["videos"] += a.video
    for k in ("per_query", "per_channel", "max_candidates"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    if a.manual_only:
        cfg["allow_generated"] = False
    if a.no_segments:
        cfg["include_segments"] = False

    paths = Paths(Path(a.out))
    paths.out.mkdir(parents=True, exist_ok=True)
    if a.cmd in ("discover", "run"):
        discover(paths, cfg, a)
    if a.cmd in ("fetch", "run"):
        fetch_all_transcripts(paths, cfg)
    if a.cmd in ("build", "run"):
        build_all(paths, cfg)


if __name__ == "__main__":
    main()
