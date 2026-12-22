"""유튜브 영상의 글(설명·자막)을 로컬 모델로 정리한다. 유료 API·키가 필요 없다.

data/youtube-model.json으로 승인된 MLX 학습 모델을 선택한다. 설정 파일이 없으면 기존 Ollama를 사용한다.
MLX 실행 실패를 다른 모델의 답으로 대체하지 않는다.

영상 화면은 보지 않는다. 설명글과 자막(없으면 선택적으로 소리 받아쓰기)에 나온 말만 근거로 삼고, 모르는 분량은 "적당량"으로 둔다.
`youtube.py`가 쓰는 dict(title, channel, summary, ingredients, steps, nutrition)를 돌려준다.

환경 변수 (모두 선택):
  JORI_OLLAMA_URL    기본 http://127.0.0.1:11434
  JORI_OLLAMA_MODEL  기본 qwen2.5:14b
  JORI_YTDLP         yt-dlp 실행 파일 경로(기본: PATH 또는 /opt/anaconda3/bin/yt-dlp)
  JORI_WHISPER_PYTHON faster-whisper가 깔린 python 경로(기본 /opt/anaconda3/bin/python). 서버 가상환경에 깔지 않고 따로 부른다
  JORI_YOUTUBE_WHISPER=0  자막이 없는 영상에서 소리를 받아 받아쓰는 기능을 끈다(기본 켬: ffmpeg·yt-dlp·faster-whisper가 있을 때만 동작)
  JORI_WHISPER_MODEL 기본 large-v3-turbo
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from fractions import Fraction
from pathlib import Path
import urllib.error
import urllib.request

from .asr_quantities import quantity_supported, quantities

OLLAMA_URL = os.getenv("JORI_OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("JORI_OLLAMA_MODEL", "qwen2.5:14b")
MODEL_CONFIG_PATH = Path(__file__).resolve().parents[2] / "data" / "youtube-model.json"
MAX_TEXT = 14000   # 모델에 넣는 글자 수 상한(설명 + 자막). 넘으면 자막 뒷부분을 자른다.
MIN_USEFUL = 120   # 이보다 글이 적으면 레시피를 만들 근거가 없다고 본다.


class LocalExtractError(Exception):
    """이 영상으로는 레시피를 만들 수 없다는 뜻. 사용자에게 보여 줄 수 있는 짧은 이유가 message에, 화면이 구분할 이유 종류가 code에 들어 있다.
    code: private(비공개) / collection(여러 요리 모음) / no_text(설명·자막·말이 없음) / no_recipe(글에서 재료를 못 찾음) / info(영상 정보를 못 읽음) / model(모델 답을 못 씀)"""

    def __init__(self, message: str, code: str = "no_text"):
        super().__init__(message)
        self.code = code


class LocalUnavailable(Exception):
    """이 기능을 지금 쓸 수 없다는 뜻(모델 서버가 꺼져 있거나 모델이 없음). 영상 탓이 아니다."""


def _get(url: str, timeout: int = 25) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept-Language": "ko,en;q=0.8"})
    return urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8", "replace")


def _page_info(video_id: str) -> dict:
    """공개 시청 페이지에서 제목·채널·설명·한국어 자막 목록을 읽는다."""
    html = _get(f"https://www.youtube.com/watch?v={video_id}&hl=ko")
    marker = "ytInitialPlayerResponse = "
    pos = html.find(marker)
    if pos < 0:
        raise LocalExtractError("영상 정보를 읽지 못했어요.", "info")
    player = json.JSONDecoder().raw_decode(html[pos + len(marker):])[0]
    details = player.get("videoDetails", {})
    tracks = player.get("captions", {}).get("playerCaptionsTracklistRenderer", {}).get("captionTracks", [])
    ko = [t for t in tracks if (t.get("languageCode") or "").startswith("ko")]
    ko.sort(key=lambda t: t.get("kind") == "asr")   # 사람이 단 자막을 자동 자막보다 먼저
    return {
        "title": details.get("title") or "",
        "channel": details.get("author") or "",
        "description": details.get("shortDescription") or "",
        "seconds": int(details.get("lengthSeconds") or 0),
        "private": bool(details.get("isPrivate")),
        "tracks": ko,
    }


_SEEN = threading.local()   # 방금 읽은 자막의 시각 목록(단계별 영상 구간을 찾을 때 쓴다, youtube_clips)


def _caption_text(track: dict) -> str:
    raw = _get(track["baseUrl"] + "&fmt=json3", timeout=20)
    if not raw.strip():
        return ""
    lines = []
    events = json.loads(raw).get("events", [])
    from app.services.youtube_clips import caption_timeline
    _SEEN.timeline = caption_timeline(events)
    for event in events:
        piece = "".join(seg.get("utf8", "") for seg in event.get("segs", []) or []).strip()
        if piece and piece != "\n":
            lines.append(piece)
    return " ".join(lines)


EXTRA_PATH = "/opt/homebrew/bin:/usr/local/bin:/opt/anaconda3/bin"


def _env() -> dict:
    """서버를 띄운 터미널의 PATH에 homebrew·conda가 없어도 ffmpeg·yt-dlp를 찾게 한다."""
    return {**os.environ, "PATH": os.environ.get("PATH", "") + ":" + EXTRA_PATH}


def _which(name: str) -> str | None:
    return shutil.which(name, path=_env()["PATH"])


def _ytdlp() -> list[str] | None:
    exe = os.getenv("JORI_YTDLP") or _which("yt-dlp")
    return [exe] if exe else None


def _ytdlp_captions(video_id: str) -> str:
    """페이지에서 자막을 못 받았을 때 yt-dlp로 다시 시도한다(있을 때만). 유튜브가 자막 주소를 직접 받는 걸 막는 경우가 있다."""
    cmd = _ytdlp()
    if not cmd:
        return ""
    with tempfile.TemporaryDirectory() as tmp:
        try:
            subprocess.run(cmd + ["--skip-download", "--write-subs", "--write-auto-subs", "--sub-langs", "ko", "--sub-format", "json3",
                                  "-o", f"{tmp}/v", f"https://www.youtube.com/watch?v={video_id}"],
                           capture_output=True, timeout=90, check=False, env=_env())
        except (subprocess.TimeoutExpired, OSError):
            return ""
        for name in sorted(os.listdir(tmp)):
            if name.endswith(".json3"):
                try:
                    events = json.load(open(os.path.join(tmp, name), encoding="utf-8")).get("events", [])
                except (OSError, ValueError):
                    continue
                parts = ["".join(s.get("utf8", "") for s in (e.get("segs") or [])).strip() for e in events]
                text = " ".join(p for p in parts if p and p != "\n")
                if text:
                    from app.services.youtube_clips import caption_timeline
                    _SEEN.timeline = caption_timeline(events)
                    return text
    return ""


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


SPEECH_WORKER = Path(__file__).with_name("youtube_speech.py")


def usable_speech(text: str, seconds: int) -> bool:
    """받아쓰기가 말다운 글인지 본다. 소리가 작거나 음악만 있으면 Whisper가 "안녕하세요 안녕하세요…"나 같은 낱말 반복을 지어내므로,
    그런 글은 버린다(레시피 근거로 쓰면 지어낸 재료가 나올 수 있다)."""
    words = text.split()
    if not words:
        return False
    if seconds and len(text) / seconds < 1.5:          # 말이 있는 요리 영상은 보통 초당 4~5자
        return False
    if len(set(words)) / len(words) < 0.4:              # 같은 낱말이 너무 많이 반복됨
        return False
    pairs = [" ".join(words[i:i + 2]) for i in range(len(words) - 1)]
    return not pairs or max(pairs.count(x) for x in set(pairs)) <= max(6, len(pairs) // 8)


def _whisper_text(video_id: str, seconds: int = 0, *, report: dict | None = None) -> str:
    """자막이 없는 영상: 소리만 받아 로컬 Whisper로 받아 적는다(받은 소리 파일은 바로 지운다). 느리다.
    소리 받기는 한 번 더 시도하고, 받아 적은 글이 말 같지 않으면 빈 글을 돌려준다."""
    cmd, py = _ytdlp(), os.getenv("JORI_WHISPER_PYTHON", "/opt/anaconda3/bin/python")
    if os.getenv("JORI_YOUTUBE_WHISPER") == "0" or not cmd or not _which("ffmpeg") or not os.path.exists(py):
        return ""
    with tempfile.TemporaryDirectory() as tmp:
        try:
            audio = None
            for _ in range(2):          # 가끔 순간적으로 받기에 실패한다
                downloaded = subprocess.run(cmd + ["-f", "bestaudio[language^=ko]/bestaudio/best", "-x", "--audio-format", "wav", "-o", f"{tmp}/a.%(ext)s",
                                      f"https://www.youtube.com/watch?v={video_id}"], capture_output=True, timeout=300, check=False, env=_env())
                audio = str(Path(tmp) / "a.wav") if downloaded.returncode == 0 and (Path(tmp) / "a.wav").is_file() else None
                if audio:
                    break
            if not audio:
                return ""
            done = subprocess.run([py, str(SPEECH_WORKER), audio, os.getenv("JORI_WHISPER_MODEL", "large-v3-turbo")],
                                  capture_output=True, timeout=900, check=False, text=True, env=_env())
        except (subprocess.TimeoutExpired, OSError):
            return ""
        if done.returncode != 0:return ""
        try:
            result = json.loads(done.stdout or "")
            assert result["policy"] == "speech-quantity-v4" and isinstance(result["text"], str)
            assert isinstance(result["segments"], list) and isinstance(result["uncertain_quantities"], list)
            active_seconds = sum(max(0, min(s["end"], result["duration"]) - s["start"]) for s in result["segments"])
        except (ValueError, KeyError, TypeError, AssertionError):return ""
        if report is not None:report.update(result)
        text = result["text"].strip()
        return text if usable_speech(text, active_seconds or seconds) else ""


COLLECTION = re.compile(r"모음|\d+\s*가지(?!\s*(재료|양념|소스|비법|꿀팁|팁|이유|포인트|법칙|비율))|\d+\s*(?:recipes|ways)\b|compilation", re.I)
COLLECTION_MESSAGE = "여러 요리가 한꺼번에 들어 있는 영상이에요. 요리 하나만 나오는 영상을 골라 주세요."


def looks_like_collection(title: str) -> bool:
    """제목이 '15가지 모음', '반찬 2가지'처럼 여러 요리를 묶은 영상이면 True. 한 레시피로 뭉개 버리지 않으려는 안전장치."""
    return bool(COLLECTION.search(title or ""))


def fetch_video_text(video_id: str, progress=None) -> dict:
    """{title, channel, description, transcript, source}. 쓸 만한 글이 없으면 LocalExtractError.
    progress(단계)가 있으면 info(영상 정보 읽기) → captions(자막 받기) → speech(소리 받아쓰기, 자막이 없을 때만)를 알려 준다."""
    say = progress or (lambda stage: None)
    say("info")
    try:
        info = _page_info(video_id)
    except LocalExtractError:
        raise
    except (urllib.error.URLError, OSError, ValueError, KeyError):
        raise LocalExtractError("영상 정보를 읽지 못했어요. 잠시 후 다시 해 주세요.", "info")
    if info["private"]:
        raise LocalExtractError("비공개 영상은 가져올 수 없어요.", "private")
    if looks_like_collection(info["title"]):
        raise LocalExtractError(COLLECTION_MESSAGE, "collection")
    say("captions")
    transcript, source, speech_quality = "", "description", {}
    _SEEN.timeline = []          # [{start, end, text}] 글의 시각. 단계마다 영상 구간을 붙이는 데 쓴다
    for track in info["tracks"]:
        try:
            transcript = _caption_text(track)
        except (urllib.error.URLError, OSError, ValueError, KeyError):
            transcript = ""
        if transcript:
            source = "captions-asr" if track.get("kind") == "asr" else "captions"
            break
    if not transcript:
        transcript = _ytdlp_captions(video_id)
        source = "captions-ytdlp" if transcript else source
    if not transcript:
        say("speech")
        transcript = _whisper_text(video_id, info["seconds"], report=speech_quality)
        source = "whisper" if transcript else source
        if transcript:
            _SEEN.timeline = [{"start": s["start"], "end": s["end"], "text": s["text"]} for s in speech_quality.get("segments", [])
                        if isinstance(s, dict) and isinstance(s.get("text"), str)]
    if len(info["description"]) + len(transcript) < MIN_USEFUL:
        raise LocalExtractError("이 영상은 설명글이 짧고 자막이나 설명하는 말이 없어서 레시피를 정리할 수 없어요.", "no_text")
    return {"title": info["title"], "channel": info["channel"], "description": info["description"],
            "transcript": transcript, "source": source, "seconds": info["seconds"], "speech_quality": speech_quality,
            "timeline": getattr(_SEEN, "timeline", []) if transcript else []}


SYSTEM = """당신은 요리 영상의 설명글과 자막을 읽고 레시피를 정리하는 도우미입니다.
규칙:
- 주어진 글에 나온 내용만 씁니다. 글에 없는 재료·분량·시간·불 세기를 만들어 내지 않습니다.
- 분량이 글에 없으면 amount는 "적당량"으로 둡니다. 자막의 말투(구어체)·잡담·인사는 빼고 동작만 남깁니다.
- 자동 자막은 소리를 잘못 받아 적었을 수 있습니다(예: 재료 이름 오타). 문맥으로 분명한 것만 바로잡습니다.
- 재료 name은 한국에서 쓰는 일반 재료명(양파, 다진 마늘, 간장)으로 적고, 한 줄에 한 재료만 넣습니다. 양념도 재료에 포함합니다.
- steps는 실제 조리 순서대로 3~8개. title은 짧게, body는 "~한다/~해요" 한두 문장. minutes는 글에 시간이 나온 단계만 숫자(분), 아니면 0.
- 요리 영상이 아니거나 재료를 찾을 수 없으면 ingredients를 빈 배열로 둡니다.
- nutrition은 글만으로 알 수 없으면 모두 0으로 둡니다. 추정하지 마세요.
- 반드시 JSON 한 개만 출력합니다."""

FORMAT = ('{"title":"요리 이름","channel":"채널","summary":["핵심 특징 한 문장","...","..."],'
          '"ingredients":[{"name":"재료","amount":"분량 또는 적당량"}],'
          '"steps":[{"title":"짧은 제목","body":"동작 설명","minutes":0}],'
          '"nutrition":{"kcal":0,"protein_g":0,"cost_krw":0,"minutes":0}}')


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0]


def build_messages(video: dict) -> list[dict]:
    desc = _clip(video["description"].strip(), 3500)
    transcript_source = video["transcript"]
    if video.get("source") == "whisper":transcript_source = video.get("speech_quality", {}).get("recipe_text", transcript_source)
    transcript = _clip(transcript_source.strip(), MAX_TEXT - len(desc))
    speech_rule = ("\n\n받아쓰기에서 [분량 확인 필요] 또는 [수량 확인 필요]로 남긴 값은 추측하지 마세요. "
                   "다른 원문에서 확인되지 않으면 amount는 확인 필요, amount_known은 false로 두세요.") if video.get("source") == "whisper" else ""
    config = model_config()
    if config.get("engine") == "mlx":
        try:
            system = (MODEL_CONFIG_PATH.parent / config["system_prompt_file"]).read_text()
        except (OSError, KeyError):
            raise LocalUnavailable("학습 모델의 지시문을 읽지 못했어요.")
        user = (f"영상 제목: {video['title']}\n채널: {video['channel']}\n\n[설명글]\n{desc or '(없음)'}\n\n"
                f"[자막]\n{transcript or '(없음)'}{speech_rule}\n\n위 글만 근거로 레시피를 정리하세요.")
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]
    user = (f"영상 제목: {video['title']}\n채널: {video['channel']}\n\n[설명글]\n{desc or '(없음)'}\n\n"
            f"[자막]\n{transcript or '(없음)'}{speech_rule}\n\n위 글만 근거로 다음 JSON 형식으로 정리하세요.\n{FORMAT}")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def ollama_available() -> bool:
    try:
        urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=2).read()
        return True
    except (urllib.error.URLError, OSError):
        return False


def model_config() -> dict:
    """Read local activation separately from immutable experiment artifacts."""
    try:
        config = json.loads(MODEL_CONFIG_PATH.read_text())
    except FileNotFoundError:
        return {"engine": "ollama"}
    except (OSError, ValueError):
        raise LocalUnavailable("로컬 모델 설정을 읽지 못했어요.")
    if not isinstance(config, dict) or config.get("engine") not in ("mlx", "ollama"):
        raise LocalUnavailable("로컬 모델 설정을 확인해 주세요.")
    if config["engine"] == "mlx" and not all(isinstance(config.get(k), str) and config[k] for k in
            ("model_id", "adapter", "adapter_sha256", "scope_config_sha256", "system_prompt_file", "system_prompt_sha256")):
        raise LocalUnavailable("학습 모델 설정의 필수 항목을 확인해 주세요.")
    return config


def _call_mlx(messages: list[dict], config: dict) -> str:
    root = Path(__file__).resolve().parents[4]
    python = root / ".codex-tmp/recipe-extraction-train/.venv/bin/python"
    worker = root / "tools/recipe_extraction/app_inference.py"
    if not python.is_file() or not worker.is_file():
        raise LocalUnavailable("학습 모델 실행 환경이 아직 준비되지 않았어요.")
    try:
        result = subprocess.run([str(python), str(worker), "--config", str(MODEL_CONFIG_PATH)],
            input=json.dumps({"messages": messages}, ensure_ascii=False), text=True,
            capture_output=True, timeout=600, cwd=str(root))
    except (OSError, subprocess.TimeoutExpired):
        raise LocalUnavailable("학습 모델을 실행하지 못했어요. 잠시 후 다시 시도해 주세요.")
    if result.returncode:
        raise LocalUnavailable("학습 모델을 불러오지 못했어요. 로컬 모델 설정을 확인해 주세요.")
    try:
        answer = json.loads(result.stdout)
        assert answer["model_id"] == config["model_id"]
        assert answer["adapter_sha256"] == config["adapter_sha256"]
        assert isinstance(answer["output"], str)
    except (ValueError, KeyError, AssertionError, TypeError):
        raise LocalUnavailable("학습 모델의 실행 결과를 확인하지 못했어요.")
    if answer.get("reached_output_limit"):
        raise LocalExtractError("답변이 길어 끝까지 정리하지 못했어요. 다른 영상으로 시도해 주세요.", "model")
    return answer["output"]


def call_ollama(messages: list[dict]) -> str:
    # Keep the existing call boundary for clients; select the explicit local engine.
    config = model_config()
    if config["engine"] == "mlx":
        return _call_mlx(messages, config)
    body = json.dumps({"model": OLLAMA_MODEL, "messages": messages, "stream": False, "format": "json",
                       "options": {"temperature": 0, "num_ctx": 16384, "num_predict": 2048}}).encode()
    req = urllib.request.Request(OLLAMA_URL + "/api/chat", data=body, headers={"Content-Type": "application/json"})
    try:
        out = json.loads(urllib.request.urlopen(req, timeout=300).read().decode())
    except urllib.error.HTTPError as error:
        raise LocalUnavailable("로컬 모델이 아직 준비되지 않았어요." if error.code == 404 else "로컬 모델 호출에 실패했어요.")
    except (urllib.error.URLError, OSError):
        raise LocalUnavailable("로컬 모델 서버(Ollama)에 연결하지 못했어요.")
    return (out.get("message") or {}).get("content") or ""


_ONE_AT_A_TIME = threading.Semaphore(1)   # 14B 모델은 메모리를 많이 쓰므로 한 번에 하나만 돌린다


STAGES = ("info", "captions", "speech", "writing")


def extract_local(video_id: str, progress=None) -> dict:
    """영상 글 → 로컬 모델 → 레시피 dict(title, channel, summary, ingredients, steps, nutrition).
    progress(단계)로 진행 상황을 알린다(STAGES). 모델은 한 번에 하나만 돌아가서, 줄을 서 있으면 "queued"를 먼저 알린다."""
    say = progress or (lambda stage: None)
    video = fetch_video_text(video_id, progress)
    if not _ONE_AT_A_TIME.acquire(blocking=False):
        say("queued")
        _ONE_AT_A_TIME.acquire()
    try:
        say("writing")
        text = call_ollama(build_messages(video))
    finally:
        _ONE_AT_A_TIME.release()
    try:
        parsed = json.loads(text)
    except ValueError:
        raise LocalExtractError("모델 답을 정리하지 못했어요. 다시 시도해 주세요.", "model")
    if not isinstance(parsed, dict):
        raise LocalExtractError("모델 답을 정리하지 못했어요. 다시 시도해 주세요.", "model")
    if model_config().get("engine") == "mlx" and not _valid_trained_recipe(parsed):
        raise LocalExtractError("모델 답변의 필수 항목이 빠졌어요. 다시 시도해 주세요.", "model")
    if video["source"] == "whisper":
        parsed = _check_spoken_amounts(parsed, video)
    parsed.setdefault("title", video["title"])
    parsed.setdefault("channel", video["channel"])
    parsed["_source"] = video["source"]
    parsed["_timeline"] = [[round(float(s["start"]), 1), round(float(s["end"]), 1), s["text"][:200]] for s in video.get("timeline", [])][:3000]
    parsed["_seconds"] = video.get("seconds") or 0
    return parsed


def extract_text(text: str, progress=None) -> dict:
    """직접 적은 글(메모·블로그에서 옮긴 레시피) → 같은 로컬 모델 → 레시피 dict. 영상 설명글 자리에 그 글을 넣어 정리한다."""
    say = progress or (lambda stage: None)
    body = (text or "").strip()
    if len(body) < 40:
        raise LocalExtractError("글이 너무 짧아요. 재료와 만드는 순서를 조금 더 적어 주세요.", "no_text")
    first = next((l.strip() for l in body.splitlines() if l.strip()), "")
    video = {"title": first if len(first) <= 40 else "내가 적은 레시피", "channel": "직접 입력", "description": body, "transcript": "", "source": "text"}
    if not _ONE_AT_A_TIME.acquire(blocking=False):
        say("queued")
        _ONE_AT_A_TIME.acquire()
    try:
        say("writing")
        raw = call_ollama(build_messages(video))
    finally:
        _ONE_AT_A_TIME.release()
    try:
        parsed = json.loads(raw)
    except ValueError:
        raise LocalExtractError("모델 답을 정리하지 못했어요. 다시 시도해 주세요.", "model")
    if not isinstance(parsed, dict) or (model_config().get("engine") == "mlx" and not _valid_trained_recipe(parsed)):
        raise LocalExtractError("모델 답을 정리하지 못했어요. 다시 시도해 주세요.", "model")
    if not str(parsed.get("title") or "").strip():
        parsed["title"] = video["title"]
    parsed["channel"] = "직접 입력"
    return parsed


def _check_spoken_amounts(recipe: dict, video: dict) -> dict:
    """Do not present a generated numeric amount without nearby source support."""
    description = video.get("description", "")
    spoken = video.get("speech_quality", {}).get("recipe_text", video.get("transcript", ""))
    source = description + "\n" + spoken
    changed, blocked_amounts = [], []
    for item in recipe.get("ingredients", []):
        if not isinstance(item, dict):continue
        name, amount = item.get("name", ""), item.get("amount", "")
        if not isinstance(name, str) or not isinstance(amount, str):continue
        measures = quantities(amount)
        remainder = amount
        for q in reversed(measures):remainder = remainder[:q['start']] + remainder[q['end']:]
        def said_in(text):
            return {(q['value'], q['high'], q['unit']) for q in quantities(text) if quantity_supported(name,q['text'],text)}
        written_values, spoken_values = said_in(description), said_in(spoken)
        candidate = {(q['value'],q['high'],q['unit']) for q in measures}
        conflict = bool(written_values and spoken_values and not candidate.issubset(written_values & spoken_values))
        if amount.strip() not in {"적당량", "약간", "조금", "소량", "충분히", "넉넉히", "확인 필요", ""} and (
                re.search(r'\d',remainder) or conflict or not quantity_supported(name, amount, source)):
            item.update(amount="확인 필요", amount_known=False)
            changed.append(name)
            blocked_amounts.append((name,candidate))
    if changed:
        recipe["_quantity_notes"] = ["받아쓴 분량을 확인하기 어려운 재료가 있어요: " + ", ".join(changed) + ". 원본 영상에서 확인해 주세요."]
    if video.get("speech_quality", {}).get("uncertain_quantities"):
        recipe.setdefault("_quantity_notes", []).append("음성에서 일부 수량은 재확인이 필요해요. 설명글의 분량과 원본 영상을 함께 확인해 주세요.")
    # Do not leak an unsupported amount back through instructions/timers.
    from .asr_quantities import signatures
    allowed = set(signatures(source))
    for step in recipe.get("steps", []):
        if not isinstance(step, dict):continue
        for field in ("title", "body"):
            if not isinstance(step.get(field), str):continue
            text = step[field]
            for q in reversed(quantities(text)):
                sig = (q["value"], q["high"], q["unit"])
                nearby = text[max(0,q['start']-30):min(len(text),q['end']+30)]
                tied_to_blocked = any(sig in values and quantity_supported(name,q['text'],nearby) for name,values in blocked_amounts)
                if sig not in allowed or tied_to_blocked:
                    marker = "[시간 확인 필요]" if q["unit"] in {"분", "초", "시간"} else "[분량 확인 필요]"
                    text = text[:q["start"]] + marker + text[q["end"]:]
            step[field] = text
        minutes = step.get("minutes", 0)
        if type(minutes) in (int, float) and minutes > 0 and not any(
                q["value"] is not None and q["unit"] in {"분", "초", "시간"} and
                Fraction(q["value"]) * {"분":1, "초":Fraction(1,60), "시간":60}[q["unit"]] == Fraction(str(minutes))
                for q in quantities(source)):
            step["minutes"] = 0
    return recipe


def _valid_trained_recipe(value: dict) -> bool:
    """Reject malformed trained outputs without repairing or completing their contents."""
    strings = lambda obj, keys: isinstance(obj, dict) and all(isinstance(obj.get(k), str) for k in keys)
    number = lambda n: type(n) in (int, float) and 0 <= n < float("inf")
    return (strings(value, ("title", "channel"))
        and isinstance(value.get("summary"), list) and all(isinstance(x, str) for x in value["summary"])
        and isinstance(value.get("ingredients"), list)
        and all(strings(x, ("name", "amount")) and type(x.get("amount_known")) is bool for x in value["ingredients"])
        and isinstance(value.get("steps"), list)
        and all(strings(x, ("title", "body")) and number(x.get("minutes")) for x in value["steps"])
        and isinstance(value.get("nutrition"), dict)
        and all(number(value["nutrition"].get(k)) for k in ("kcal", "protein_g", "cost_krw", "minutes")))
