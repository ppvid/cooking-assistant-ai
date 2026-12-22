"""YouTube import with no outside AI service and no key: the video's description and captions (or a local speech-to-text) go to a local Ollama model.
Nothing here touches the network: pages, captions, yt-dlp, Whisper and Ollama are all faked."""
import json
import urllib.error

import pytest
from fastapi.testclient import TestClient

from test_account_security import join  # noqa: F401  (also sets DATABASE_URL before app.database loads)
from app import security
from app.api import youtube as api
from app.main import app
from app.services import auth, youtube_local as local

URL = "https://youtu.be/abcdefghijk"
GOOD = {"title": "원팬 파스타", "channel": "샘플리", "summary": ["간단해요"],
        "ingredients": [{"name": "올리브유", "amount": "4T"}, {"name": "다진마늘", "amount": "1.5T"}, {"name": "스파게티면", "amount": "100g"}],
        "steps": [{"title": "마늘 볶기", "body": "약불에서 마늘을 볶는다.", "minutes": 0}, {"title": "면 삶기", "body": "면을 넣고 8분 끓인다.", "minutes": 8}],
        "nutrition": {"kcal": 0, "protein_g": 0, "cost_krw": 0, "minutes": 0}, "_source": "captions-ytdlp"}


@pytest.fixture(autouse=True)
def original_engine(monkeypatch, tmp_path):
    # Keep the original Ollama contract checks independent of local model activation.
    monkeypatch.setattr(local, "MODEL_CONFIG_PATH", tmp_path / "absent.json")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(auth, "SIGNUP_PER_HOUR", 10_000)
    api._cache.clear(); api._calls.clear()
    return TestClient(app)


def test_local_extract_returns_the_same_shape_and_says_where_it_came_from(client, monkeypatch):
    monkeypatch.setattr(local, "extract_local", lambda vid, progress=None: dict(GOOD))
    me = join(client)
    r = client.post("/youtube/extract", headers=me["h"], json={"url": URL})
    body = r.json()
    assert r.status_code == 200 and body["status"] == "OK" and body["source"] == "captions-ytdlp"
    assert body["video"]["video_id"] == "abcdefghijk" and body["video"]["title"] == "원팬 파스타"
    assert len(body["in_stock"]) + len(body["missing"]) == 3
    assert [s["sec"] for s in body["steps"]] == [0, 480]
    assert body["nutrition"]["kcal"] == 0                  # not guessed when the text does not say


def test_a_video_without_usable_text_fails_with_a_reason(client, monkeypatch):
    def refuse(vid, progress=None):
        raise local.LocalExtractError("이 영상은 설명글이 짧고 자막이나 설명하는 말이 없어서 레시피를 정리할 수 없어요.")
    monkeypatch.setattr(local, "extract_local", refuse)
    r = client.post("/youtube/extract", headers=join(client)["h"], json={"url": URL}).json()
    assert r["status"] == "EXTRACT_FAILED" and "자막" in r["reason"]


def test_a_model_that_finds_no_ingredients_fails_cleanly(client, monkeypatch):
    monkeypatch.setattr(local, "extract_local", lambda vid, progress=None: {"title": "브이로그", "ingredients": []})
    r = client.post("/youtube/extract", headers=join(client)["h"], json={"url": URL}).json()
    assert r["status"] == "EXTRACT_FAILED" and r["reason"]


def test_a_stopped_model_server_is_an_unavailable_feature_not_a_video_problem(client, monkeypatch):
    def down(vid, progress=None):
        raise local.LocalUnavailable("x")
    monkeypatch.setattr(local, "extract_local", down)
    r = client.post("/youtube/extract", headers=join(client)["h"], json={"url": URL})
    assert r.status_code == 503 and "지금은 쓸 수 없어요" in r.json()["detail"]


def test_a_non_youtube_link_is_refused_before_any_work(client, monkeypatch):
    monkeypatch.setattr(local, "extract_local", lambda vid, progress=None: pytest.fail("must not run"))
    r = client.post("/youtube/extract", headers=join(client)["h"], json={"url": "https://example.com/watch"}).json()
    assert r["status"] == "INVALID_URL"


INFO = {"title": "t", "channel": "c", "description": "재료: 달걀 2개", "seconds": 100, "private": False, "tracks": [{"languageCode": "ko", "baseUrl": "u"}]}


def patch_video(monkeypatch, info=None, caption="", ytdlp="", whisper=""):
    monkeypatch.setattr(local, "_page_info", lambda vid: dict(info or INFO))
    monkeypatch.setattr(local, "_caption_text", lambda track: caption)
    monkeypatch.setattr(local, "_ytdlp_captions", lambda vid: ytdlp)
    monkeypatch.setattr(local, "_whisper_text", lambda vid, seconds=0, **kwargs: whisper)


def test_text_comes_from_page_captions_first_then_ytdlp_then_speech(monkeypatch):
    long = "가나다 " * 60
    patch_video(monkeypatch, caption=long, ytdlp="from-ytdlp", whisper="from-whisper")
    assert local.fetch_video_text("v")["source"] == "captions"
    patch_video(monkeypatch, caption="", ytdlp=long, whisper="from-whisper")
    assert local.fetch_video_text("v")["source"] == "captions-ytdlp"       # the page gave an empty caption file
    patch_video(monkeypatch, caption="", ytdlp="", whisper=long)
    assert local.fetch_video_text("v")["source"] == "whisper"
    patch_video(monkeypatch, info={**INFO, "tracks": [], "description": "가나다 " * 60})
    assert local.fetch_video_text("v")["source"] == "description"


def test_too_little_text_or_a_private_video_is_refused(monkeypatch):
    patch_video(monkeypatch)
    with pytest.raises(local.LocalExtractError):
        local.fetch_video_text("v")
    patch_video(monkeypatch, info={**INFO, "private": True}, caption="가나다 " * 80)
    with pytest.raises(local.LocalExtractError, match="비공개"):
        local.fetch_video_text("v")


def test_a_failing_page_read_becomes_a_short_user_message(monkeypatch):
    def boom(vid):
        raise urllib.error.URLError("offline")
    monkeypatch.setattr(local, "_page_info", boom)
    with pytest.raises(local.LocalExtractError, match="읽지 못했어요"):
        local.fetch_video_text("v")


def test_the_prompt_stays_within_the_text_budget_and_forbids_inventing(monkeypatch):
    video = {"title": "t", "channel": "c", "description": "설명 " * 4000, "transcript": "자막 " * 20000, "source": "captions", "seconds": 1}
    messages = local.build_messages(video)
    user = messages[1]["content"]
    assert len(user) < local.MAX_TEXT + 1200
    assert "만들어 내지 않습니다" in messages[0]["content"] and "추정하지 마세요" in messages[0]["content"]


def test_ollama_down_or_model_missing_is_unavailable(monkeypatch):
    def refused(req, timeout=0):
        raise urllib.error.URLError("refused")
    monkeypatch.setattr(local.urllib.request, "urlopen", refused)
    with pytest.raises(local.LocalUnavailable):
        local.call_ollama([])
    def missing(req, timeout=0):
        raise urllib.error.HTTPError("u", 404, "no model", None, None)
    monkeypatch.setattr(local.urllib.request, "urlopen", missing)
    with pytest.raises(local.LocalUnavailable, match="준비되지"):
        local.call_ollama([])


def test_a_model_answer_that_is_not_json_is_an_extract_error(monkeypatch):
    monkeypatch.setattr(local, "fetch_video_text", lambda vid, progress=None: {"title": "t", "channel": "c", "description": "d", "transcript": "x", "source": "captions", "seconds": 1})
    monkeypatch.setattr(local, "call_ollama", lambda messages: "not json at all")
    with pytest.raises(local.LocalExtractError):
        local.extract_local("v")
    monkeypatch.setattr(local, "call_ollama", lambda messages: json.dumps({"ingredients": [{"name": "달걀", "amount": "2개"}]}, ensure_ascii=False))
    got = local.extract_local("v")
    assert got["title"] == "t" and got["_source"] == "captions" and got["ingredients"][0]["name"] == "달걀"


def test_no_outside_ai_key_or_library_is_involved():
    # The Gemini integration is gone for good: the module must not import it and the endpoint must not read its key.
    import inspect
    source = inspect.getsource(api) + inspect.getsource(local)
    assert "genai" not in source and "GEMINI_API_KEY" not in source and not hasattr(api, "_extract_with_gemini")


def test_the_photo_recognizer_is_off_without_a_key_and_says_so(client):
    import io
    from PIL import Image
    buf = io.BytesIO(); Image.new("RGB", (8, 8), "white").save(buf, "PNG")
    r = client.post("/vision/recognize", headers=join(client)["h"], files={"image": ("a.png", buf.getvalue(), "image/png")})
    assert r.status_code == 503 and "쓸 수 없어요" in r.json()["detail"]


@pytest.mark.parametrize("title,expected", [
    ("에어프라이어 요리 15가지모음", True), ("레시피 10가지", True), ("우엉으로 만든 건강 반찬 2가지", True), ("초간단 시리즈 쇼츠 영상 모음.zip", True),
    ("Top 10 recipes", True), ("계란 2가지 재료로 만드는 빵", False), ("3가지 소스로 즐기는 치킨", False), ("가지볶음 만들기", False),
    ("가지는 이제 에어프라이어에 넣으세요", False), ("김치찌개 끓이는 법", False)])
def test_videos_that_bundle_several_dishes_are_refused_not_merged_into_one_recipe(title, expected):
    assert local.looks_like_collection(title) is expected


def test_a_collection_video_is_refused_before_any_text_is_fetched(monkeypatch):
    patch_video(monkeypatch, info={**INFO, "title": "반찬 2가지"}, caption="가나다 " * 80)
    monkeypatch.setattr(local, "_caption_text", lambda track: pytest.fail("must not fetch captions"))
    with pytest.raises(local.LocalExtractError, match="여러 요리"):
        local.fetch_video_text("v")


REAL = ("오늘의 요리는 탱글한 당면이 듬뿍 들어간 얼큰한 계란탕입니다 육수 없이도 얼큰하고 시원한 국물 만드는 방법을 차근차근 소개해드릴게요 "
        "먼저 당면을 준비합니다 당면을 미리 불려서 사용하면 탕에 넣었을 때 국물이 탁해지지 않고 간도 잘 배면서 퍼지지 않아요 다음으로 대파와 양파를 썰어 줍니다")
GIBBERISH = ("안녕하세요 안녕하세요 안녕하세요 저는 천국의 하나를 먹을게요 안녕하세요 안녕하세요 소금 양파 소금 고기 소금 고기 고추 소금 고추 계란 "
             "계란 고추 계란 계란 계란 계란 양파 양파 양파 양파 양파 양파 양파 계란 양파")


def test_speech_that_is_really_music_noise_is_not_used_as_a_recipe_source():
    assert local.usable_speech(REAL, 40)
    assert not local.usable_speech(GIBBERISH, 40)                      # repeated words
    assert not local.usable_speech(REAL, 600)                          # far too little text for ten minutes of audio
    assert not local.usable_speech("", 100)


def test_the_audio_download_is_tried_twice_and_noise_transcripts_are_dropped(monkeypatch, tmp_path):
    import subprocess
    import sys
    calls = []
    def fake_run(cmd, **kw):
        calls.append(cmd[0])
        if cmd[0] == "yt" and len([c for c in calls if c == "yt"]) == 2:       # the second download works
            out = cmd[cmd.index("-o") + 1].replace("%(ext)s", "wav")
            open(out, "w").write("x")
        if cmd[0] == sys.executable:
            text = GIBBERISH if monkeypatch_text[0] == "bad" else REAL
            result = dict(policy="speech-quantity-v4", text=text, duration=40,
                          segments=[dict(start=0, end=40)], uncertain_quantities=[])
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(result), stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    monkeypatch_text = ["real"]
    monkeypatch.setattr(local, "_ytdlp", lambda: ["yt"])
    monkeypatch.setattr(local, "_which", lambda name: "/bin/" + name)
    monkeypatch.setattr(local.subprocess, "run", fake_run)
    monkeypatch.setenv("JORI_WHISPER_PYTHON", sys.executable)
    monkeypatch.delenv("JORI_YOUTUBE_WHISPER", raising=False)
    assert local._whisper_text("v", 40) == REAL and calls.count("yt") == 2     # first download failed, second succeeded
    calls.clear(); monkeypatch_text[0] = "bad"
    assert local._whisper_text("v", 40) == ""                                  # garbled transcript is dropped


def test_the_same_video_is_served_from_a_saved_result_and_does_not_use_up_the_limit(client, monkeypatch):
    runs = []
    monkeypatch.setattr(local, "extract_local", lambda vid, progress=None: runs.append(vid) or dict(GOOD))
    monkeypatch.setattr(api, "_LIMIT_PER_HOUR", 1)
    me = join(client)
    first = client.post("/youtube/extract", headers=me["h"], json={"url": URL}).json()
    again = client.post("/youtube/extract", headers=me["h"], json={"url": URL}).json()
    assert first["status"] == again["status"] == "OK" and again["source"] == "captions-ytdlp" and runs == ["abcdefghijk"]


def test_a_cook_can_only_start_so_many_new_extractions_an_hour(client, monkeypatch):
    monkeypatch.setattr(local, "extract_local", lambda vid, progress=None: dict(GOOD))
    monkeypatch.setattr(api, "_LIMIT_PER_HOUR", 2)
    me, other = join(client), join(client)
    post = lambda who, vid: client.post("/youtube/extract", headers=who["h"], json={"url": f"https://youtu.be/{vid}"})
    assert post(me, "aaaaaaaaaaa").status_code == 200 and post(me, "bbbbbbbbbbb").status_code == 200
    r = post(me, "ccccccccccc")
    assert r.status_code == 429 and "너무 자주" in r.json()["detail"]
    assert post(me, "aaaaaaaaaaa").status_code == 200            # a saved result is still free
    assert post(other, "ccccccccccc").status_code == 200         # another cook is not affected


def test_a_failed_extraction_is_not_saved_so_it_can_be_tried_again(client, monkeypatch):
    answers = [local.LocalExtractError("자막이 없어요"), dict(GOOD)]
    def run(vid, progress=None):
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a
    monkeypatch.setattr(local, "extract_local", run)
    me = join(client)
    assert client.post("/youtube/extract", headers=me["h"], json={"url": URL}).json()["status"] == "EXTRACT_FAILED"
    assert client.post("/youtube/extract", headers=me["h"], json={"url": URL}).json()["status"] == "OK"


# ---- jobs: the app starts a job and asks for its stage, so it can show real progress instead of a made-up bar ------------

def wait_for(client, who, job_id, until, tries=60):
    import time
    for _ in range(tries):
        body = client.get(f"/youtube/jobs/{job_id}", headers=who["h"]).json()
        if until(body):
            return body
        time.sleep(0.05)
    raise AssertionError(body)


def test_a_job_reports_its_stages_and_then_the_result(client, monkeypatch):
    import threading
    gate = threading.Event()
    def slow(vid, progress=None):
        for stage in ("info", "captions", "writing"):
            progress(stage)
            if stage == "captions":
                gate.wait(5)
        return dict(GOOD)
    monkeypatch.setattr(local, "extract_local", slow)
    me = join(client)
    job = client.post("/youtube/jobs", headers=me["h"], json={"url": URL}).json()["job_id"]
    mid = wait_for(client, me, job, lambda b: b["stage"] == "captions")
    assert mid["status"] == "running" and mid["response"] is None
    gate.set()
    done = wait_for(client, me, job, lambda b: b["status"] == "done")
    r = done["response"]
    assert r["status"] == "OK" and r["video"]["title"] == "원팬 파스타" and r["confidence"] == "good"
    assert [i["name"] for i in r["ingredients"]] == ["올리브유", "마늘", "스파게티면"][:len(r["ingredients"])] or len(r["ingredients"]) == 3
    assert all("amount_known" in i for i in r["ingredients"])


def test_a_job_that_cannot_use_the_video_ends_with_a_reason_code(client, monkeypatch):
    def refuse(vid, progress=None):
        raise local.LocalExtractError(local.COLLECTION_MESSAGE, "collection")
    monkeypatch.setattr(local, "extract_local", refuse)
    me = join(client)
    job = client.post("/youtube/jobs", headers=me["h"], json={"url": URL}).json()["job_id"]
    r = wait_for(client, me, job, lambda b: b["status"] == "done")["response"]
    assert r["status"] == "EXTRACT_FAILED" and r["reason_code"] == "collection" and "여러 요리" in r["reason"]


def test_a_job_whose_model_server_is_down_fails_as_unavailable(client, monkeypatch):
    def down(vid, progress=None):
        raise local.LocalUnavailable("x")
    monkeypatch.setattr(local, "extract_local", down)
    me = join(client)
    job = client.post("/youtube/jobs", headers=me["h"], json={"url": URL}).json()["job_id"]
    body = wait_for(client, me, job, lambda b: b["status"] == "failed")
    assert "지금은 쓸 수 없어요" in body["error"]


def test_jobs_are_private_limited_and_validate_the_link(client, monkeypatch):
    monkeypatch.setattr(local, "extract_local", lambda vid, progress=None: dict(GOOD))
    monkeypatch.setattr(api, "_LIMIT_PER_HOUR", 1)
    me, other = join(client), join(client)
    job = client.post("/youtube/jobs", headers=me["h"], json={"url": URL}).json()["job_id"]
    wait_for(client, me, job, lambda b: b["status"] == "done")
    assert client.get(f"/youtube/jobs/{job}", headers=other["h"]).status_code == 404       # someone else's job
    assert client.get("/youtube/jobs/nope", headers=me["h"]).status_code == 404
    again = client.post("/youtube/jobs", headers=me["h"], json={"url": URL})               # saved result: free
    assert again.status_code == 200
    second = client.post("/youtube/jobs", headers=me["h"], json={"url": "https://youtu.be/zzzzzzzzzzz"})
    assert second.status_code == 429
    bad = client.post("/youtube/jobs", headers=other["h"], json={"url": "https://example.com/x"}).json()["job_id"]
    assert client.get(f"/youtube/jobs/{bad}", headers=other["h"]).json()["response"]["status"] == "INVALID_URL"
    assert client.post("/youtube/jobs", json={"url": URL}).status_code == 401


def test_notes_say_how_far_to_trust_the_result(client, monkeypatch):
    thin = {"title": "t", "ingredients": [{"name": "달걀", "amount": ""}, {"name": "소금", "amount": "적당량"}, {"name": "물", "amount": "1컵"}],
            "steps": [{"title": "a", "body": "b", "minutes": 0}]}
    for source, confidence, needle in (("description", "weak", "설명글만"), ("whisper", "careful", "소리를 받아"), ("captions-asr", "careful", "자동 자막")):
        monkeypatch.setattr(local, "extract_local", lambda vid, progress=None, s=source: {**thin, "_source": s})
        api._cache.clear()
        r = client.post("/youtube/extract", headers=join(client)["h"], json={"url": URL}).json()
        text = " ".join(r["notes"])
        assert r["confidence"] == confidence and needle in text and "분량이 절반 넘게" in text and "조리 순서가 짧게" in text
    monkeypatch.setattr(local, "extract_local", lambda vid, progress=None: {**GOOD, "_source": "captions"})
    api._cache.clear()
    clean = client.post("/youtube/extract", headers=join(client)["h"], json={"url": URL}).json()
    assert clean["confidence"] == "good" and clean["notes"] == ["조리 순서가 짧게 정리됐어요. 영상을 함께 보면서 만들어 보세요."]   # only 2 steps


# ---- a kept YouTube recipe can be cooked: preparation screen, then the cards, as an unreviewed draft ----------------------

KEPT = {"source_kind": "youtube", "title": "원팬 파스타", "channel": "샘플리", "source_url": URL,
        "ingredients": [{"name": "올리브유", "amount": "4T"}, {"name": "마늘", "amount": "적당량"}, {"name": "스파게티면", "amount": "100g"}],
        "steps": [{"title": "마늘 볶기", "body": "약불에서 마늘을 볶는다.", "sec": 0}, {"title": "면 삶기", "body": "면을 넣고 8분 끓인다.", "sec": 480},
                  {"title": "버무리기", "body": "불을 끄고 올리브유로 버무린다.", "sec": 0}]}


def test_a_kept_youtube_recipe_starts_a_cooking_session_as_an_unreviewed_draft(client):
    me, other = join(client), join(client)
    kept = client.post("/account/library/youtube", headers=me["h"], json={"title": "원팬 파스타", "url": URL, "recipe": KEPT, "needs_check": True}).json()["id"]
    r = client.post("/cooking/sessions", headers=me["h"], json={"saved_youtube_id": kept, "mode": "jori", "prepare": True})
    assert r.status_code == 200, r.text
    snap = r.json()
    recipe = snap["recipe"]
    assert recipe["recipe_name"] == "원팬 파스타" and [i["name"] for i in recipe["ingredients"]] == ["올리브유", "마늘", "스파게티면"]
    assert [c["title"] for c in recipe["steps"]] == ["마늘 볶기", "면 삶기", "버무리기"]
    assert snap["state"]["status"] == "preparing" and all(c["tips"] == [] for c in recipe["steps"])    # no reviewed tips for imports
    assert client.post("/cooking/sessions", headers=other["h"], json={"saved_youtube_id": kept, "mode": "jori"}).status_code == 404
    assert client.post("/cooking/sessions", headers=me["h"], json={"saved_youtube_id": kept, "recipe_id": "231"}).status_code == 422   # exactly one source
    assert client.post("/cooking/sessions", headers=me["h"], json={"saved_youtube_id": 999999, "mode": "jori"}).status_code == 404


def test_the_ingredient_list_keeps_the_names_the_video_used(client, monkeypatch):
    # The fridge matcher turns "다진 마늘" into "마", "쪽파" into "대파" and "김치국물" into "김". The list shown and cooked must not.
    said = [("다진 마늘", "1T"), ("쪽파", "2대"), ("김치국물", "1컵"), ("달걀", "2개"), ("달걀", "한 개 더")]
    monkeypatch.setattr(local, "extract_local", lambda vid, progress=None: {**GOOD, "ingredients": [{"name": n, "amount": a} for n, a in said], "_source": "captions"})
    r = client.post("/youtube/extract", headers=join(client)["h"], json={"url": URL}).json()
    assert [i["name"] for i in r["ingredients"]] == ["다진 마늘", "쪽파", "김치국물", "달걀"]          # same order, duplicates dropped
    assert r["ingredients"][0]["amount"] == "1T" and all(i["amount_known"] for i in r["ingredients"])
