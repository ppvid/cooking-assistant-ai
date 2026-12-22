#!/usr/bin/env python3
"""죠리 목소리 합성 서버 (맥, 이 컴퓨터 안에서만 연다).

앱 서버(backend)가 `/voice/clip`에서 캐시에 없는 문장만 여기로 보낸다. 엔진은 한 번만 올려 두고 한 번에 한 문장씩 합성한다.

실행:
  /opt/anaconda3/envs/gptsovits/bin/python output/voice/jori_tts_server.py          # 127.0.0.1:18095
  JORI_TTS_PORT=18095 JORI_TTS_DEVICE=mps ...

POST /synth {"text": "읽을 문장", "voice": "basic", "lang": "ko"} -> audio/wav (잡음 제거 xxstrong 적용, voice는 jori_say.VOICES)
GET  /health -> {"ready": true}
"""
import io
from contextlib import asynccontextmanager
import os
import sys
import threading
import time

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

import jori_say as J  # noqa: E402  (불러오는 순간 엔진 폴더로 이동한다)
from jori_denoise import LEVELS, denoise  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

DEVICE = os.getenv("JORI_TTS_DEVICE", "mps")
LEVEL = os.getenv("JORI_TTS_LEVEL", "xxstrong")
MAX_CHARS = 200

@asynccontextmanager
async def lifespan(_app):
    threading.Thread(target=_load, daemon=True).start()
    yield


app = FastAPI(title="Jori TTS", lifespan=lifespan)
state = {"engine": None, "error": None, "loaded_in": None}
gate = threading.Lock()


def _load():
    t0 = time.time()
    try:
        state["engine"] = J.load_engine(DEVICE)
        state["loaded_in"] = round(time.time() - t0, 1)
        # 첫 합성은 느리니 짧은 문장으로 한 번 데워 둔다
        J.synth(state["engine"], "안녕하세요.", -1)
        print(f"[jori-tts] 준비 완료 ({state['loaded_in']}s, device={DEVICE})", flush=True)
    except Exception as e:  # noqa: BLE001
        state["error"] = f"{type(e).__name__}: {e}"
        print(f"[jori-tts] 엔진 로딩 실패: {state['error']}", flush=True)




class Req(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_CHARS)
    voice: str = "basic"          # jori_say.VOICES 중 하나(QR 페이지는 "clear")
    lang: str = Field(default="ko", pattern="^(ko|en)$")   # 읽을 글의 언어(영어 모드의 답은 "en")


@app.get("/health")
def health():
    return {"ready": state["engine"] is not None, "error": state["error"], "loaded_in": state["loaded_in"], "device": DEVICE}


@app.post("/synth")
def synth(req: Req):
    if state["engine"] is None:
        raise HTTPException(503, "엔진을 올리는 중이에요." if not state["error"] else state["error"])
    if req.voice not in J.VOICES:
        raise HTTPException(400, f"모르는 목소리예요: {req.voice}")
    t0 = time.time()
    with gate:                                  # 한 번에 한 문장
        sr, audio = J.synth(state["engine"], req.text.strip(), -1, req.voice, req.lang)
    x = audio.astype(np.float32) / 32768 if audio.dtype == np.int16 else audio.astype(np.float32)
    if LEVEL != "none":
        x = denoise(x, sr, *LEVELS[LEVEL])
        peak = float(np.abs(x).max())
        if peak > 0.9:
            x *= 0.9 / peak
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV", subtype="PCM_16")
    print(f"[jori-tts] {len(x) / sr:.1f}초 분량 {time.time() - t0:.1f}s  {req.text.strip()[:40]}", flush=True)
    return Response(buf.getvalue(), media_type="audio/wav")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("JORI_TTS_PORT", "18095")), log_level="warning")
