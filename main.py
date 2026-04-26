"""
mondello.dev local inference daemon.

Replaces MiniMax for /api/x402/media/{narrate,image/generate} when the
MiniMax subscription is unavailable. Runs on the user's M4 Max via
launchd, exposed at https://local.mondello.dev via Cloudflare Tunnel.

Auth: shared secret in `Authorization: Bearer <SHARED_SECRET>`.
The Worker passes the secret via env var; the daemon reads from
`LOCAL_INFERENCE_TOKEN`. Don't expose this URL publicly without auth.

Endpoints
---------
GET  /health                — liveness + model-load status
POST /tts                   — Kokoro TTS, body { text, voice?, speed? }
POST /image  (stub for now) — FLUX.1-schnell, body { title, excerpt?, aspectRatio? }

Models
------
Kokoro-82M  — Apache 2.0, ~330 MB ONNX, runs on CoreML EP.
FLUX.1-schnell — Apache 2.0 (commercial OK), 4-step inference via mflux.
"""

from __future__ import annotations

import io
import logging
import os
import time
from typing import Optional

import numpy as np
import soundfile as sf
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("mondello-inference")

SHARED_SECRET = os.environ.get("LOCAL_INFERENCE_TOKEN", "")
if not SHARED_SECRET:
    log.warning("LOCAL_INFERENCE_TOKEN is not set — daemon will REJECT all auth attempts")

KOKORO_MODEL_PATH = os.environ.get("KOKORO_MODEL_PATH", os.path.expanduser("~/.cache/mondello-local-inference/kokoro-v1.0.onnx"))
KOKORO_VOICES_PATH = os.environ.get("KOKORO_VOICES_PATH", os.path.expanduser("~/.cache/mondello-local-inference/voices-v1.0.bin"))

# Lazy globals — populated on first request so the daemon starts fast.
_kokoro = None
_kokoro_load_error: Optional[str] = None


def _load_kokoro():
    global _kokoro, _kokoro_load_error
    if _kokoro is not None or _kokoro_load_error is not None:
        return
    try:
        from kokoro_onnx import Kokoro

        log.info("loading Kokoro from %s", KOKORO_MODEL_PATH)
        _kokoro = Kokoro(KOKORO_MODEL_PATH, KOKORO_VOICES_PATH)
        log.info("Kokoro loaded")
    except Exception as e:
        _kokoro_load_error = f"{type(e).__name__}: {e}"
        log.error("Kokoro load failed: %s", _kokoro_load_error)


app = FastAPI(title="mondello-local-inference", version="0.1.0")


def _require_auth(authorization: Optional[str] = Header(default=None)) -> None:
    if not SHARED_SECRET:
        raise HTTPException(status_code=503, detail="daemon not configured (no token)")
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    presented = authorization.removeprefix("Bearer ").strip()
    # constant-time compare
    import hmac
    if not hmac.compare_digest(presented.encode(), SHARED_SECRET.encode()):
        raise HTTPException(status_code=401, detail="invalid token")


@app.get("/health")
def health() -> dict:
    """Liveness + model-load status. No auth required (used by tunnel + Worker probe)."""
    kokoro_status = "loaded" if _kokoro else ("error" if _kokoro_load_error else "not_loaded")
    return {
        "status": "ok",
        "version": "0.1.0",
        "providers": {
            "kokoro": {
                "status": kokoro_status,
                "model_path": KOKORO_MODEL_PATH,
                "model_present": os.path.exists(KOKORO_MODEL_PATH),
                "load_error": _kokoro_load_error,
            },
            "flux": {
                "status": "not_implemented",
                "note": "ship after Kokoro is verified end-to-end",
            },
        },
        "auth_configured": bool(SHARED_SECRET),
    }


class TtsRequest(BaseModel):
    text: str = Field(min_length=1, max_length=9500)
    voice: str = Field(default="af_sky")  # Kokoro voice ids: af_sky, af_bella, af_nicole, am_adam, etc.
    speed: float = Field(default=1.0, ge=0.5, le=2.0)


@app.post("/tts", dependencies=[Depends(_require_auth)])
def tts(req: TtsRequest) -> Response:
    _load_kokoro()
    if _kokoro is None:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "kokoro_unavailable",
                "load_error": _kokoro_load_error,
                "hint": "download model: see README, then restart the daemon",
            },
        )

    t0 = time.perf_counter()
    try:
        # kokoro_onnx returns (samples_float32, sample_rate_int)
        samples, sample_rate = _kokoro.create(req.text, voice=req.voice, speed=req.speed, lang="en-us")
    except Exception as e:
        log.exception("kokoro inference failed")
        raise HTTPException(status_code=502, detail=f"kokoro inference failed: {type(e).__name__}: {e}") from e

    # Encode to MP3 via soundfile + ffmpeg-bridged libsndfile, fall back to WAV
    buf = io.BytesIO()
    try:
        # MP3 needs libmp3lame in libsndfile build. Try MP3 first.
        sf.write(buf, samples.astype(np.float32), int(sample_rate), format="MP3")
        media_type = "audio/mpeg"
    except Exception:
        buf = io.BytesIO()
        sf.write(buf, samples.astype(np.float32), int(sample_rate), format="WAV")
        media_type = "audio/wav"
    buf.seek(0)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    log.info("tts ok voice=%s chars=%d elapsed_ms=%d format=%s", req.voice, len(req.text), elapsed_ms, media_type)
    headers = {
        "x-mondello-provider": "local-kokoro",
        "x-mondello-elapsed-ms": str(elapsed_ms),
        "x-mondello-chars": str(len(req.text)),
    }
    return Response(content=buf.read(), media_type=media_type, headers=headers)


class ImageRequest(BaseModel):
    title: str = Field(min_length=1, max_length=500)
    excerpt: Optional[str] = Field(default=None, max_length=1200)
    aspect_ratio: str = Field(default="16:9", pattern=r"^(16:9|1:1|4:3)$")
    style: str = Field(default="editorial-minimal")


@app.post("/image", dependencies=[Depends(_require_auth)])
def image(req: ImageRequest) -> Response:
    # Stub for now. Returning 501 lets the Worker fall through to its
    # own 402 with `retry: true` — caller is not charged.
    raise HTTPException(
        status_code=501,
        detail={
            "error": "flux_not_yet_wired",
            "hint": "FLUX.1-schnell ships in the next iteration; for now, /image is intentionally unavailable",
        },
    )


@app.middleware("http")
async def access_log(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    log.info(
        "%s %s -> %d (%dms)",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response
