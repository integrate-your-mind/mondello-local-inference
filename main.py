"""
mondello.dev local inference daemon — Kokoro TTS fallback.

Serves as fallback for /api/x402/media/narrate when the primary hosted
provider (Groq PlayAI) is unreachable. Runs on the M4 Max via launchd,
exposed at https://local.mondello.dev via Cloudflare Tunnel.

Image generation (FLUX) was previously hosted here but caused a kernel
panic from memory pressure. It now lives at Together.ai; the daemon is
TTS-only.

Auth: shared secret in `Authorization: Bearer <SHARED_SECRET>`.
The Worker passes the secret via env var; the daemon reads from
`LOCAL_INFERENCE_TOKEN`. Don't expose this URL publicly without auth.

Endpoints
---------
GET  /health                — liveness + load status (public)
GET  /diag                  — detailed paths/errors (bearer-gated)
POST /tts                   — Kokoro TTS, body { text, voice?, speed? }

Model
-----
Kokoro-82M  — Apache 2.0, ~330 MB ONNX, runs on CoreML EP.
"""

from __future__ import annotations

import io
import logging
import os
import threading
import time
from typing import Optional

import numpy as np
import psutil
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

# Single inference at a time. Even Kokoro can spike RAM if multiple
# requests overlap; the lock keeps the daemon predictable and protects
# the M4 Max from memory pressure. Non-blocking — busy callers get 503
# + Retry-After instead of queueing.
_inference_lock = threading.Lock()

# Refuse TTS if available RAM falls below this threshold. Kokoro is
# small (~200 MB resident) but psutil is cheap and the guard protects
# the host if some other workload is already pushing memory limits.
MIN_FREE_RAM_GB_TTS = 1.5


def _available_gb() -> float:
    return psutil.virtual_memory().available / (1024**3)


def _check_capacity(min_gb: float) -> tuple[bool, str]:
    free = _available_gb()
    if free < min_gb:
        return False, f"only {free:.1f} GB available, need {min_gb:.1f} GB headroom"
    return True, ""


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


# Disable FastAPI's default OpenAPI surfaces — daemon is internal-only.
# /docs, /redoc, /openapi.json would otherwise leak the API schema and
# field shapes to anyone who finds local.mondello.dev.
app = FastAPI(
    title="mondello-local-inference",
    version="0.1.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


# Cap request bodies. Kokoro tops out at ~9.5k chars + a few hundred bytes
# of metadata; FLUX prompts are ~1.2k chars max. 64 KiB is generous.
MAX_BODY_BYTES = 64 * 1024


@app.middleware("http")
async def cap_body_size(request: Request, call_next):
    cl = request.headers.get("content-length")
    if cl is not None and cl.isdigit() and int(cl) > MAX_BODY_BYTES:
        return Response(
            content='{"detail":"request too large"}',
            status_code=413,
            media_type="application/json",
        )
    return await call_next(request)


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
    """Liveness + minimal status. Public (no auth) so the tunnel can probe.
    Sanitized so a stranger learns nothing useful — no paths, no error
    messages, no auth-config introspection. The Worker uses /tts directly
    with bearer tokens; it doesn't need anything more from /health.
    """
    return {
        "status": "ok",
        "providers": {
            "tts": "ready" if _kokoro else "warming" if _kokoro_load_error is None else "unavailable",
        },
    }


@app.get("/diag", dependencies=[Depends(_require_auth)])
def diag() -> dict:
    """Detailed model + path status. Bearer-gated so it can ship paths and
    error messages without leaking them to the world.
    """
    return {
        "status": "ok",
        "version": "0.2.0",
        "providers": {
            "kokoro": {
                "status": "loaded" if _kokoro else ("error" if _kokoro_load_error else "not_loaded"),
                "model_path": KOKORO_MODEL_PATH,
                "model_present": os.path.exists(KOKORO_MODEL_PATH),
                "load_error": _kokoro_load_error,
            },
        },
    }


class TtsRequest(BaseModel):
    text: str = Field(min_length=1, max_length=9500)
    voice: str = Field(default="af_sky")  # Kokoro voice ids: af_sky, af_bella, af_nicole, am_adam, etc.
    speed: float = Field(default=1.0, ge=0.5, le=2.0)


@app.post("/tts", dependencies=[Depends(_require_auth)])
def tts(req: TtsRequest) -> Response:
    ok, reason = _check_capacity(MIN_FREE_RAM_GB_TTS)
    if not ok:
        raise HTTPException(
            status_code=503,
            headers={"retry-after": "30"},
            detail={"error": "insufficient_memory", "reason": reason},
        )
    if not _inference_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=503,
            headers={"retry-after": "30"},
            detail={"error": "busy", "hint": "another inference in flight; retry in 30s"},
        )
    try:
        return _do_tts(req)
    finally:
        _inference_lock.release()


def _do_tts(req: TtsRequest) -> Response:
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


# Image generation lives at Cloudflare Workers AI now (FLUX.1-schnell via
# the env.AI binding inside the mondello-dev Worker). Local FLUX was
# dropped after a kernel panic from concurrent inference under memory
# pressure. This daemon is TTS-only.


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
