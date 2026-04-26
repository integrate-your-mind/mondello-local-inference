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

# FLUX path — point at a local mflux-format mirror to avoid the gated HF
# repo. `madroid/flux.1-schnell-mflux-4bit` is the community 4-bit quantized
# version that mflux loads directly via model_path.
FLUX_MODEL_PATH = os.environ.get("FLUX_MODEL_PATH", os.path.expanduser("~/.cache/mondello-local-inference/flux-schnell-4bit"))

# Lazy globals — populated on first request so the daemon starts fast.
_kokoro = None
_kokoro_load_error: Optional[str] = None
_flux = None
_flux_load_error: Optional[str] = None

# Single inference at a time. mflux is sync-blocking and shares one MLX
# context per process; running two FLUX generations concurrently doubles
# resident memory and has caused a kernel panic on this machine. The lock
# is non-blocking — busy callers get 503 + retry-after instead of queueing.
_inference_lock = threading.Lock()

# Refuse heavy inference if available RAM falls below this. Tuned for the
# host: 48 GB physical, ~10-15 GB pinned by VM + browsers + Codex agents,
# FLUX-schnell 4-bit needs ~7-8 GB peak per call. 12 GB headroom keeps us
# clear of the macOS compressor 100% threshold that caused the panic.
MIN_FREE_RAM_GB_IMAGE = 12.0
MIN_FREE_RAM_GB_TTS = 1.5
# Auto-unload FLUX from memory after this many seconds of idle. Frees ~7 GB
# back to the OS so other workloads on the Mac don't compete during quiet
# periods. A new /image call will reload it (one-time ~10s warm-up).
FLUX_IDLE_UNLOAD_SECONDS = 600
_flux_last_used = 0.0


def _available_gb() -> float:
    return psutil.virtual_memory().available / (1024**3)


def _check_capacity(min_gb: float) -> tuple[bool, str]:
    free = _available_gb()
    if free < min_gb:
        return False, f"only {free:.1f} GB available, need {min_gb:.1f} GB headroom"
    return True, ""


def _maybe_unload_idle_flux() -> None:
    """If FLUX has been idle past the threshold, release it. Called from /tts
    paths and the periodic background sweep (if added later).
    """
    global _flux
    if _flux is None:
        return
    if time.time() - _flux_last_used < FLUX_IDLE_UNLOAD_SECONDS:
        return
    log.info("auto-unloading idle FLUX after %ds idle", FLUX_IDLE_UNLOAD_SECONDS)
    _flux = None
    import gc
    gc.collect()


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


def _load_flux():
    global _flux, _flux_load_error
    if _flux is not None or _flux_load_error is not None:
        return
    try:
        from mflux.models.flux.variants.txt2img.flux import Flux1
        from mflux.models.common.config.model_config import ModelConfig

        if not os.path.isdir(FLUX_MODEL_PATH):
            raise FileNotFoundError(
                f"FLUX weights not found at {FLUX_MODEL_PATH}. Run: "
                f"hf download madroid/flux.1-schnell-mflux-4bit --local-dir {FLUX_MODEL_PATH}"
            )
        log.info("loading FLUX.1-schnell from %s", FLUX_MODEL_PATH)
        _flux = Flux1(model_path=FLUX_MODEL_PATH, model_config=ModelConfig.schnell())
        log.info("FLUX loaded")
    except Exception as e:
        _flux_load_error = f"{type(e).__name__}: {e}"
        log.error("FLUX load failed: %s", _flux_load_error)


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
    messages, no auth-config introspection. The Worker uses /tts and /image
    directly with bearer tokens; it doesn't need anything more from /health.
    """
    return {
        "status": "ok",
        "providers": {
            "tts": "ready" if _kokoro else "warming" if _kokoro_load_error is None else "unavailable",
            "image": "ready" if _flux else "warming" if _flux_load_error is None else "unavailable",
        },
    }


@app.get("/diag", dependencies=[Depends(_require_auth)])
def diag() -> dict:
    """Detailed model + path status. Bearer-gated so it can ship paths and
    error messages without leaking them to the world.
    """
    return {
        "status": "ok",
        "version": "0.1.0",
        "providers": {
            "kokoro": {
                "status": "loaded" if _kokoro else ("error" if _kokoro_load_error else "not_loaded"),
                "model_path": KOKORO_MODEL_PATH,
                "model_present": os.path.exists(KOKORO_MODEL_PATH),
                "load_error": _kokoro_load_error,
            },
            "flux": {
                "status": "loaded" if _flux else ("error" if _flux_load_error else "not_loaded"),
                "model_path": FLUX_MODEL_PATH,
                "model_present": os.path.isdir(FLUX_MODEL_PATH),
                "load_error": _flux_load_error,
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
        _maybe_unload_idle_flux()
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


class ImageRequest(BaseModel):
    title: str = Field(min_length=1, max_length=500)
    excerpt: Optional[str] = Field(default=None, max_length=1200)
    aspect_ratio: str = Field(default="16:9", pattern=r"^(16:9|1:1|4:3)$")
    style: str = Field(default="editorial-minimal")


_ASPECT_DIMS = {
    "16:9": (1280, 720),
    "1:1": (1024, 1024),
    "4:3": (1024, 768),
}
_STYLE_SUFFIX = {
    "editorial-minimal": ", clean editorial illustration, minimalist composition, soft natural lighting, generous negative space",
    "photographic": ", professional photography, sharp focus, natural lighting, high detail",
    "illustration": ", digital illustration, stylized, vibrant colors, distinctive character",
}


@app.post("/image", dependencies=[Depends(_require_auth)])
def image(req: ImageRequest) -> Response:
    ok, reason = _check_capacity(MIN_FREE_RAM_GB_IMAGE)
    if not ok:
        raise HTTPException(
            status_code=503,
            headers={"retry-after": "60"},
            detail={"error": "insufficient_memory", "reason": reason},
        )
    if not _inference_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=503,
            headers={"retry-after": "60"},
            detail={"error": "busy", "hint": "another inference in flight; retry in 60s"},
        )
    try:
        return _do_image(req)
    finally:
        _inference_lock.release()


def _do_image(req: ImageRequest) -> Response:
    global _flux_last_used
    _load_flux()
    if _flux is None:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "flux_unavailable",
                "load_error": _flux_load_error,
                "hint": (
                    "Run: cd ~/mondello-local-inference && uv run hf download "
                    "madroid/flux.1-schnell-mflux-4bit --local-dir "
                    f"{FLUX_MODEL_PATH}, then restart the daemon"
                ),
            },
        )

    width, height = _ASPECT_DIMS.get(req.aspect_ratio, (1024, 1024))
    style_suffix = _STYLE_SUFFIX.get(req.style, "")
    prompt = req.title
    if req.excerpt:
        prompt = f"{prompt}. {req.excerpt}"
    prompt = f"{prompt}{style_suffix}"

    seed = int(time.time() * 1000) & 0x7FFFFFFF

    t0 = time.perf_counter()
    try:
        gen = _flux.generate_image(
            seed=seed,
            prompt=prompt,
            num_inference_steps=4,  # schnell is 4-step
            height=height,
            width=width,
            guidance=4.0,
        )
    except Exception as e:
        log.exception("flux inference failed")
        raise HTTPException(status_code=502, detail=f"flux inference failed: {type(e).__name__}: {e}") from e

    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    buf = io.BytesIO()
    gen.image.save(buf, format="JPEG", quality=92, optimize=True)
    buf.seek(0)
    bytes_count = buf.getbuffer().nbytes

    _flux_last_used = time.time()

    log.info(
        "image ok prompt_chars=%d %dx%d elapsed_ms=%d bytes=%d seed=%d",
        len(prompt), width, height, elapsed_ms, bytes_count, seed,
    )

    return Response(
        content=buf.read(),
        media_type="image/jpeg",
        headers={
            "x-mondello-provider": "local-flux-schnell",
            "x-mondello-elapsed-ms": str(elapsed_ms),
            "x-mondello-seed": str(seed),
            "x-mondello-dims": f"{width}x{height}",
        },
    )


@app.post("/admin/unload-flux", dependencies=[Depends(_require_auth)])
def unload_flux() -> dict:
    """Force-release FLUX from memory. Use to free ~7 GB before heavy
    non-inference work (compile, big build, restoring from a hung Mac)."""
    global _flux
    if not _inference_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="inference in flight; retry once /image returns")
    try:
        was_loaded = _flux is not None
        _flux = None
        import gc
        gc.collect()
        return {"unloaded": was_loaded, "available_gb": round(_available_gb(), 1)}
    finally:
        _inference_lock.release()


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
