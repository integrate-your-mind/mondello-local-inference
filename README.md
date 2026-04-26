# mondello-local-inference

Local fallback for `mondello.dev` x402 paid endpoints when MiniMax is
unavailable (e.g. expired subscription). Runs on the M4 Max via launchd,
exposed at `https://local.mondello.dev` via Cloudflare Tunnel.

## Why

Both `/api/x402/media/narrate` and `/api/x402/media/image/generate` were
charging per call **before** delivering, with refund-by-email as the only
recovery path. The Worker was refactored to `validate → deliver → settle`
(commit `819b121`) so failed calls no longer charge — but the endpoints
also stopped earning anything when MiniMax was down. This daemon brings
revenue back online: the Worker tries MiniMax first, falls back to local
inference, and only settles if either provider returns bytes.

## Setup

```bash
cd ~/mondello-local-inference
uv sync                                  # install deps
mkdir -p ~/.cache/mondello-local-inference
# Kokoro v0.19 ONNX (~330 MB) — pulls from HuggingFace on first run
curl -L "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/kokoro-v0_19.onnx" \
  -o ~/.cache/mondello-local-inference/kokoro-v0_19.onnx
curl -L "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/voices.json" \
  -o ~/.cache/mondello-local-inference/voices.json

# Generate a strong shared secret
openssl rand -hex 32                     # save this somewhere safe

# Point the daemon at it
export LOCAL_INFERENCE_TOKEN=<the-secret-above>

# Run for the first time (will load Kokoro on first /tts request)
uv run uvicorn main:app --host 127.0.0.1 --port 8787
```

Probe locally:

```bash
curl http://127.0.0.1:8787/health | jq .
curl -X POST http://127.0.0.1:8787/tts \
  -H "Authorization: Bearer $LOCAL_INFERENCE_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"text":"Hello from mondello dot dev local inference."}' \
  -o probe.mp3
afplay probe.mp3
```

## Cloudflare Tunnel

```bash
cloudflared tunnel login                          # one-time browser auth
cloudflared tunnel create mondello-local-inference
cloudflared tunnel route dns mondello-local-inference local.mondello.dev

# config at ~/.cloudflared/config.yml — see ./cloudflared-config.yml.example
cloudflared tunnel run mondello-local-inference
```

## Auto-start (launchd)

`launchd-mondello-inference.plist` runs the daemon at login and restarts
on crash. `launchd-cloudflared.plist` does the same for the tunnel.
Both are loaded with:

```bash
cp launchd-*.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/dev.mondello.local-inference.plist
launchctl load ~/Library/LaunchAgents/dev.mondello.cloudflared.plist
```

`caffeinate -di` is wrapped around the daemon so the M4 Max won't sleep
mid-generation.

## Worker integration

The Worker (`mondello-dev`) reads two env vars:

- `LOCAL_INFERENCE_URL` — `https://local.mondello.dev`
- `LOCAL_INFERENCE_TOKEN` — same secret as above

Provider chain in `src/lib/inference-providers.ts`:
1. MiniMax (if `MINIMAX_API_KEY` set + `MINIMAX_ENABLED !== "false"`)
2. Local (if `LOCAL_INFERENCE_URL` set + `/health` returns ok)
3. Otherwise: 402 with `retry: true` so caller is not charged.

## Status

- `/health` — ✅
- `/tts` (Kokoro) — ✅ implemented, awaiting model download
- `/image` (FLUX.1-schnell) — ⏳ stubbed; returns 501

## License

Models:
- Kokoro-82M — Apache 2.0 (commercial OK)
- FLUX.1-schnell — Apache 2.0 (commercial OK; **do NOT use FLUX.1-dev** —
  non-commercial license violates the x402 paid resource flow)
