# mondello-local-inference

Kokoro TTS daemon serving as a fallback for [`mondello.dev`](https://mondello.dev)
when the primary hosted provider (Groq PlayAI) is unreachable. Runs on
Apple Silicon via launchd, exposed at `https://local.mondello.dev` via
a Cloudflare Tunnel with bearer-token auth.

## Why

`mondello.dev` exposes a paid x402 audio narration endpoint at
`/api/x402/media/narrate`. The endpoint follows
**`validate → deliver → settle`**: USDC only moves on the EIP-3009
authorization *after* bytes are produced. To deliver bytes when the
hosted Groq path is down, the Worker falls through to this daemon over
a Cloudflare Tunnel. Local inference is the insurance policy that keeps
revenue flowing without a single point of failure.

A previous version of this daemon also hosted FLUX.1-schnell for image
generation. That triggered a kernel panic on the host under memory
pressure (concurrent inference vs. local VM workload), so image gen was
moved to **Cloudflare Workers AI** — same model, hosted, no machine
load. This daemon is now TTS-only.

## Endpoints

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/health` | none | Liveness + sanitized provider state for tunnel probes |
| GET | `/diag` | bearer | Detailed paths + load errors (debugging) |
| POST | `/tts` | bearer | Kokoro TTS, returns `audio/mpeg` |

`/tts` body:
```json
{ "text": "string (1..9500 chars)", "voice": "af_sky", "speed": 1.0 }
```

Response headers include `x-mondello-provider: local-kokoro`,
`x-mondello-elapsed-ms`, `x-mondello-chars`.

## Setup

```bash
git clone https://github.com/integrate-your-mind/mondello-local-inference
cd mondello-local-inference
uv sync

# Kokoro v1.0 weights (~330 MB model, ~28 MB voices)
mkdir -p ~/.cache/mondello-local-inference
curl -L "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx" \
  -o ~/.cache/mondello-local-inference/kokoro-v1.0.onnx
curl -L "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin" \
  -o ~/.cache/mondello-local-inference/voices-v1.0.bin

# Shared secret
openssl rand -hex 32 > /tmp/.s
mkdir -p ~/.config/mondello-local-inference
printf 'LOCAL_INFERENCE_TOKEN=%s\n' "$(cat /tmp/.s)" > ~/.config/mondello-local-inference/env
chmod 600 ~/.config/mondello-local-inference/env
rm /tmp/.s

# Run
set -a; source ~/.config/mondello-local-inference/env; set +a
uv run uvicorn main:app --host 127.0.0.1 --port 8787
```

Probe locally:

```bash
curl http://127.0.0.1:8787/health
curl -X POST http://127.0.0.1:8787/tts \
  -H "Authorization: Bearer $LOCAL_INFERENCE_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"text":"Hello from local inference."}' \
  -o probe.mp3
```

## Cloudflare Tunnel

```bash
cloudflared tunnel login                                            # browser auth
cloudflared tunnel create mondello-local-inference
cloudflared tunnel route dns mondello-local-inference local.mondello.dev
sed "s|<TUNNEL_ID>|$(cloudflared tunnel list --output json \
  | jq -r '.[] | select(.name=="mondello-local-inference") | .id')|g" \
  cloudflared-config.yml.example > ~/.cloudflared/mondello-local-inference.yml
cloudflared --config ~/.cloudflared/mondello-local-inference.yml \
  tunnel run mondello-local-inference
```

## Auto-start under launchd

```bash
cp launchd-mondello-inference.plist ~/Library/LaunchAgents/dev.mondello.local-inference.plist
cp launchd-cloudflared.plist        ~/Library/LaunchAgents/dev.mondello.cloudflared.plist
launchctl load -w ~/Library/LaunchAgents/dev.mondello.local-inference.plist
launchctl load -w ~/Library/LaunchAgents/dev.mondello.cloudflared.plist
```

The daemon is wrapped in `caffeinate -di` so the host won't sleep
mid-generation. Logs land at `/tmp/mondello-local-inference.log`.

## Hardening

The daemon is exposed publicly via the tunnel, so it's locked down:

- `/docs`, `/redoc`, `/openapi.json` are **disabled** so the API schema
  isn't world-readable.
- `/health` is sanitized — no paths, no error messages, no auth-config
  introspection. `/diag` carries that detail behind bearer auth.
- All inference is **serialized** with a non-blocking `threading.Lock`.
  Concurrent calls get `503 + Retry-After` instead of queueing — this
  is the lesson learned from the FLUX kernel panic.
- A `psutil` memory guard refuses `/tts` if free RAM is below 1.5 GB.
- Request bodies are capped at 64 KiB.
- Bearer tokens are compared with `hmac.compare_digest` (constant-time).

## License

Code: **Apache-2.0** (see `LICENSE`).

Models loaded by this daemon:
- **Kokoro-82M** — Apache-2.0, commercial use OK.
