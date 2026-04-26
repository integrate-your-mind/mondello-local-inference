#!/usr/bin/env zsh
# One-shot setup for the Cloudflare Tunnel that fronts the local inference
# daemon at https://local.mondello.dev. Run AFTER:
#   1. The daemon is running locally and curl http://127.0.0.1:8787/health is OK.
#   2. You've run `cloudflared tunnel login` in a browser. This drops a cert at
#      ~/.cloudflared/cert.pem; without it everything below fails.
#
# What this does:
#   - Creates a tunnel named `mondello-local-inference` (idempotent — checks first).
#   - Routes local.mondello.dev to the tunnel via Cloudflare DNS API.
#   - Writes ~/.cloudflared/config.yml from the .example template.
#   - Loads launchd jobs so the daemon + tunnel auto-start at login.
#
# Run with:  ./setup-tunnel.sh
set -euo pipefail

CFD=/opt/homebrew/bin/cloudflared
TUNNEL_NAME=mondello-local-inference
HOSTNAME=local.mondello.dev
HERE=${0:A:h}

if [[ ! -f ~/.cloudflared/cert.pem ]]; then
  echo "ERROR: ~/.cloudflared/cert.pem missing. Run 'cloudflared tunnel login' first." >&2
  exit 1
fi

if [[ ! -f ~/.config/mondello-local-inference/env ]]; then
  echo "ERROR: ~/.config/mondello-local-inference/env missing." >&2
  echo "  Generate one with: openssl rand -hex 32 > /tmp/secret && \\" >&2
  echo "    printf 'LOCAL_INFERENCE_TOKEN=%s\\n' \"\$(cat /tmp/secret)\" > ~/.config/mondello-local-inference/env" >&2
  exit 1
fi

# 1. Create tunnel (idempotent)
TUNNEL_ID=$($CFD tunnel list --output json 2>/dev/null | python3 -c "
import json, sys
for t in json.load(sys.stdin):
    if t.get('name') == '$TUNNEL_NAME':
        print(t['id']); sys.exit(0)
" || true)

if [[ -z "$TUNNEL_ID" ]]; then
  echo "creating tunnel $TUNNEL_NAME"
  $CFD tunnel create $TUNNEL_NAME
  TUNNEL_ID=$($CFD tunnel list --output json | python3 -c "
import json, sys
for t in json.load(sys.stdin):
    if t.get('name') == '$TUNNEL_NAME':
        print(t['id']); sys.exit(0)
")
fi
echo "tunnel id: $TUNNEL_ID"

# 2. DNS route (idempotent — cloudflared returns success if already routed)
echo "routing $HOSTNAME → tunnel $TUNNEL_ID"
$CFD tunnel route dns $TUNNEL_NAME $HOSTNAME || echo "  (DNS may already exist — continuing)"

# 3. Write a dedicated config (not the global ~/.cloudflared/config.yml,
#    which is already in use by another tunnel like edgekit-dev).
mkdir -p ~/.cloudflared
sed "s|<TUNNEL_ID>|$TUNNEL_ID|g" "$HERE/cloudflared-config.yml.example" > ~/.cloudflared/mondello-local-inference.yml
echo "wrote ~/.cloudflared/mondello-local-inference.yml"

# 4. Install launchd plists
mkdir -p ~/Library/LaunchAgents
cp "$HERE/launchd-mondello-inference.plist" ~/Library/LaunchAgents/dev.mondello.local-inference.plist
cp "$HERE/launchd-cloudflared.plist"        ~/Library/LaunchAgents/dev.mondello.cloudflared.plist

launchctl unload ~/Library/LaunchAgents/dev.mondello.local-inference.plist 2>/dev/null || true
launchctl unload ~/Library/LaunchAgents/dev.mondello.cloudflared.plist     2>/dev/null || true
launchctl load -w ~/Library/LaunchAgents/dev.mondello.local-inference.plist
launchctl load -w ~/Library/LaunchAgents/dev.mondello.cloudflared.plist

echo
echo "✓ Tunnel + daemon are now under launchd. Verify with:"
echo "  curl https://local.mondello.dev/health | jq ."
echo
echo "Next: tell Claude to set Worker secrets so the blog uses local fallback:"
echo "  pnpm wrangler secret put LOCAL_INFERENCE_URL    # paste: https://local.mondello.dev"
echo "  pnpm wrangler secret put LOCAL_INFERENCE_TOKEN  # paste: \$(cat ~/.config/mondello-local-inference/env | cut -d= -f2)"
echo "  pnpm wrangler secret put MINIMAX_ENABLED        # paste: false"
