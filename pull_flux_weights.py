"""
One-shot: download FLUX.1-schnell weights (~7 GB after 4-bit quantize, more
during download). Run once before /image will work.

Run:
    uv run python pull_flux_weights.py

After it finishes, the daemon's /image endpoint will return JPEG bytes within
~10-30s per call instead of timing out the Worker on the first request.
"""

from __future__ import annotations

import sys
import time

print("Loading FLUX.1-schnell (this downloads ~7 GB the first time)...", flush=True)
t0 = time.perf_counter()

from mflux.models.flux.variants.txt2img.flux import Flux1
from mflux.models.common.config.model_config import ModelConfig

flux = Flux1(quantize=4, model_config=ModelConfig.schnell())

elapsed = time.perf_counter() - t0
print(f"FLUX.1-schnell loaded in {elapsed:.1f}s", flush=True)
print("Weights cached. Daemon /image endpoint is now usable.", flush=True)
sys.exit(0)
