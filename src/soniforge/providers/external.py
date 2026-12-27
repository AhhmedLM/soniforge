"""Extensible local command (e.g. AudioGen / Stable Audio CLI) and generic HTTP audio provider hooks."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from ..core.audio_io import load_audio
from ..core.types import ProviderError, SFXEventSpec
from .base import BaseAudioProvider, compute_cache_key, load_cached_audio, save_cached_audio


class CommandProvider(BaseAudioProvider):
    """
    Runs a user-configured local CLI generator (e.g. AudioGen / Stable Audio Open script).
    Configure via `event.params["command"]` or env `SONIFORGE_COMMAND_TEMPLATE` using placeholders:
    `{prompt}`, `{out}`, `{duration}`, `{sr}`, `{seed}`.
    """

    name = "command"

    def is_available(self) -> bool:
        return bool(os.environ.get("SONIFORGE_COMMAND_TEMPLATE"))

    def generate(
        self,
        event: SFXEventSpec,
        sr: int = 48000,
        event_index: int = 0,
    ) -> np.ndarray:
        template = str(event.params.get("command") or os.environ.get("SONIFORGE_COMMAND_TEMPLATE", "")).strip()
        if not template:
            raise ProviderError(
                "Command provider requires params.command or SONIFORGE_COMMAND_TEMPLATE environment variable"
            )
        prompt = event.prompt or (event.sfx.replace("_", " ") if event.sfx else "cinematic sound effect")
        dur = float(event.duration if event.duration is not None else 1.5)
        seed = int(event.seed if event.seed is not None else 2026) + int(event.variation or 0) * 7919

        cache_key = compute_cache_key(self.name, {"template": template, "prompt": prompt, "dur": dur, "seed": seed})
        cached = load_cached_audio(cache_key, sr=sr)
        if cached is not None:
            return cached

        with tempfile.TemporaryDirectory(prefix="soniforge_cmd_") as tmpdir:
            out_wav = Path(tmpdir) / "generated.wav"
            argv = [
                part.format(prompt=prompt, out=str(out_wav), duration=f"{dur:.3f}", sr=str(sr), seed=str(seed))
                for part in shlex.split(template)
            ]
            res = subprocess.run(argv, capture_output=True, text=True, timeout=180)
            if res.returncode != 0 or not out_wav.exists():
                raise ProviderError(
                    f"Command provider failed (rc={res.returncode}): {res.stderr.strip() or 'no output file written'}"
                )
            audio, _ = load_audio(out_wav, target_sr=sr, channels=2)

        save_cached_audio(cache_key, audio, sr=sr)
        return audio.astype(np.float32)


class HTTPProvider(BaseAudioProvider):
    """
    Generic HTTP POST JSON-to-audio provider hook (zero extra dependencies).
    Configure endpoint via `event.params["url"]` or env `SONIFORGE_HTTP_URL`
    (optional Bearer token via `SONIFORGE_HTTP_TOKEN`).
    """

    name = "http"

    def is_available(self) -> bool:
        return bool(os.environ.get("SONIFORGE_HTTP_URL"))

    def generate(
        self,
        event: SFXEventSpec,
        sr: int = 48000,
        event_index: int = 0,
    ) -> np.ndarray:
        url = str(event.params.get("url") or os.environ.get("SONIFORGE_HTTP_URL", "")).strip()
        if not url:
            raise ProviderError("HTTP provider requires params.url or SONIFORGE_HTTP_URL environment variable")
        prompt = event.prompt or (event.sfx.replace("_", " ") if event.sfx else "cinematic sound effect")
        dur = float(event.duration if event.duration is not None else 1.5)
        seed = int(event.seed if event.seed is not None else 2026) + int(event.variation or 0) * 7919
        payload = {"prompt": prompt, "duration": dur, "sample_rate": sr, "seed": seed}

        cache_key = compute_cache_key(self.name, {"url": url, **payload})
        cached = load_cached_audio(cache_key, sr=sr)
        if cached is not None:
            return cached

        headers = {"Content-Type": "application/json"}
        token = os.environ.get("SONIFORGE_HTTP_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"

        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw_bytes = resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ProviderError(f"HTTP audio provider request failed: {exc}") from exc

        with tempfile.TemporaryDirectory(prefix="soniforge_http_") as tmpdir:
            tmp_file = Path(tmpdir) / "response.wav"
            tmp_file.write_bytes(raw_bytes)
            audio, _ = load_audio(tmp_file, target_sr=sr, channels=2)

        save_cached_audio(cache_key, audio, sr=sr)
        return audio.astype(np.float32)
