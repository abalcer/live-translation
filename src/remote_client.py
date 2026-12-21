"""
Client side of inference_server.py (config.yaml `remote.pipeline`): the models
run on the PC's GPU while this machine only captures, cuts utterances (VAD)
and plays the result. STT -> translation -> TTS -> RVC run in a single
request per utterance.

Wire format (HTTP/1.1 keep-alive, one request per utterance):

    GET  /health -> JSON {"stt": ..., "tts": ..., "translate": ..., "vc": bool,
                          "sample_rate": int}
    POST /translate?speak=1&speed=1.0&voice_reference=...&voice_reference_text=...
                   &language=...&target_lang=...
                 (language: force Whisper to it, no detection or language filter;
                  target_lang: overrides translation.direction_map; both optional)
                 body: mono float32 LE samples at 16 kHz
                 -> uint32 LE n, n bytes of UTF-8 JSON
                      {"text", "lang", "dropped" (reason or null),
                       "translation", "tgt_lang",
                       "stt_ms", "llm_ms", "tts_ms", "vc_ms" (null if no RVC)},
                    then mono float32 LE samples at TTS_SAMPLE_RATE
                    (none if dropped, empty translation or speak=0)
    Errors: non-2xx status with a JSON {"error": "..."} body.

A phrase of a few seconds is ~100-200 KB each way, so on a wired LAN the
transfer adds only a few milliseconds.
"""
from __future__ import annotations

import json
import logging
import struct
import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np
import requests

from src.utils import TTS_SAMPLE_RATE

logger = logging.getLogger("live-translation.remote")


class RemoteError(RuntimeError):
    pass


@dataclass
class PipelineResult:
    """One utterance through POST /translate."""
    text: str
    lang: str
    dropped: Optional[str]       # why STT output was not translated, or None
    translation: str
    tgt_lang: str
    stt_ms: float
    llm_ms: float
    tts_ms: float
    vc_ms: Optional[float]       # None if RVC did not run
    audio: np.ndarray            # empty if nothing was voiced


class RemotePipeline:
    """STT -> translation -> TTS -> RVC on the server in one request per utterance."""

    def __init__(self, cfg):
        rcfg = cfg.remote
        self.url = rcfg.url.rstrip("/")
        self.timeout = float(rcfg.get("timeout_s", 30))
        # requests.Session is not guaranteed thread-safe and several utterances
        # are in flight at once, so each worker thread gets its own connection.
        self._local = threading.local()

    def _request(self, method: str, path: str, **kwargs) -> requests.Response:
        session = getattr(self._local, "session", None)
        if session is None:
            session = self._local.session = requests.Session()
        try:
            resp = session.request(method, self.url + path, timeout=self.timeout, **kwargs)
        except requests.RequestException as exc:
            raise RemoteError(f"inference server {self.url} unreachable: {exc}") from exc
        if not resp.ok:
            try:
                detail = resp.json().get("error", resp.text)
            except ValueError:
                detail = resp.text
            raise RemoteError(f"{method} {path} -> HTTP {resp.status_code}: {detail}")
        return resp

    def load(self, speaking: bool) -> None:
        """Check that the server has what the routes need (it warmed its models up at startup)."""
        info = self._request("GET", "/health").json()
        if not info.get("stt") or not info.get("translate"):
            raise RemoteError(f"inference server {self.url} has no STT/translation loaded")
        if speaking and not info.get("tts"):
            raise RemoteError(f"inference server {self.url} has no TTS loaded")
        if speaking and info.get("sample_rate") != TTS_SAMPLE_RATE:
            raise RemoteError(
                f"TTS sample rate mismatch: server {info.get('sample_rate')} Hz, "
                f"local {TTS_SAMPLE_RATE} Hz (AudioPlayer is opened at the local rate)"
            )
        logger.info("Remote pipeline ready at %s: STT %s -> %s -> %s%s", self.url,
                    info["stt"], info["translate"], info.get("tts") or "text only",
                    " + RVC" if info.get("vc") else "")

    def process(self, audio: np.ndarray, speak: bool, speed_factor: float = 1.0,
                voice_reference: str = "", voice_reference_text: str = "",
                language: Optional[str] = None, target_lang: Optional[str] = None) -> PipelineResult:
        params = {
            "speak": "1" if speak else "0",
            "speed": f"{speed_factor:.3f}",
            "voice_reference": voice_reference,
            "voice_reference_text": voice_reference_text,
            "language": language,
            "target_lang": target_lang,
        }
        resp = self._request(
            "POST", "/translate", params={k: v for k, v in params.items() if v},
            data=np.ascontiguousarray(audio, dtype="<f4").tobytes(),
            headers={"Content-Type": "application/octet-stream"},
        )
        body = resp.content
        (n,) = struct.unpack_from("<I", body, 0)
        meta = json.loads(body[4:4 + n].decode("utf-8"))
        return PipelineResult(
            text=meta.get("text", ""), lang=meta.get("lang", ""), dropped=meta.get("dropped"),
            translation=meta.get("translation", ""), tgt_lang=meta.get("tgt_lang", ""),
            stt_ms=float(meta.get("stt_ms") or 0.0), llm_ms=float(meta.get("llm_ms") or 0.0),
            tts_ms=float(meta.get("tts_ms") or 0.0),
            vc_ms=float(meta["vc_ms"]) if meta.get("vc_ms") is not None else None,
            audio=np.frombuffer(body[4 + n:], dtype="<f4").astype(np.float32),
        )
