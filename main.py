"""
Live speech translation with real-time voice cloning, routed through
BlackHole virtual audio devices into Google Meet.

Pipeline per route:

    capture -> VAD -> STT (mlx-whisper) -> LLM translate (Ollama)
            -> TTS (voice clone) -> [RVC voice conversion] -> playback

The RVC stage is optional (config.yaml tts.voice_conversion.enabled) and runs
in the same TTS worker thread, right after synthesis. A route with
`speak: false` stops after translation and only prints the text.

With remote.pipeline the models run on the PC's GPU instead
(inference_server.py): STT -> translation -> TTS -> RVC in one request per
utterance, up to remote.max_in_flight utterances on the server at once; this
machine then only captures, runs the VAD and plays the result.

Stages run as independent asyncio tasks connected by asyncio.Queue, so while
utterance N is being synthesized, utterance N+1 is already being
transcribed - true pipeline execution instead of one long blocking chain.

Run:
    source .venv/bin/activate
    python main.py
"""
from __future__ import annotations

import asyncio
import functools
import logging
import signal
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from src.audio_stream import AudioCapture, AudioPlayer
from src.remote_client import RemotePipeline
from src.stt_transcriber import create_transcriber
from src.translator import Translator
from src.tts_cloner import WARMUP_TEXT, VoiceCloner
from src.utils import (SAMPLE_RATE, TTS_SAMPLE_RATE, LatencyTracker, badge, direction_bg, load_config,
                       setup_logging)
from src.vad_processor import Utterance, VADProcessor
from src.voice_converter import VoiceConverter

logger = logging.getLogger("live-translation.main")


def adaptive_speed_factor(adaptive_cfg, queued_s: float) -> float:
    """
    Speaking-rate multiplier for the next phrase (config.yaml tts.adaptive_speed),
    from how much translation is still waiting to be played. English TTS of a
    translation runs ~1.5x longer than the Russian source at speed 1.0, so
    continuous speech piles up a backlog; like a human interpreter, speak
    faster while behind and return to the normal pace once caught up.
    Linear from 1.0 at start_s to max_factor at full_s.
    """
    if not adaptive_cfg or not adaptive_cfg.get("enabled"):
        return 1.0
    start = float(adaptive_cfg.get("start_s", 2.0))
    full = float(adaptive_cfg.get("full_s", 8.0))
    top = float(adaptive_cfg.get("max_factor", 1.3))
    ratio = min(1.0, max(0.0, (queued_s - start) / max(full - start, 1e-6)))
    return 1.0 + (top - 1.0) * ratio


@dataclass
class Phrase:
    """Text of one utterance between stages: the transcript, then its translation."""
    route: str
    utterance_id: int
    text: str
    lang: str
    tracker: LatencyTracker


class Pipeline:
    def __init__(self, cfg):
        self.cfg = cfg
        self.routes: List[dict] = [r for r in cfg.routes if r.get("enabled", True)]
        if not self.routes:
            raise RuntimeError("No enabled routes in config.yaml -> routes")
        self._route_cfg = {r["name"]: r for r in self.routes}
        self._any_speaking = any(r.get("speak", True) for r in self.routes)
        # Log colour per route, by the language it translates into (the most
        # common translation.direction_map target unless the route sets target_lang).
        default_tgt = Counter(cfg.translation.direction_map.values()).most_common(1)[0][0]
        self._bg = {r["name"]: direction_bg(r.get("target_lang") or default_tgt) for r in self.routes}

        qsize = cfg.pipeline.max_queue_size
        self.frame_queues: Dict[str, asyncio.Queue] = {}
        self.utterance_queue: "asyncio.Queue[Utterance]" = asyncio.Queue(maxsize=qsize)
        self.stt_out_queue: "asyncio.Queue[Phrase]" = asyncio.Queue(maxsize=qsize)
        self.translate_out_queue: "asyncio.Queue[Phrase]" = asyncio.Queue(maxsize=qsize)
        self._remote_out_queue: asyncio.Queue = asyncio.Queue(maxsize=qsize)

        self.captures: Dict[str, AudioCapture] = {}
        self.players: Dict[str, AudioPlayer] = {}
        self.vads: Dict[str, VADProcessor] = {}

        remote_cfg = cfg.get("remote") or {}
        self.remote = RemotePipeline(cfg) if remote_cfg.get("pipeline") else None
        self.transcriber = None
        self.translator = None
        self.voice_cloner = None
        self.voice_converter = None
        if self.remote is not None:
            # Up to this many utterances are on the server at once, so STT of the
            # next one overlaps TTS of the previous (the server locks per stage).
            self._remote_executor = ThreadPoolExecutor(
                max_workers=int(remote_cfg.get("max_in_flight", 3)), thread_name_prefix="remote")
            self._executors = [self._remote_executor]
        else:
            self.transcriber = create_transcriber(cfg)
            self.translator = Translator(cfg)
            if self._any_speaking:
                self.voice_cloner = VoiceCloner(cfg, transcribe_fn=self.transcriber.transcribe)
                self.voice_converter = VoiceConverter.from_config(cfg)
            # One thread each: a single Metal/MPS context must not be used concurrently.
            self._stt_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt")
            self._tts_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")
            self._executors = [self._stt_executor, self._tts_executor]
        self._tasks: List[asyncio.Task] = []

    # ---- setup ------------------------------------------------------------
    def load_models(self) -> None:
        if self.remote is not None:
            self.remote.load(speaking=self._any_speaking)  # the server warmed up at startup
            return
        logger.info("Loading models (first run can take a while - downloading weights)...")
        self.translator.warmup()
        self.transcriber.load()
        if self.voice_cloner is not None:
            self.voice_cloner.load()
            self._warmup_tts()
            if self.voice_converter is not None:
                # The worker warms itself up (rmvpe, FAISS index, Metal kernels)
                # before reporting ready.
                self.voice_converter.load()
        else:
            logger.info("All routes are text-only (speak: false) - skipping TTS model load.")
        logger.info("All models ready.")

    def _warmup_tts(self) -> None:
        """
        F5-TTS/XTTS lazily preprocess+cache each reference wav on its first
        `synthesize()` call, which otherwise makes the very first live
        utterance far slower than every subsequent one (observed ~14s vs
        ~5s). Pay that cost once here instead of on the first real phrase.
        """
        seen: set = set()
        for route in self.routes:
            ref = route.get("voice_reference", "")
            if not route.get("speak", True) or ref in seen:
                continue
            seen.add(ref)
            logger.info("Warming up TTS voice reference: %s", ref)
            try:
                # Warm up in the language the TTS will actually speak: a Russian
                # phrase through an English-only engine (Kokoro) only produces
                # phonemizer "words count mismatch" warnings.
                self.voice_cloner.synthesize(WARMUP_TEXT, "en", ref, route.get("voice_reference_text", ""))
            except Exception:
                logger.exception("TTS warm-up failed for %s", ref)

    def build_audio(self, loop: asyncio.AbstractEventLoop) -> None:
        devices = self.cfg.audio.devices
        for route in self.routes:
            name = route["name"]
            # Unbounded: max_queue_size (8 blocks = 256 ms of audio) would make the
            # capture callback drop microphone frames whenever the event loop
            # stalls for a moment. The VAD consumer is fast and catches up.
            frame_q: asyncio.Queue = asyncio.Queue()
            self.frame_queues[name] = frame_q

            self.captures[name] = AudioCapture(
                device_name=devices[route["input_device"]],
                sample_rate=SAMPLE_RATE,
                blocksize=self.cfg.audio.blocksize,
                loop=loop,
                out_queue=frame_q,
            )
            if route.get("speak", True):
                self.players[name] = AudioPlayer(
                    device_name=devices[route["output_device"]],
                    sample_rate=TTS_SAMPLE_RATE,
                    blocksize=self.cfg.audio.blocksize,
                )
            self.vads[name] = VADProcessor(
                route=name, cfg=self.cfg, utterance_queue=self.utterance_queue, loop=loop,
            )

    def start_audio(self) -> None:
        for cap in self.captures.values():
            cap.start()
        for player in self.players.values():
            player.start()

    def stop_audio(self) -> None:
        for cap in self.captures.values():
            cap.stop()
        for player in self.players.values():
            player.stop()

    # ---- helpers ------------------------------------------------------------
    def _tag(self, route: str) -> str:
        """The route's name as a coloured log badge."""
        return badge(route, self._bg[route])

    def _speak(self, route: str) -> bool:
        return self._route_cfg[route].get("speak", True)

    def _speed(self, route: str) -> float:
        return adaptive_speed_factor(self.cfg.tts.get("adaptive_speed"), self.players[route].queued_seconds)

    def _play(self, route: str, tracker: LatencyTracker, audio: np.ndarray, text: str, speed: float) -> None:
        player = self.players[route]
        # Translation still playing ahead of this phrase = extra delay the
        # listener waits on top of TOTAL. Growing values mean you speak
        # faster than the translation can be voiced.
        ahead_s = player.queued_seconds
        player.play(audio)
        logger.info(tracker.report(extra=f'QUEUE {ahead_s:4.1f}s | SPEED {speed:.2f}x | "{text}"', bg=self._bg[route]))
        if ahead_s > self.cfg.pipeline.get("queue_warn_s", 8.0):
            logger.warning("%s translation is %.1fs behind - pause briefly to let it catch up",
                           self._tag(route), ahead_s)

    # ---- local stages -----------------------------------------------------
    async def _vad_stage(self, route: str) -> None:
        await self.vads[route].run(self.frame_queues[route])

    async def _stt_stage(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            utt = await self.utterance_queue.get()
            forced = self._route_cfg[utt.route].get("stt_language") or None
            try:
                text, lang = await loop.run_in_executor(
                    self._stt_executor, self.transcriber.transcribe, utt.audio, forced
                )
            except Exception:
                logger.exception("%s STT failed on utterance #%d", self._tag(utt.route), utt.utterance_id)
                continue
            utt.tracker.mark("stt")
            if not text.strip():
                continue
            reason = self.transcriber.reject_reason(text, lang, forced=bool(forced))
            if reason:
                logger.info("%s dropped STT(%s) %r: %s", self._tag(utt.route), lang, text, reason)
                continue
            logger.info("%s STT(%s): %s", self._tag(utt.route), lang, text)
            await self.stt_out_queue.put(Phrase(utt.route, utt.utterance_id, text, lang, utt.tracker))

    async def _translate_stage(self) -> None:
        while True:
            item = await self.stt_out_queue.get()
            translated, tgt_lang = await self.translator.translate(
                item.text, item.lang, self._route_cfg[item.route].get("target_lang") or None)
            item.tracker.mark("llm")
            if not translated.strip():
                continue
            logger.info("%s LLM(%s): %s", self._tag(item.route), tgt_lang, translated)
            if not self._speak(item.route):
                # text-only route: the console line above is the deliverable.
                item.tracker.mark("tts")
                logger.info(item.tracker.report(extra=f'"{translated}"', bg=self._bg[item.route]))
                continue
            await self.translate_out_queue.put(Phrase(item.route, item.utterance_id, translated,
                                                      tgt_lang, item.tracker))

    async def _tts_stage(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            item = await self.translate_out_queue.get()
            rcfg = self._route_cfg[item.route]
            speed = self._speed(item.route)
            try:
                audio = await loop.run_in_executor(
                    self._tts_executor, self.voice_cloner.synthesize, item.text, item.lang,
                    rcfg.get("voice_reference", ""), rcfg.get("voice_reference_text", ""), speed,
                )
            except Exception:
                logger.exception("%s TTS failed on utterance #%d", self._tag(item.route), item.utterance_id)
                continue
            item.tracker.mark("tts")
            if self.voice_converter is not None and audio.size:
                try:
                    audio = await loop.run_in_executor(self._tts_executor, self.voice_converter.convert, audio)
                except Exception:
                    # Better to be heard in the plain TTS voice than not at all.
                    logger.exception("%s RVC failed on utterance #%d - playing unconverted TTS",
                                     self._tag(item.route), item.utterance_id)
                item.tracker.mark("vc")
            self._play(item.route, item.tracker, audio, item.text, speed)

    # ---- remote.pipeline: one request per utterance ---------------------------
    async def _remote_submit_stage(self) -> None:
        """Send each utterance to the server as soon as the VAD closes it."""
        loop = asyncio.get_running_loop()
        while True:
            utt = await self.utterance_queue.get()
            rcfg = self._route_cfg[utt.route]
            speak = self._speak(utt.route)
            speed = self._speed(utt.route) if speak else 1.0
            future = loop.run_in_executor(self._remote_executor, functools.partial(
                self.remote.process, utt.audio, speak=speak, speed_factor=speed,
                voice_reference=rcfg.get("voice_reference", ""),
                voice_reference_text=rcfg.get("voice_reference_text", ""),
                language=rcfg.get("stt_language"), target_lang=rcfg.get("target_lang"),
            ))
            # Results are consumed in submission order, so playback order holds
            # even if a short phrase comes back before a long one.
            await self._remote_out_queue.put((utt, speak, speed, future))

    async def _remote_play_stage(self) -> None:
        while True:
            utt, speak, speed, future = await self._remote_out_queue.get()
            try:
                res = await future
            except Exception:
                logger.exception("%s remote pipeline failed on utterance #%d", self._tag(utt.route), utt.utterance_id)
                continue
            # Stamp the stages backwards from the response with the server's
            # timings: network and waiting for the server land in the STT column.
            t = time.perf_counter()
            if res.vc_ms is not None:
                utt.tracker.mark_at("vc", t)
                t -= res.vc_ms / 1000
            utt.tracker.mark_at("tts", t)
            t -= res.tts_ms / 1000
            utt.tracker.mark_at("llm", t)
            utt.tracker.mark_at("stt", t - res.llm_ms / 1000)

            if not res.text.strip():
                continue
            if res.dropped:
                logger.info("%s dropped STT(%s) %r: %s", self._tag(utt.route), res.lang, res.text, res.dropped)
                continue
            logger.info("%s STT(%s): %s", self._tag(utt.route), res.lang, res.text)
            if not res.translation.strip():
                continue
            logger.info("%s LLM(%s): %s", self._tag(utt.route), res.tgt_lang, res.translation)
            if not speak:
                logger.info(utt.tracker.report(extra=f'"{res.translation}"', bg=self._bg[utt.route]))
            elif res.audio.size:
                self._play(utt.route, utt.tracker, res.audio, res.translation, speed)

    # ---- run --------------------------------------------------------------
    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        self.build_audio(loop)
        self.load_models()
        self.start_audio()

        stages = [self._vad_stage(route["name"]) for route in self.routes]
        if self.remote is not None:
            stages += [self._remote_submit_stage(), self._remote_play_stage()]
        else:
            stages += [self._stt_stage(), self._translate_stage(), self._tts_stage()]
        self._tasks = [asyncio.create_task(stage) for stage in stages]

        logger.info("Pipeline running. Active routes: %s", ", ".join(r["name"] for r in self.routes))
        await asyncio.gather(*self._tasks)

    async def shutdown(self) -> None:
        logger.info("Shutting down...")
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self.stop_audio()
        if self.voice_converter is not None:
            self.voice_converter.close()
        for executor in self._executors:
            executor.shutdown(wait=False)


async def amain() -> None:
    cfg = load_config("config.yaml")
    setup_logging(cfg.pipeline.log_level)
    pipeline = Pipeline(cfg)

    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop_event.set)

    run_task = asyncio.create_task(pipeline.run())
    await stop_event.wait()
    run_task.cancel()
    await pipeline.shutdown()


if __name__ == "__main__":
    try:
        asyncio.run(amain())
    except KeyboardInterrupt:
        pass
