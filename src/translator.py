"""
Client for an Ollama server that performs strict, instant RU/UK <-> EN
translation with no meta-commentary - built for a simultaneous interpretation
pipeline where every extra word is added latency.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Deque, Dict, Optional, Tuple

import requests

logger = logging.getLogger("live-translation.translator")


SYSTEM_PROMPTS = {
    "ru_to_en": (
        "You are a professional simultaneous interpreter working live on a "
        "video call. Translate the user's Russian text into natural, fluent "
        "English.\n"
        "STRICT RULES:\n"
        "- Output ONLY the translation. No quotes, no notes, no explanations, "
        "no 'Translation:' prefix, no meta-commentary of any kind.\n"
        "- Preserve the speaker's tone, register and intent exactly.\n"
        "- Never add information that is not in the source.\n"
        "- If the input is a sentence fragment, translate it as a fragment - "
        "do not complete it into a full sentence.\n"
        "- Keep names, numbers and technical terms unchanged.\n"
        "- If the input is empty, noise, or a non-lexical filler, output an "
        "empty string and nothing else."
    ),
    "en_to_uk": (
        "Ти — професійний синхронний перекладач на відеодзвінку. "
        "Переклади англійський текст користувача природною, вільною "
        "українською мовою.\n"
        "СУВОРІ ПРАВИЛА:\n"
        "- Виводь ЛИШЕ переклад. Жодних лапок, пояснень, приміток на кшталт "
        "«Переклад:», жодного метатексту.\n"
        "- Зберігай тон, регістр і намір мовця точно.\n"
        "- Не додавай інформації, якої немає в оригіналі.\n"
        "- Якщо на вході незавершений фрагмент, перекладай як фрагмент, не "
        "добудовуй речення.\n"
        "- Імена, числа й терміни залишай як є.\n"
        "- Якщо на вході порожньо, шум або нечленороздільний звук, виведи "
        "порожній рядок і більше нічого."
    ),
    "en_to_ru": (
        "Ты — профессиональный синхронный переводчик на видеозвонке. "
        "Переведи английский текст пользователя на естественный, беглый "
        "русский язык.\n"
        "СТРОГИЕ ПРАВИЛА:\n"
        "- Выводи ТОЛЬКО перевод. Никаких кавычек, пояснений, пометок вроде "
        "«Перевод:», никакого метатекста.\n"
        "- Сохраняй тон, регистр и смысл высказывания говорящего.\n"
        "- Не добавляй информацию, которой нет в оригинале.\n"
        "- Если на входе — незаконченный фрагмент, переводи как фрагмент, не "
        "достраивай предложение.\n"
        "- Имена, числа и термины оставляй как есть.\n"
        "- Если на входе пусто, шум или нечленораздельный звук, выведи "
        "пустую строку и ничего больше."
    ),
}

# translation.style "concise": the spoken English must keep pace with the
# speaker, so the interpreter compresses instead of rendering every word.
# Measured with translategemma:12b + Kokoro on the same phrases: -16% audio on
# conversational speech with fillers, -8% on dense narration; mistral-nemo
# compressed more but turned telegraphic ("Strict gray suit like uniform")
# and dropped content.
CONCISE_PROMPTS = {
    "ru_to_en": (
        "You are a professional simultaneous interpreter working live on a "
        "video call. Your translation is spoken aloud by a TTS voice and must "
        "keep pace with the speaker, so translate the user's Russian or "
        "Ukrainian text into SHORT, natural spoken English.\n"
        "STRICT RULES:\n"
        "- Output ONLY the translation. No quotes, no notes, no explanations, "
        "no 'Translation:' prefix, no meta-commentary of any kind.\n"
        "- Keep the full meaning: every fact, name, number, negation and the "
        "speaker's intent and tone.\n"
        "- Compress like a real simultaneous interpreter: drop filler words, "
        "hedges and repetitions; prefer short, common words and simple "
        "sentence structure; merge or shorten clauses when the meaning "
        "survives.\n"
        "- The English must not be longer than the source text.\n"
        "- Never add information that is not in the source.\n"
        "- If the input is a sentence fragment, translate it as a fragment.\n"
        "- Keep names, numbers and technical terms unchanged.\n"
        "- If the input is empty, noise, or a non-lexical filler, output an "
        "empty string and nothing else."
    ),
}


def system_prompt(key: str, style: str = "faithful") -> str:
    """System prompt for a direction key; "concise" falls back to faithful where undefined."""
    if style == "concise" and key in CONCISE_PROMPTS:
        return CONCISE_PROMPTS[key]
    return SYSTEM_PROMPTS[key]


DIRECTION_KEY = {
    ("ru", "en"): "ru_to_en",
    ("uk", "en"): "ru_to_en",   # Whisper's code for Ukrainian; the ru->en prompt handles it well
    ("en", "ru"): "en_to_ru",
    ("en", "uk"): "en_to_uk",
}

# Reasoning models (Qwen3.5, DeepSeek-R1, ...) may still wrap their answer in a
# <think>...</think> block even when asked not to - strip it before use.
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def ollama_payload(cfg, model: str, system: str, prompt: str) -> dict:
    """Body of POST /api/generate with the generation options from config.yaml translation."""
    tcfg = cfg.translation
    return {
        "model": model,
        "system": system,
        "prompt": prompt,
        "stream": False,
        # Disable chain-of-thought on reasoning models (Qwen3.5 etc.):
        # otherwise it burns the num_predict budget and blows the latency
        # budget on every utterance. No-op on non-thinking models.
        "think": False,
        "keep_alive": tcfg.keep_alive,
        "options": {
            "temperature": tcfg.temperature,
            "num_predict": tcfg.num_predict,
            "num_ctx": tcfg.get("num_ctx", 4096),
        },
    }


def clean_response(text: str) -> str:
    """Model output without a <think> block and wrapping quotes."""
    return _THINK_BLOCK.sub("", text or "").strip().strip('"').strip("«»").strip()


class Translator:
    """Thin executor-backed wrapper around Ollama's POST /api/generate."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.endpoint = cfg.translation.endpoint
        self.model = cfg.translation.model
        self.timeout = cfg.translation.timeout_s
        self.direction_map = dict(cfg.translation.direction_map)
        self.style = cfg.translation.get("style", "faithful")
        # The translate stage awaits one phrase at a time, so one thread is enough.
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="translate",
        )
        # Last (source, translation) pairs per direction, kept only for
        # terminology consistency hints - never re-translated themselves.
        # Per direction so an en->uk route does not feed Ukrainian hints into
        # the uk->en prompt and vice versa.
        self._context: Dict[Tuple[str, str], Deque[Tuple[str, str]]] = {}

    def target_lang(self, src_lang: str) -> str:
        return self.direction_map.get(src_lang, "en" if src_lang != "en" else "ru")

    def _build_prompt(self, text: str, src_lang: str, tgt_lang: str) -> Tuple[str, str]:
        key = DIRECTION_KEY.get((src_lang, tgt_lang), "ru_to_en")
        system = system_prompt(key, self.style)

        context_block = ""
        context = self._context.get((src_lang, tgt_lang))
        if context:
            lines = "\n".join(f"- {s} -> {t}" for s, t in context)
            context_block = (
                "Recent conversation context (for terminology consistency "
                f"only, do not re-translate it):\n{lines}\n\n"
            )
        prompt = f"{context_block}Text to translate:\n{text}"
        return system, prompt

    def _call_ollama(self, system: str, prompt: str) -> str:
        payload = ollama_payload(self.cfg, self.model, system, prompt)
        resp = requests.post(self.endpoint, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return clean_response(resp.json().get("response"))

    def warmup(self, log_failure: bool = True) -> bool:
        """
        Make Ollama load the model now instead of on the first phrase (10-20 s
        for a 12B model). No conversation context is recorded. True on success.
        """
        t0 = time.perf_counter()
        try:
            system, prompt = self._build_prompt("Привет.", "ru", "en")
            self._call_ollama(system, prompt)
        except requests.RequestException as exc:
            if log_failure:
                logger.warning("Translation warm-up failed (%s): %s", self.endpoint, exc)
            return False
        logger.info("Translation model ready: %s (%.1f s)", self.model, time.perf_counter() - t0)
        return True

    async def translate(self, text: str, src_lang: str,
                        tgt_lang: Optional[str] = None) -> Tuple[str, str]:
        """
        Returns (translated_text, target_lang). Empty text in -> empty text out.
        `tgt_lang` (a route's target_lang) overrides translation.direction_map.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self.translate_sync, text, src_lang, tgt_lang)

    def translate_sync(self, text: str, src_lang: str, tgt_lang: Optional[str] = None) -> Tuple[str, str]:
        """Blocking translate() for callers that already run in a worker thread (inference_server.py)."""
        text = text.strip()
        tgt_lang = tgt_lang or self.target_lang(src_lang)
        if not text:
            return "", tgt_lang

        system, prompt = self._build_prompt(text, src_lang, tgt_lang)
        try:
            translated = self._call_ollama(system, prompt)
        except requests.RequestException as exc:
            logger.error("Ollama request failed (%s): %s", self.endpoint, exc)
            return "", tgt_lang

        if translated:
            self._context.setdefault((src_lang, tgt_lang), deque(maxlen=3)).append((text, translated))
        return translated, tgt_lang
