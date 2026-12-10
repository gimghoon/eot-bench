"""Gemini Live (Google) as a streaming end-of-turn system.

Each turn is replayed in real time into a fresh Live session with server voice
activity detection on. After the turn audio, digital silence is streamed for
`post_audio_wait_s` so the server can see the pause after the last word; the
silence carries no information about the turn.

Scored event (default `activity_end`): the server's end-of-speech signal
(`voice_activity` ACTIVITY_END) at its `audio_offset`, i.e. the position in the
input audio where Gemini decided the user stopped. This mirrors the OpenAI
Realtime adapter, which scores `speech_stopped.audio_end_ms`. In our Korean runs
Gemini starts its spoken reply at the same moment it sends this event (median
gap 1 ms), so it is also when the agent takes the floor. `response_onset`
scores the arrival of the first reply audio instead (stream clock, includes the
network round trip).

Events after the audio ends fall outside every silence span and are ignored by
`build_event_prediction_rows`, exactly as for the other streaming adapters.

Needs `pip install google-genai` and GEMINI_API_KEY (or GOOGLE_API_KEY) in
eot_harness/.env or the environment.

    python -m eot_harness predict-streaming --path livekit/eot-bench-data --name ko \
        --adapter eot_harness.gemini_live_adapter:GeminiLiveAdapter --output-dir output --concurrency 3
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import Any

import numpy as np

from .io import DEFAULT_INFERENCE_INTERVAL, decode_audio
from .languages import normalize_language_code, supports_any_benchmark_language
from .streaming_stt import build_event_prediction_rows, resample_audio, resolve_api_key

GEMINI_LIVE_SAMPLE_RATE = 16000
DEFAULT_GEMINI_LIVE_MODEL = "gemini-4-live"
DEFAULT_CHUNK_MS = 40
DEFAULT_CONCURRENCY = 3
DEFAULT_POST_AUDIO_WAIT_S = 5.0
DEFAULT_TAIL_S = 1.5
SCORE_EVENTS = ("activity_end", "response_onset")

SYSTEM_INSTRUCTIONS = {
    "ko": (
        "당신은 한국어 전화 상담원입니다. 고객이 말을 끝냈다고 판단되면 한국어로 짧게 한두 문장으로 답하세요. "
        "고객이 아직 말하는 중이면 끼어들지 말고 기다리세요."
    ),
    "default": (
        "You are a phone support agent. When the caller has finished speaking, reply briefly in one or two "
        "sentences in the caller's language. If the caller is still speaking, do not interrupt; wait."
    ),
}


def parse_audio_offset(value: Any) -> float | None:
    """`voice_activity.audio_offset` as seconds (timedelta, number, or a '3.400s' string)."""
    if value is None:
        return None
    if hasattr(value, "total_seconds"):
        return float(value.total_seconds())
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if text.endswith("s"):
        text = text[:-1]
    try:
        return float(text)
    except ValueError:
        return None


def scored_events(raw_events: list[dict[str, Any]], *, score_event: str) -> list[dict[str, Any]]:
    """Turn raw session events into harness events (`timestamp`, `p_eot` = 1)."""
    out = []
    for event in raw_events:
        if score_event == "activity_end" and event.get("event") == "ActivityEnd":
            ts = event.get("audio_offset_s")
        elif score_event == "response_onset" and event.get("event") == "ResponseOnset":
            ts = event.get("stream_time_s")
        else:
            continue
        if ts is not None:
            out.append({"event": event["event"], "timestamp": float(ts), "p_eot": 1.0})
    return out


class GeminiLiveAdapter:
    """Replay full turns through Gemini Live server VAD and score its end-of-speech events."""

    display_name = "Gemini Live"
    variant = "default"

    def __init__(
        self,
        *,
        model: str = DEFAULT_GEMINI_LIVE_MODEL,
        chunk_ms: int = DEFAULT_CHUNK_MS,
        concurrency: int = DEFAULT_CONCURRENCY,
        post_audio_wait_s: float = DEFAULT_POST_AUDIO_WAIT_S,
        tail_s: float = DEFAULT_TAIL_S,
        silence_duration_ms: int | None = None,
        end_of_speech_sensitivity: str | None = None,
        score_event: str = "activity_end",
        api_version: str = "v1beta",
    ) -> None:
        if not model:
            raise ValueError("model must be a non-empty string")
        if chunk_ms <= 0 or concurrency <= 0:
            raise ValueError("chunk_ms and concurrency must be positive")
        if post_audio_wait_s <= 0:
            raise ValueError("post_audio_wait_s must be positive")
        if score_event not in SCORE_EVENTS:
            raise ValueError(f"score_event must be one of {SCORE_EVENTS}")
        if end_of_speech_sensitivity not in (None, "high", "low"):
            raise ValueError("end_of_speech_sensitivity must be None, 'high' or 'low'")
        self.model = model
        self.chunk_ms = int(chunk_ms)
        self.concurrency = int(concurrency)
        self.post_audio_wait_s = float(post_audio_wait_s)
        self.tail_s = float(tail_s)
        self.silence_duration_ms = silence_duration_ms
        self.end_of_speech_sensitivity = end_of_speech_sensitivity
        self.score_event = score_event
        self.api_version = api_version

    @property
    def adapter_id(self) -> str:
        return f"google/gemini-live/{self.model}_vad_{self.variant}_{self.score_event}"

    def supports_language(self, lang_code: str) -> bool:
        return supports_any_benchmark_language(lang_code)

    def live_config(self, language: str | None) -> dict[str, Any]:
        lang = normalize_language_code(language) if language else "default"
        config: dict[str, Any] = {
            "response_modalities": ["AUDIO"],
            "system_instruction": SYSTEM_INSTRUCTIONS.get(lang, SYSTEM_INSTRUCTIONS["default"]),
            "output_audio_transcription": {},
        }
        detection: dict[str, Any] = {}
        if self.silence_duration_ms is not None:
            detection["silence_duration_ms"] = int(self.silence_duration_ms)
        if self.end_of_speech_sensitivity is not None:
            from google.genai import types

            detection["end_of_speech_sensitivity"] = getattr(
                types.EndSensitivity, f"END_SENSITIVITY_{self.end_of_speech_sensitivity.upper()}",
            )
        if detection:
            config["realtime_input_config"] = {"automatic_activity_detection": detection}
        return config

    async def predict_turn(
        self,
        row: dict[str, Any],
        *,
        inference_interval: float = DEFAULT_INFERENCE_INTERVAL,
    ) -> dict[str, Any]:
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("Gemini Live adapter requires `pip install google-genai`.") from exc
        client = genai.Client(
            api_key=resolve_api_key("GEMINI_API_KEY", "GOOGLE_API_KEY"),
            http_options={"api_version": self.api_version},
        )
        audio, sample_rate = decode_audio(row["audio"])
        audio = resample_audio(audio, sample_rate, GEMINI_LIVE_SAMPLE_RATE)
        audio_sec = float(len(audio) / GEMINI_LIVE_SAMPLE_RATE)
        raw_events = await self._replay(client, audio, language=row.get("language"))
        events = scored_events(raw_events, score_event=self.score_event)
        return {
            "id": row["id"],
            "audio_sec": audio_sec,
            "events": raw_events,
            "prediction_rows": build_event_prediction_rows(row, events, inference_interval=inference_interval),
        }

    async def _replay(self, client, audio: np.ndarray, *, language: str | None) -> list[dict[str, Any]]:
        from google.genai import types

        pad = np.zeros(int(round(self.post_audio_wait_s * GEMINI_LIVE_SAMPLE_RATE)), dtype=np.float32)
        pcm = (np.clip(np.concatenate([np.asarray(audio, np.float32), pad]), -1, 1) * 32767).astype(np.int16).tobytes()
        step = int(GEMINI_LIVE_SAMPLE_RATE * self.chunk_ms / 1000) * 2
        mime = f"audio/pcm;rate={GEMINI_LIVE_SAMPLE_RATE}"
        events: list[dict[str, Any]] = []
        state = {"speaking": False}
        loop = asyncio.get_running_loop()

        async with client.aio.live.connect(model=self.model, config=self.live_config(language)) as session:
            t0 = loop.time()

            async def sender() -> None:
                for i in range(0, len(pcm), step):
                    # send a chunk once it has been "spoken", as a live microphone would
                    due = t0 + (i // 2 + step // 2) / GEMINI_LIVE_SAMPLE_RATE
                    await asyncio.sleep(max(0.0, due - loop.time()))
                    await session.send_realtime_input(audio=types.Blob(data=pcm[i : i + step], mime_type=mime))

            async def receiver() -> None:
                while True:
                    async for msg in session.receive():
                        now = round(loop.time() - t0, 3)
                        va = getattr(msg, "voice_activity", None)
                        if va is not None:
                            kind = str(getattr(va, "voice_activity_type", ""))
                            name = "ActivityEnd" if "END" in kind else "ActivityStart" if "START" in kind else kind
                            events.append(
                                {"event": name, "stream_time_s": now,
                                 "audio_offset_s": parse_audio_offset(getattr(va, "audio_offset", None))},
                            )
                        sc = msg.server_content
                        if sc is None:
                            continue
                        if sc.model_turn and any(p.inline_data for p in sc.model_turn.parts or []):
                            if not state["speaking"]:
                                state["speaking"] = True
                                events.append({"event": "ResponseOnset", "stream_time_s": now})
                        if sc.interrupted or sc.turn_complete:
                            state["speaking"] = False
                            events.append({"event": "Interrupted" if sc.interrupted else "TurnComplete",
                                           "stream_time_s": now})

            recv = asyncio.create_task(receiver())
            try:
                await sender()
                await asyncio.sleep(self.tail_s)
            finally:
                if not recv.done():
                    recv.cancel()
                # a receiver that already failed (quota, disconnect) re-raises here,
                # so the turn is retried or skipped instead of scored as "no response"
                with suppress(asyncio.CancelledError):
                    await recv
        return events


class GeminiLiveSilence300Adapter(GeminiLiveAdapter):
    """Server VAD silence_duration_ms = 300."""

    display_name = "Gemini Live (silence 300ms)"
    variant = "sil300"

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("silence_duration_ms", 300)
        super().__init__(**kwargs)


class GeminiLiveSilence500Adapter(GeminiLiveAdapter):
    """Server VAD silence_duration_ms = 500."""

    display_name = "Gemini Live (silence 500ms)"
    variant = "sil500"

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("silence_duration_ms", 500)
        super().__init__(**kwargs)
