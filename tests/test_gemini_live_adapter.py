from __future__ import annotations

import asyncio
import importlib.util
import sys
import types as pytypes
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from eot_harness.adapters import validate_streaming_adapter
from eot_harness.gemini_live_adapter import (
    GeminiLiveAdapter,
    GeminiLiveSilence300Adapter,
    parse_audio_offset,
    scored_events,
)

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------- fake google.genai
class _Blob:
    def __init__(self, data, mime_type):
        self.data, self.mime_type = data, mime_type


def _fake_genai_modules(session_factory):
    google = pytypes.ModuleType("google")
    genai = pytypes.ModuleType("google.genai")
    types = pytypes.ModuleType("google.genai.types")
    types.Blob = _Blob
    types.EndSensitivity = pytypes.SimpleNamespace(END_SENSITIVITY_HIGH="H", END_SENSITIVITY_LOW="L")

    class _Connect:
        def __init__(self, model, config):
            self.session = session_factory(model, config)

        async def __aenter__(self):
            return self.session

        async def __aexit__(self, *exc):
            return False

    class Client:
        def __init__(self, api_key, http_options):
            self.api_key = api_key
            self.aio = pytypes.SimpleNamespace(live=pytypes.SimpleNamespace(connect=_Connect))

    genai.Client = Client
    genai.types = types
    google.genai = genai
    return {"google": google, "google.genai": genai, "google.genai.types": types}


class _FakeSession:
    """Declares end of speech once it has received `end_at` seconds of audio, then starts replying."""

    def __init__(self, model, config, *, end_at, sample_rate=16000):
        self.model, self.config = model, config
        self.end_at, self.sample_rate = end_at, sample_rate
        self.received_bytes = 0
        self.mime = None
        self._fired = asyncio.Event()

    async def send_realtime_input(self, audio):
        self.mime = audio.mime_type
        self.received_bytes += len(audio.data)
        if self.received_bytes / 2 / self.sample_rate >= self.end_at:
            self._fired.set()

    async def receive(self):
        await self._fired.wait()
        yield pytypes.SimpleNamespace(
            voice_activity=pytypes.SimpleNamespace(voice_activity_type="VoiceActivityType.ACTIVITY_END",
                                                   audio_offset=timedelta(seconds=self.end_at)),
            server_content=None,
        )
        part = pytypes.SimpleNamespace(inline_data=b"x")
        yield pytypes.SimpleNamespace(
            voice_activity=None,
            server_content=pytypes.SimpleNamespace(model_turn=pytypes.SimpleNamespace(parts=[part]),
                                                   interrupted=False, turn_complete=False),
        )
        await asyncio.sleep(3600)


def _row(duration=1.0, eot_start=0.6):
    return {
        "id": "turn-1",
        "language": "ko",
        "audio": {"array": np.zeros(int(16000 * duration), dtype=np.float32), "sampling_rate": 16000},
        "silence_spans": [
            {"start": 0.2, "end": 0.4, "label": "hold"},
            {"start": eot_start, "end": duration, "label": "eot"},
        ],
    }


# ----------------------------------------------------------------- tests
@pytest.mark.parametrize(
    ("value", "seconds"),
    [(timedelta(seconds=3.4), 3.4), ("3.400s", 3.4), ("3s", 3.0), (2.5, 2.5), (None, None), ("bad", None)],
)
def test_parse_audio_offset(value, seconds):
    got = parse_audio_offset(value)
    assert got == (pytest.approx(seconds) if seconds is not None else None)


def test_scored_events_pick_the_configured_event():
    raw = [
        {"event": "ActivityStart", "stream_time_s": 0.1, "audio_offset_s": 0.0},
        {"event": "ActivityEnd", "stream_time_s": 0.95, "audio_offset_s": 0.8},
        {"event": "ResponseOnset", "stream_time_s": 0.96},
    ]
    assert scored_events(raw, score_event="activity_end") == [{"event": "ActivityEnd", "timestamp": 0.8, "p_eot": 1.0}]
    assert scored_events(raw, score_event="response_onset") == [{"event": "ResponseOnset", "timestamp": 0.96, "p_eot": 1.0}]


def test_adapter_contract_and_ids():
    adapter = GeminiLiveAdapter()
    validate_streaming_adapter(adapter)
    assert adapter.adapter_id == "google/gemini-live/gemini-4-live_vad_default_activity_end"
    assert GeminiLiveSilence300Adapter().silence_duration_ms == 300
    assert "sil300" in GeminiLiveSilence300Adapter().adapter_id
    with pytest.raises(ValueError):
        GeminiLiveAdapter(score_event="other")


def test_predict_turn_with_fake_server(monkeypatch):
    sessions = []

    def factory(model, config):
        s = _FakeSession(model, config, end_at=0.8)
        sessions.append(s)
        return s

    for name, module in _fake_genai_modules(factory).items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    adapter = GeminiLiveAdapter(post_audio_wait_s=0.3, tail_s=0.1, silence_duration_ms=300)
    result = asyncio.run(adapter.predict_turn(_row()))

    session = sessions[0]
    assert session.model == "gemini-4-live"
    assert session.mime == "audio/pcm;rate=16000"
    assert session.config["realtime_input_config"]["automatic_activity_detection"]["silence_duration_ms"] == 300
    assert "한국어" in session.config["system_instruction"]
    # turn audio (1.0 s) plus trailing silence (0.3 s) were streamed
    assert session.received_bytes == pytest.approx(1.3 * 16000 * 2, abs=2 * 640)
    assert [e["event"] for e in result["events"]] == ["ActivityEnd", "ResponseOnset"]
    assert result["audio_sec"] == pytest.approx(1.0)

    rows = {(r["span_index"], round(r["silence_dur"], 3)): r["p_eot"] for r in result["prediction_rows"]}
    assert all(p == 0.0 for (si, _), p in rows.items() if si == 0)  # hold: no event inside
    assert rows[(1, 0.0)] == 0.0 and rows[(1, 0.1)] == 0.0  # eot starts at 0.6, event at 0.8
    assert rows[(1, 0.2)] == 1.0 and rows[(1, 0.4)] == 1.0


def _load_importer():
    spec = importlib.util.spec_from_file_location("import_gemini_live_events", ROOT / "scripts" / "import_gemini_live_events.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_import_converts_old_log_format():
    importer = _load_importer()
    raw = [
        {"t": 0.98, "ev": "va_VoiceActivityType.ACTIVITY_START", "audio_offset": "0.880s"},
        {"t": 3.106, "ev": "va_VoiceActivityType.ACTIVITY_END", "audio_offset": "3s"},
        {"t": 3.108, "ev": "onset"},
        {"t": 6.9, "ev": "generation_complete"},
        {"t": 6.903, "ev": "turn_complete"},
    ]
    events = importer.convert_events(raw)
    assert [e["event"] for e in events] == ["ActivityStart", "ActivityEnd", "ResponseOnset", "TurnComplete"]
    assert events[1]["audio_offset_s"] == pytest.approx(3.0)
    assert scored_events(events, score_event="activity_end")[0]["timestamp"] == pytest.approx(3.0)
