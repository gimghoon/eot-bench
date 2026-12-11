"""Smart Turn v3.2 fine-tuned for Korean (speech_leaderboard v4).

Same model, input and score point (0.2 s into each pause) as SmartTurnAudioAdapter;
only the ONNX weights differ. Training: LLM-written phone scripts seeded by KLUE-WoS,
read with Qwen3-TTS voice cloning (Zeroth-Korean speakers), pauses inserted with
room tone, distilled toward the original Smart Turn. The checkpoint was chosen on
the Korean validation set, so its validation score is optimistic; use the test split.
"""
from __future__ import annotations

from .smart_turn_adapter import SmartTurnAudioAdapter

DEFAULT_KO_MODEL_ID = "gimghoon/smart-turn-ko-v4"
DEFAULT_KO_MODEL_FILENAME = "smart-turn-ko-v4.onnx"


class SmartTurnKoAdapter(SmartTurnAudioAdapter):
    display_name = "Smart Turn KO v4 (fine-tuned)"
    score_point = 0.2

    def __init__(self, *, model_id: str = DEFAULT_KO_MODEL_ID, audio_model_filename: str = DEFAULT_KO_MODEL_FILENAME, **kw) -> None:
        super().__init__(model_id=model_id, audio_model_filename=audio_model_filename, **kw)

    def supports_language(self, lang_code: str) -> bool:
        return lang_code == "ko"


class SmartTurnKoStep690Adapter(SmartTurnKoAdapter):
    """Step 690 of the same run: the checkpoint the pre-registered rule picks (within 10 ms of the best
    validation Lat@5%, the shorter Lat@10% wins). The published default (step 345) took the minimum
    Lat@5% only; both are reported."""

    display_name = "Smart Turn KO v4 step 690 (rule pick)"

    def __init__(self, **kw) -> None:
        super().__init__(audio_model_filename="smart-turn-ko-v4-step690.onnx", **kw)
