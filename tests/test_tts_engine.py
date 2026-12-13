import io
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tts_engine import _try_piper_tts, synthesize_speech


def test_piper_voice_api_returns_wav_bytes():
    class FakeVoice:
        @classmethod
        def load(cls, model_path):
            assert model_path == "local.onnx"
            return cls()

        def synthesize_wav(self, text, wav_file):
            assert text == "Speak this answer."
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(22050)
            wav_file.writeframes(b"\x00\x00")

    piper_module = SimpleNamespace(PiperVoice=FakeVoice)
    with (
        patch("tts_engine._resolve_local_model_path", return_value="local.onnx"),
        patch("tts_engine.importlib.import_module", return_value=piper_module),
    ):
        audio = _try_piper_tts("Speak this answer.")

    with wave.open(io.BytesIO(audio), "rb") as wav:
        assert wav.getframerate() == 22050
        assert wav.getnframes() == 1


def test_synthesize_speech_tries_next_backend_when_first_is_unavailable():
    expected_audio = b"RIFF-audio"
    with (
        patch("tts_engine._try_kokoro_tts", return_value=None),
        patch("tts_engine._try_piper_tts", return_value=expected_audio) as piper,
    ):
        assert synthesize_speech("Speak this answer.") == expected_audio

    piper.assert_called_once_with("Speak this answer.")


def test_synthesize_speech_reports_when_no_backend_is_available():
    with (
        patch("tts_engine._try_kokoro_tts", return_value=None),
        patch("tts_engine._try_piper_tts", return_value=None),
    ):
        with pytest.raises(RuntimeError, match="No offline TTS backend is available"):
            synthesize_speech("Speak this answer.")
