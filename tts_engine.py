"""Offline text-to-speech wrapper for local ONNX-backed engines.

This module keeps synthesis completely local by preferring a locally installed
ONNX-based engine such as `kokoro-onnx` or `piper-tts`. It does not call any
remote API.

Expected offline setup:
  - Install one of the supported packages locally
  - Download or point to a local model bundle on disk
  - Set environment variables such as:
      TTS_MODEL_PATH=/path/to/model.onnx
      TTS_VOICE_PATH=/path/to/voice.json
      TTS_MODEL_DIR=/path/to/local/model/folder

The public API is intentionally simple:
    audio_bytes = synthesize_speech(text)
"""

from __future__ import annotations

import io
import importlib
import json
import os
import re
import wave
from pathlib import Path
from typing import Any

import numpy as np


def clean_text_for_tts(text: str) -> str:
    """Normalise a document string into speech-friendly prose.

    Removes Markdown formatting, bullet characters, code blocks, and citation
    references that are usually not spoken naturally.
    """
    if text is None:
        return ""

    value = str(text)

    # Remove fenced code blocks and inline code.
    value = re.sub(r"```.*?```", " ", value, flags=re.DOTALL)
    value = re.sub(r"`[^`\n]+`", " ", value)

    # Remove Markdown headings, blockquotes, and emphasis.
    value = re.sub(r"^\s{0,3}#{1,6}\s*", "", value, flags=re.MULTILINE)
    value = re.sub(r"^\s{0,3}>\s*", "", value, flags=re.MULTILINE)
    value = re.sub(r"\*\*|__|~~|\*|_|\[\]|\*\s*", " ", value)

    # Remove link markdown but keep visible text.
    value = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", value)
    value = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", value)

    # Remove reference/citation brackets like [1], [2], [^note].
    value = re.sub(r"\[[^\]]*\]", " ", value)
    value = re.sub(r"\[\^[^\]]+\]", " ", value)

    # Remove bullets and list markers.
    value = re.sub(r"(^|\n)\s*[-*•▪‣–—]\s*", "\n", value)
    value = re.sub(r"(^|\n)\s*\d+[\.)]\s*", "\n", value)

    # Remove HTML tags, tables, and stray punctuation.
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"\|", " ", value)
    value = re.sub(r"\\n+", "\n", value)

    # Collapse whitespace and trim.
    value = re.sub(r"\s+", " ", value)
    value = value.replace("\n ", "\n").strip()
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def _empty_wav_bytes(sample_rate: int = 22050) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * 2)
    return buffer.getvalue()


def _pcm_to_wav_bytes(samples: np.ndarray, sample_rate: int = 22050) -> bytes:
    arr = np.asarray(samples)
    if arr.ndim > 1:
        arr = arr[:, 0]

    if arr.size == 0:
        return _empty_wav_bytes(sample_rate)

    if np.issubdtype(arr.dtype, np.floating):
        peak = float(np.max(np.abs(arr))) if np.max(np.abs(arr)) > 0 else 1.0
        pcm = np.int16(np.clip(arr / peak, -1.0, 1.0) * 32767)
    else:
        pcm = np.asarray(arr, dtype=np.int16)

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    return buffer.getvalue()


def _as_wav_bytes(payload: Any, sample_rate: int = 22050) -> bytes:
    if payload is None:
        return _empty_wav_bytes(sample_rate)

    if isinstance(payload, (bytes, bytearray)):
        data = bytes(payload)
        if data.startswith(b"RIFF"):
            return data
        try:
            arr = np.frombuffer(data, dtype=np.float32)
            return _pcm_to_wav_bytes(arr, sample_rate)
        except Exception:
            return data

    if isinstance(payload, tuple) and len(payload) == 2:
        audio, sr = payload
        if isinstance(sr, int):
            return _as_wav_bytes(audio, sr)

    if isinstance(payload, dict):
        for key in ("audio", "wav", "audio_bytes", "samples"):
            if key in payload:
                return _as_wav_bytes(payload[key], sample_rate)
        if "sample_rate" in payload and "data" in payload:
            return _as_wav_bytes(payload["data"], int(payload["sample_rate"]))

    if hasattr(payload, "tobytes"):
        return _pcm_to_wav_bytes(np.asarray(payload), sample_rate)

    if isinstance(payload, (list, tuple)):
        return _pcm_to_wav_bytes(np.asarray(payload, dtype=np.float32), sample_rate)

    raise TypeError(f"Unsupported TTS payload type: {type(payload)!r}")


def _find_local_model_dir() -> str | None:
    env_candidates = [
        os.getenv("TTS_MODEL_DIR"),
        os.getenv("PIPER_MODEL_DIR"),
        os.getenv("KOKORO_MODEL_DIR"),
    ]
    for candidate in env_candidates:
        if candidate and os.path.isdir(candidate):
            return candidate

    for candidate in [
        Path.cwd() / "models" / "tts",
        Path.cwd() / "models" / "piper",
        Path.cwd() / "models" / "kokoro",
        Path.cwd() / "models",
    ]:
        if candidate.exists() and candidate.is_dir():
            return str(candidate)
    return None


def _resolve_local_model_path() -> str | None:
    env_candidates = [
        os.getenv("TTS_MODEL_PATH"),
        os.getenv("PIPER_MODEL_PATH"),
        os.getenv("KOKORO_MODEL_PATH"),
    ]
    for candidate in env_candidates:
        if candidate and os.path.exists(candidate):
            return candidate

    model_dir = _find_local_model_dir()
    if not model_dir:
        return None

    matches = sorted(Path(model_dir).glob("**/*.*"))
    for path in matches:
        if path.suffix.lower() in {".onnx", ".bin", ".model"}:
            return str(path)
    return None


def _try_kokoro_tts(text: str) -> bytes | None:
    """Attempt to use kokoro-onnx if it is installed locally."""
    try:
        module = importlib.import_module("kokoro_onnx")
    except ImportError:
        return None

    model_path = os.getenv("KOKORO_MODEL_PATH") or _resolve_local_model_path()
    if not model_path:
        raise RuntimeError(
            "kokoro-onnx is installed but no local ONNX model was configured. "
            "Set KOKORO_MODEL_PATH or TTS_MODEL_PATH to a valid model file."
        )

    for factory_name in ["KokoroTTS", "KokoroONNX", "Kokoro", "VoiceEngine"]:
        factory = getattr(module, factory_name, None)
        if callable(factory):
            engine = factory(model_path=model_path) if "model_path" in factory.__code__.co_varnames else factory(model_path)
            output = engine(text) if callable(engine) else engine.synthesize(text)
            return _as_wav_bytes(output)

    if hasattr(module, "synthesize") and callable(module.synthesize):
        output = module.synthesize(text, model_path=model_path)
        return _as_wav_bytes(output)

    raise RuntimeError("kokoro-onnx is installed, but the local API shape was not recognized.")


def _try_piper_tts(text: str) -> bytes | None:
    """Attempt to use piper-tts if it is installed locally."""
    try:
        module = importlib.import_module("piper")
    except ImportError:
        return None

    model_path = os.getenv("PIPER_MODEL_PATH") or _resolve_local_model_path()
    if not model_path:
        raise RuntimeError(
            "piper-tts is installed but no local ONNX model was configured. "
            "Set PIPER_MODEL_PATH or TTS_MODEL_PATH to a valid model file."
        )

    voice_class = getattr(module, "PiperVoice", None)
    if voice_class is not None and callable(getattr(voice_class, "load", None)):
        voice = voice_class.load(model_path)
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            voice.synthesize_wav(text, wav_file)
        return buffer.getvalue()

    for factory_name in ["PiperTTS", "Piper", "TTS", "VoiceEngine"]:
        factory = getattr(module, factory_name, None)
        if callable(factory):
            try:
                engine = factory(model_path=model_path)
            except TypeError:
                engine = factory(model_path)
            if hasattr(engine, "synthesize"):
                output = engine.synthesize(text)
                return _as_wav_bytes(output)
            if callable(engine):
                output = engine(text)
                return _as_wav_bytes(output)

    if hasattr(module, "synthesize") and callable(module.synthesize):
        output = module.synthesize(text, model_path=model_path)
        return _as_wav_bytes(output)

    raise RuntimeError("piper-tts is installed, but the local API shape was not recognized.")


def synthesize_speech(text: str) -> bytes:
    """Convert text into WAV audio bytes using a fully local ONNX-backed TTS engine.

    The function first removes Markdown and citation artifacts that are usually
    awkward when spoken aloud, then tries the installed offline engine in order:
      1. `kokoro-onnx`
      2. `piper-tts`

    Returns:
        WAV-formatted audio as raw bytes.

    Raises:
        ValueError: if the input text is empty after cleaning.
        RuntimeError: if no supported offline engine is installed or configured.
    """
    if text is None:
        raise ValueError("Text input cannot be None.")

    clean_text = clean_text_for_tts(text)
    if not clean_text:
        raise ValueError("Text input is empty after cleaning for speech synthesis.")

    backend_errors = []
    for backend in (_try_kokoro_tts, _try_piper_tts):
        try:
            audio_bytes = backend(clean_text)
        except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
            backend_errors.append(f"{backend.__name__}: {exc}")
            continue
        if audio_bytes is not None:
            return audio_bytes

    if backend_errors:
        raise RuntimeError(
            "All available offline TTS backends failed: "
            + "; ".join(backend_errors)
        )

    raise RuntimeError(
        "No offline TTS backend is available. Install one of the supported local "
        "packages such as `kokoro-onnx` or `piper-tts`, then point the model path "
        "to a local ONNX model file via TTS_MODEL_PATH / KOKORO_MODEL_PATH / PIPER_MODEL_PATH."
    )


if __name__ == "__main__":
    sample = """
    # Demo heading
    - This is a test of the offline speech engine.
    - It should ignore Markdown and citations like [1] and [^note].
    - Inline code like `print("hi")` should be stripped out before synthesis.

    The final text should be spoken as plain prose.
    """

    try:
        wav_bytes = synthesize_speech(sample)
        print(f"Generated WAV bytes: {len(wav_bytes)}")
        print(wav_bytes[:16])
    except Exception as exc:  # pragma: no cover - demo only
        print(f"TTS setup error: {exc}")
