import os
import tempfile
from typing import Callable, Dict, Optional

import requests
import streamlit as st
from dotenv import load_dotenv
from gtts import gTTS
from pydub import AudioSegment

load_dotenv()

DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID")
TTS_PROVIDER = os.getenv("TTS_PROVIDER", "gtts").lower()
COQUI_TTS_MODEL = os.getenv("COQUI_TTS_MODEL", "tts_models/en/vctk/vits")
COQUI_TTS_VOICE = os.getenv("COQUI_TTS_VOICE")

try:  # Optional dependency
    from TTS.api import TTS as CoquiTTS
except ImportError:  # pragma: no cover - optional dependency
    CoquiTTS = None

try:  # Optional dependency for offline fallback
    import pyttsx3
except ImportError:  # pragma: no cover - optional dependency
    pyttsx3 = None

_coqui_engine: Optional["CoquiTTS"] = None
_coqui_model_name: Optional[str] = None
_pyttsx3_engine: Optional["pyttsx3.Engine"] = None


def speak_text(text: str) -> Optional[str]:
    """Convert text to speech using the configured provider."""
    providers: Dict[str, Callable[[str], Optional[str]]] = {
        "elevenlabs": _speak_with_elevenlabs,
        "gtts": _speak_with_gtts,
        "coqui": _speak_with_coqui,
        "pyttsx3": _speak_with_pyttsx3,
    }

    requested = [TTS_PROVIDER] if TTS_PROVIDER in providers else []
    fallback_order = requested + [p for p in ["pyttsx3", "gtts", "elevenlabs", "coqui"] if p not in requested]

    for provider_key in fallback_order:
        audio_path = providers[provider_key](text)
        if audio_path:
            return audio_path

    st.error("Text-to-speech failed for all configured providers.")
    return None


def _speak_with_gtts(text: str) -> Optional[str]:
    """Use Google Text-to-Speech (gTTS) to render audio."""
    tmp_mp3 = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tmp_mp3.close()
    try:
        gTTS(text=text, lang="en").save(tmp_mp3.name)
        if not os.path.exists(tmp_mp3.name) or os.path.getsize(tmp_mp3.name) == 0:
            raise RuntimeError("gTTS did not produce output (possibly due to lack of network access).")
        return _convert_to_wav(tmp_mp3.name)
    except Exception as exc:  # pragma: no cover - network issues
        st.warning(f"gTTS failed: {exc}")
        if os.path.exists(tmp_mp3.name):
            os.unlink(tmp_mp3.name)
        return None


def _speak_with_elevenlabs(text: str) -> Optional[str]:
    """Use ElevenLabs API when credentials are provided."""
    if not ELEVENLABS_API_KEY or not ELEVENLABS_VOICE_ID:
        return None

    url = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}"
    headers = {"xi-api-key": ELEVENLABS_API_KEY, "accept": "audio/mpeg"}
    data = {"text": text, "model_id": "eleven_multilingual_v2"}

    response = requests.post(url, headers=headers, json=data)
    if response.status_code == 200:
        tmp_mp3 = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        tmp_mp3.write(response.content)
        tmp_mp3.close()
        return _convert_to_wav(tmp_mp3.name)

    st.warning("ElevenLabs TTS failed: " + response.text)
    return None


def _speak_with_coqui(text: str) -> Optional[str]:
    """Use the local Coqui TTS engine if available."""
    global _coqui_engine, _coqui_model_name

    if CoquiTTS is None:
        st.warning("Coqui TTS is selected but the 'TTS' package is not installed.")
        return None

    try:
        if _coqui_engine is None or _coqui_model_name != COQUI_TTS_MODEL:
            _coqui_engine = CoquiTTS(model_name=COQUI_TTS_MODEL)
            _coqui_model_name = COQUI_TTS_MODEL

        tmp_wav = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        tmp_wav.close()

        tts_kwargs = {"text": text, "file_path": tmp_wav.name}
        if COQUI_TTS_VOICE:
            tts_kwargs["speaker"] = COQUI_TTS_VOICE

        _coqui_engine.tts_to_file(**tts_kwargs)
        return tmp_wav.name
    except Exception as exc:  # pragma: no cover - model loading or runtime failure
        st.warning(f"Coqui TTS failed: {exc}")
        return None


def _speak_with_pyttsx3(text: str) -> Optional[str]:
    """Use the offline pyttsx3 engine when available."""
    global _pyttsx3_engine

    if pyttsx3 is None:
        return None

    try:
        if _pyttsx3_engine is None:
            _pyttsx3_engine = pyttsx3.init()

        tmp_wav = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        tmp_wav.close()

        _pyttsx3_engine.save_to_file(text, tmp_wav.name)
        _pyttsx3_engine.runAndWait()
        return tmp_wav.name
    except Exception as exc:  # pragma: no cover - platform specific issues
        st.warning(f"pyttsx3 failed: {exc}")
        if os.path.exists(tmp_wav.name):
            os.unlink(tmp_wav.name)
        return None


def _convert_to_wav(source_path: str, target_sample_rate: int = 16000) -> Optional[str]:
    """Convert an audio file to mono WAV for consistent playback."""
    try:
        audio = AudioSegment.from_file(source_path)
        audio = audio.set_channels(1).set_frame_rate(target_sample_rate)

        tmp_wav = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        audio.export(tmp_wav.name, format="wav")

        os.unlink(source_path)
        return tmp_wav.name
    except Exception as exc:
        st.error(f"Failed to convert audio to WAV: {exc}")
        return None


def transcribe_audio(file_path: str) -> str:
    """Transcribe candidate's voice answer using Deepgram."""
    if not DEEPGRAM_API_KEY:
        st.error("Deepgram API key is missing.")
        return ""

    url = "https://api.deepgram.com/v1/listen"
    headers = {
        "Authorization": f"Token {DEEPGRAM_API_KEY}",
        "Content-Type": "audio/wav",
    }
    params = {"smart_format": "true"}

    with open(file_path, "rb") as audio_file:
        response = requests.post(url, headers=headers, params=params, data=audio_file.read())

    if response.status_code != 200:
        st.error(f"Transcription failed: {response.text}")
        return ""

    data = response.json()
    return data["results"]["channels"][0]["alternatives"][0]["transcript"]
