import os
import requests
import tempfile
import streamlit as st
from dotenv import load_dotenv
from gtts import gTTS

load_dotenv()
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID")
TTS_PROVIDER = os.getenv("TTS_PROVIDER", "gtts").lower()


def speak_text(text):
    """Convert text to speech using the configured provider."""
    providers = []
    if TTS_PROVIDER == "elevenlabs":
        providers = [_speak_with_elevenlabs, _speak_with_gtts]
    else:
        providers = [_speak_with_gtts, _speak_with_elevenlabs]

    for provider in providers:
        audio_path = provider(text)
        if audio_path:
            return audio_path

    st.error("Text-to-speech failed for all configured providers.")
    return None


def _speak_with_gtts(text):
    """Use Google Text-to-Speech (gTTS) to render audio."""
    try:
        tts = gTTS(text=text, lang="en")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
            tts.save(tmp.name)
            return tmp.name
    except Exception as exc:  # pragma: no cover - network issues
        st.warning(f"gTTS failed: {exc}")
        return None


def _speak_with_elevenlabs(text):
    """Use ElevenLabs API when credentials are provided."""
    if not ELEVENLABS_API_KEY or not ELEVENLABS_VOICE_ID:
        return None

    url = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}"
    headers = {"xi-api-key": ELEVENLABS_API_KEY, "accept": "audio/mpeg"}
    data = {"text": text, "model_id": "eleven_multilingual_v2"}

    response = requests.post(url, headers=headers, json=data)
    if response.status_code == 200:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as f:
            f.write(response.content)
            return f.name

    st.warning("ElevenLabs TTS failed: " + response.text)
    return None


def transcribe_audio(file_path):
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


def record_and_transcribe():
    """Use Streamlit mic input and transcribe using Deepgram."""
    audio_bytes = st.audio_input("🎙️ Speak your answer here")
    if audio_bytes:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
            f.write(audio_bytes.getbuffer())
            text = transcribe_audio(f.name)
            return text
    return ""
