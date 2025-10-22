import math
import os
import queue
import tempfile
from collections import deque
from typing import Deque, Iterable, Optional, Tuple

import av
import numpy as np
import soundfile as sf
import streamlit as st
from scipy.signal import resample_poly
from streamlit_webrtc import (
    AudioProcessorBase,
    RTCConfiguration,
    WebRtcMode,
    webrtc_streamer,
)

from interview_agent import ask_question, init_interview, update_conversation
from audio_utils import speak_text, transcribe_audio
from resume_parser import extract_text

st.set_page_config(page_title="AI Voice Interviewer v0.3")

RTC_CONFIG = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})
FRAME_SIZE = 960  # ~20ms at 48kHz
ENERGY_THRESHOLD = 0.005
SILENCE_FRAMES = 30
MIN_BUFFERS = 20
DEFAULT_SAMPLE_RATE = 48000


def _init_state():
    if "started" not in st.session_state:
        st.session_state.started = False
    if "conversation" not in st.session_state:
        st.session_state.conversation = []
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "audio_clip_queue" not in st.session_state:
        st.session_state.audio_clip_queue = queue.Queue()
    if "audio_send_queue" not in st.session_state:
        st.session_state.audio_send_queue = queue.Queue()
    if "stream_sample_rate" not in st.session_state:
        st.session_state.stream_sample_rate = DEFAULT_SAMPLE_RATE


def _resample_audio(data: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return data
    gcd = math.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    return resample_poly(data, up, down)


def _chunk_audio(data: np.ndarray, frame_size: int) -> Iterable[np.ndarray]:
    total = len(data)
    for start in range(0, total, frame_size):
        chunk = data[start : start + frame_size]
        if len(chunk) < frame_size:
            chunk = np.pad(chunk, (0, frame_size - len(chunk)))
        yield chunk


def enqueue_audio_for_playback(wav_path: str):
    if not wav_path or not os.path.exists(wav_path):
        return

    try:
        data, sr = sf.read(wav_path, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)

        target_sr = st.session_state.get("stream_sample_rate", DEFAULT_SAMPLE_RATE)
        if target_sr <= 0:
            target_sr = DEFAULT_SAMPLE_RATE

        data = _resample_audio(data, sr, target_sr)

        for chunk in _chunk_audio(data, FRAME_SIZE):
            st.session_state.audio_send_queue.put((chunk, target_sr))
    finally:
        if os.path.exists(wav_path):
            os.unlink(wav_path)


class VoiceBridge(AudioProcessorBase):
    def __init__(self, clip_queue: "queue.Queue[str]", send_queue: "queue.Queue[Tuple[np.ndarray, int]]"):
        self.clip_queue = clip_queue
        self.send_queue = send_queue
        self.sample_rate = DEFAULT_SAMPLE_RATE
        self.buffer: Deque[np.ndarray] = deque()
        self.silence_frames = 0

    def recv_audio(self, frame: av.AudioFrame) -> av.AudioFrame:
        if frame.sample_rate:
            self.sample_rate = frame.sample_rate

        frame_nd = frame.to_ndarray()
        if frame_nd.ndim > 1:
            frame_nd = frame_nd.mean(axis=0)

        if frame_nd.dtype == np.int16:
            audio = frame_nd.astype(np.float32) / 32768.0
        elif frame_nd.dtype == np.int32:
            audio = frame_nd.astype(np.float32) / 2147483648.0
        else:
            audio = frame_nd.astype(np.float32)

        energy = np.sqrt(np.mean(np.square(audio)))

        if energy > ENERGY_THRESHOLD:
            self.buffer.append(audio.copy())
            self.silence_frames = 0
        else:
            self.silence_frames += 1
            if self.silence_frames >= SILENCE_FRAMES and len(self.buffer) >= MIN_BUFFERS:
                clip = np.concatenate(self.buffer)
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
                tmp.close()
                sf.write(tmp.name, clip, self.sample_rate)
                self.clip_queue.put(tmp.name)
                self.buffer.clear()

        try:
            chunk, chunk_sr = self.send_queue.get_nowait()
        except queue.Empty:
            chunk = np.zeros(FRAME_SIZE, dtype=np.float32)
            chunk_sr = self.sample_rate

        if chunk_sr != self.sample_rate and len(chunk) > 0:
            chunk = _resample_audio(chunk, chunk_sr, self.sample_rate)

        if len(chunk) != FRAME_SIZE:
            if len(chunk) > FRAME_SIZE:
                chunk = chunk[:FRAME_SIZE]
            else:
                chunk = np.pad(chunk, (0, FRAME_SIZE - len(chunk)))

        out_frame = av.AudioFrame.from_ndarray(chunk[np.newaxis, :], format="flt")
        out_frame.sample_rate = self.sample_rate
        return out_frame


def _display_conversation():
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])


def _process_transcripts():
    updated = False
    while not st.session_state.audio_clip_queue.empty():
        clip_path = st.session_state.audio_clip_queue.get()
        transcript = transcribe_audio(clip_path)
        if os.path.exists(clip_path):
            os.unlink(clip_path)

        if not transcript:
            continue

        st.session_state.messages.append({"role": "user", "content": transcript})
        st.session_state.conversation = update_conversation(st.session_state.conversation, transcript)

        next_question = ask_question(st.session_state.conversation)
        st.session_state.conversation.append({"role": "assistant", "content": next_question})
        st.session_state.messages.append({"role": "assistant", "content": next_question})

        audio_path = speak_text(next_question)
        if audio_path:
            enqueue_audio_for_playback(audio_path)
        updated = True
    return updated


def _start_interview(resume_file, job_role: str, job_desc: str):
    resume_text = extract_text(resume_file)
    st.session_state.conversation = init_interview(resume_text, job_role, job_desc)
    st.session_state.messages = [{"role": "assistant", "content": st.session_state.conversation[-1]["content"]}]
    st.session_state.started = True

    st.session_state.audio_clip_queue = queue.Queue()
    st.session_state.audio_send_queue = queue.Queue()

    initial_question = st.session_state.conversation[-1]["content"]
    audio_path = speak_text(initial_question)
    if audio_path:
        enqueue_audio_for_playback(audio_path)


def main():
    _init_state()

    st.title("AI Voice Interviewer v0.3 -- Live Call Mode")
    st.markdown(
        "Connect your microphone, upload a resume, and speak naturally -- the interviewer listens and responds in real time."
    )

    resume = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
    job_role = st.text_input("Job Role", "Data Scientist")
    job_desc = st.text_area("Job Description", "Enter a short job description here...")

    col1, col2 = st.columns(2)
    with col1:
        if resume and st.button("Start Call", disabled=st.session_state.started):
            _start_interview(resume, job_role, job_desc)
    with col2:
        if st.session_state.started and st.button("End Call"):
            st.session_state.started = False
            st.session_state.messages = []
            st.session_state.conversation = []
            st.session_state.audio_clip_queue = queue.Queue()
            st.session_state.audio_send_queue = queue.Queue()

    clip_queue = st.session_state.audio_clip_queue
    send_queue = st.session_state.audio_send_queue

    if st.session_state.started:
        st.info("Allow microphone access to begin the live interview.")

        webrtc_ctx = webrtc_streamer(
            key="voice-interview",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIG,
            media_stream_constraints={"audio": True, "video": False},
            async_processing=True,
            audio_processor_factory=lambda: VoiceBridge(clip_queue, send_queue),
        )

        if webrtc_ctx.audio_processor:
            st.session_state.stream_sample_rate = webrtc_ctx.audio_processor.sample_rate or DEFAULT_SAMPLE_RATE

        if _process_transcripts():
            st.rerun()

    _display_conversation()


if __name__ == "__main__":
    main()
