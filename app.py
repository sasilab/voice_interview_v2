import streamlit as st
from resume_parser import extract_text
from interview_agent import init_interview, ask_question, update_conversation
from audio_utils import speak_text, record_and_transcribe

st.set_page_config(page_title="AI Voice Interviewer v0.2", page_icon="🎙️")
st.title("🎙️ AI Voice Interviewer v0.2 — With Memory & Follow-ups")
st.markdown("Upload your resume, enter a role, and talk to your AI interviewer in voice.")

# --- Upload section ---
resume = st.file_uploader("📄 Upload Resume (PDF)", type=["pdf"])
job_role = st.text_input("💼 Job Role", "Data Scientist")
job_desc = st.text_area("📝 Job Description", "Enter a short job description here...")

# --- Start Interview Button ---
if resume and st.button("🚀 Start Interview"):
    resume_text = extract_text(resume)
    st.session_state.conversation = init_interview(resume_text, job_role, job_desc)
    st.session_state.started = True

# --- Conversation Loop ---
if st.session_state.get("started", False):
    # Display latest AI question
    current_ai = st.session_state.conversation[-1]["content"]
    st.markdown(f"**AI:** {current_ai}")

    # Play question via TTS
    audio_file = speak_text(current_ai)
    if audio_file:
        st.audio(audio_file, format="audio/mp3")

    # Record + Transcribe user answer
    st.write("🎤 Speak your answer below:")
    user_answer = record_and_transcribe()

    if user_answer:
        st.markdown(f"**You:** {user_answer}")

        # Update conversation memory
        st.session_state.conversation = update_conversation(st.session_state.conversation, user_answer)

        # Generate next question
        next_q = ask_question(st.session_state.conversation)
        st.session_state.conversation.append({"role": "assistant", "content": next_q})

        st.success("Next question ready! Click below to continue.")

if st.session_state.get("started") and st.button("➡️ Next Question"):
    st.rerun()
