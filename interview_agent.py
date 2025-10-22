import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def init_interview(resume_text, job_role, job_desc):
    """Initialize conversation with resume and job info."""
    truncated_resume = resume_text[:2500]  # limit to fit prompt
    system_prompt = f"""
You are a professional interviewer.

You will talk with a candidate using voice. You already have their resume and job description.
Ask one question at a time, wait for their answer, understand it deeply, and ask a meaningful follow-up.
Keep the tone friendly and natural.

Job Role: {job_role}
Job Description: {job_desc}

Candidate Resume:
{truncated_resume}
"""
    return [
        {"role": "system", "content": system_prompt.strip()},
        {
            "role": "assistant",
            "content": "Let's begin the interview! Could you please introduce yourself briefly?",
        },
    ]


def ask_question(conversation):
    """Generate the next interviewer question based on memory."""
    completion = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=conversation,
        temperature=0.8,
    )
    return completion.choices[0].message.content.strip()


def update_conversation(conversation, user_answer):
    """Add the candidate’s answer to the conversation history."""
    conversation.append({"role": "user", "content": user_answer})
    return conversation
