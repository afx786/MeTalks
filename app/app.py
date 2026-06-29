import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from pathlib import Path

# ----------------------------
# Page config
# ----------------------------
st.set_page_config(
    page_title="MeTalks",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ----------------------------
# Custom CSS (NO EMOJIS)
# ----------------------------
st.markdown("""
<style>
.stApp {
    background-color: #0f172a;
}

h1, h2, h3, p, label {
    color: #e5e7eb;
}

input {
    background-color: #020617 !important;
    color: #e5e7eb !important;
    border-radius: 8px !important;
}

.stButton>button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    padding: 0.5em 1.5em;
    border: none;
}

.stButton>button:hover {
    background-color: #1d4ed8;
}

.chat-bubble-user {
    background-color: #020617;
    color: #e5e7eb;
    padding: 12px;
    border-radius: 10px;
    margin-top: 10px;
}

.chat-bubble-friend {
    background-color: #1e293b;
    color: #e5e7eb;
    padding: 12px;
    border-radius: 10px;
    margin-top: 10px;
}
</style>
""", unsafe_allow_html=True)

# ----------------------------
# Load model (cached)
# ----------------------------
MODEL_PATH = Path(__file__).parent.parent / "final_model"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        local_files_only=True
    )
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

# ----------------------------
# Reply generation
# ----------------------------
def generate_reply(friend_message, language="english"):
    if language == "english":
        instruction = (
            "Reply strictly in English. "
            "Use short, casual sentences."
        )
    else:
        instruction = (
            "Reply casually in Hinglish like a WhatsApp chat."
        )

    prompt = (
        instruction + "\n"
        f"<friend>: {friend_message}\n"
        "<you>:"
    )

    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=25,
            temperature=0.6,
            top_p=0.85,
            repetition_penalty=1.3,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id
        )

    decoded = tokenizer.decode(output[0], skip_special_tokens=False)

    reply = decoded.split("<you>:")[-1]
    reply = reply.split("<friend>:")[0]
    reply = reply.split("\n")[0]
    reply = reply.replace("<eos>", "").strip(" :")

    return reply

# ----------------------------
# Sidebar
# ----------------------------
with st.sidebar:
    st.markdown("### Settings")
    language = st.radio(
        "Reply language",
        ["english", "hinglish"]
    )

# ----------------------------
# Main UI
# ----------------------------
st.markdown("## MeTalks")
st.markdown(
    "<p style='color:#9ca3af;'>A personalized chatbot trained on my WhatsApp conversations</p>",
    unsafe_allow_html=True
)

friend_message = st.text_input(
    "Friend's message",
    placeholder="Type a message..."
)

if st.button("Generate reply"):
    if friend_message.strip() == "":
        st.warning("Please enter a message.")
    else:
        reply = generate_reply(friend_message, language)

        st.markdown(
            f"<div class='chat-bubble-friend'><b>Friend:</b> {friend_message}</div>",
            unsafe_allow_html=True
        )

        st.markdown(
            f"<div class='chat-bubble-user'><b>You:</b> {reply}</div>",
            unsafe_allow_html=True
        )
