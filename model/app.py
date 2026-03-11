import streamlit as st
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
import torch
from threading import Thread
from config import MODEL_NAME, SYSTEM_PROMPT 

# --- 1. LOAD MODEL & TOKENIZER ---
@st.cache_resource
def load_slm():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, 
        torch_dtype="auto", 
        device_map="auto"
    )
    return tokenizer, model

tokenizer, model = load_slm()

# --- 2. SIDEBAR & UI SETUP ---
st.set_page_config(page_title="Greeai", page_icon="🤖")

st.title("Greeai Smart Assistant")
st.caption(f"Status: Online")

# Initialize Session State for Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display persistent Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]): 
        st.markdown(msg["content"])

# --- 3. CHAT LOGIC ---
if prompt := st.chat_input("Message Greeai..."):
    # Append User Message to State
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"): 
        st.markdown(prompt)

    # Generate Assistant Response with Streaming
    with st.chat_message("assistant"):
        # Build the conversation context (History)
        # We include the System Prompt + Last 10 messages for memory
        full_context = [{"role": "system", "content": SYSTEM_PROMPT}]
        full_context.extend(st.session_state.messages[-10:])
        
        # Prepare inputs using the model's chat template
        text = tokenizer.apply_chat_template(full_context, tokenize=False, add_generation_prompt=True)
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

        # Setup Streaming
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        
        generation_kwargs = dict(
            **model_inputs,
            streamer=streamer,
            max_new_tokens=512,
            temperature=0.4,
            do_sample=True 
        )

        # Run generation in background thread
        thread = Thread(target=model.generate, kwargs=generation_kwargs)
        thread.start()

        # Stream the response to the UI
        placeholder = st.empty()
        full_response = ""
        
        for new_text in streamer:
            full_response += new_text
            placeholder.markdown(full_response + "▌") 
        
        placeholder.markdown(full_response) 

    # Save final assistant response to state
    st.session_state.messages.append({"role": "assistant", "content": full_response})