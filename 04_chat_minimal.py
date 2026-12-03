

import streamlit as st

from llm_client import stream

st.title("Minimal chat")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "system", "content": "You are a concise assistant."}
    ]

# 1. render the history (skip the system prompt)
for m in st.session_state.messages:
    if m["role"] != "system":
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

# 2. read the new user message
if prompt := st.chat_input("Ask something"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 3. stream the answer and keep it
    with st.chat_message("assistant"):
        answer = st.write_stream(stream(st.session_state.messages, provider="gemini"))
    st.session_state.messages.append({"role": "assistant", "content": answer})
