import streamlit as st

from rag import RAG

st.title("College FAQ Chatbot")


@st.cache_resource
def get_rag():
    return RAG("data/faq.csv")


def show(message):
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved sources"):
                for n, h in enumerate(message["sources"], 1):
                    st.caption(f"[{n}] row {h['row']} | similarity {h['score']:.2f}")
                    st.text(h["text"])


rag = get_rag()
history = st.session_state.setdefault("history", [])
for message in history:
    show(message)

if question := st.chat_input("Ask a question"):
    history.append({"role": "user", "content": question})
    show(history[-1])
    try:
        text, hits = rag.answer(question)
    except Exception as error:
        st.error(f"Could not generate an answer: {error}")
    else:
        history.append({"role": "assistant", "content": text, "sources": hits})
        show(history[-1])
