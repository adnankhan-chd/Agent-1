import os

os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["OTEL_SDK_DISABLED"] = "true"

import streamlit as st
from research_agent import run_research

st.set_page_config(page_title="AI Research Agent", page_icon="🔎")
st.title("🔎 AI Research Agent")
st.caption("CrewAI + Groq + DuckDuckGo")

# Key comes from Streamlit secrets; the sidebar is a fallback.
api_key = st.secrets.get("GROQ_API_KEY", "")
if not api_key:
    api_key = st.sidebar.text_input("Groq API Key", type="password")

topic = st.text_input("Research topic", placeholder="e.g. Solid-state batteries in 2026")

if st.button("Generate report", type="primary"):
    if not api_key:
        st.error("Please add your Groq API key.")
    elif not topic.strip():
        st.warning("Please enter a topic.")
    else:
        with st.spinner("Researching... this can take 1-2 minutes"):
            try:
                report = run_research(topic.strip(), api_key)
                st.session_state["report"] = report
            except Exception as e:
                st.error(f"Something went wrong: {e}")

if "report" in st.session_state:
    st.markdown(st.session_state["report"])
    st.download_button(
        "Download report (.md)",
        st.session_state["report"],
        file_name="report.md",
        mime="text/markdown",
    )
