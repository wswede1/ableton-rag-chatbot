"""Streamlit frontend for the Ableton RAG chatbot."""

import os
import sys
from pathlib import Path

import httpx
import streamlit as st

# Add parent directory to path for imports when running directly
sys.path.insert(0, str(Path(__file__).parent.parent))

# Configuration
API_URL = os.environ.get("API_URL", "http://localhost:8000")

# Page configuration
st.set_page_config(
    page_title="Ableton Live 12 Assistant",
    page_icon="🎹",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown(
    """
<style>
    .stApp {
        max-width: 1200px;
        margin: 0 auto;
    }
    .source-card {
        background-color: #f0f2f6;
        border-radius: 8px;
        padding: 12px;
        margin: 8px 0;
    }
    .source-header {
        font-weight: bold;
        color: #0066cc;
    }
    .relevance-badge {
        background-color: #00cc66;
        color: white;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.8em;
    }
</style>
""",
    unsafe_allow_html=True,
)


def check_api_health() -> dict | None:
    """Check if the API is healthy."""
    try:
        response = httpx.get(f"{API_URL}/health", timeout=5.0)
        if response.status_code == 200:
            return response.json()
    except Exception:
        pass
    return None


def send_message(message: str) -> dict | None:
    """Send a message to the API and get response."""
    try:
        response = httpx.post(
            f"{API_URL}/chat",
            json={"message": message, "include_sources": True},
            timeout=60.0,  # Longer timeout for LLM response
        )
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API error: {response.status_code} - {response.text}")
    except httpx.TimeoutException:
        st.error("Request timed out. The API might be processing a large request.")
    except httpx.ConnectError:
        st.error(f"Could not connect to API at {API_URL}. Is the backend running?")
    except Exception as e:
        st.error(f"Error: {str(e)}")
    return None


def render_sources(sources: list[dict]) -> None:
    """Render source citations."""
    if not sources:
        return

    with st.expander("📚 Sources", expanded=False):
        for i, source in enumerate(sources, 1):
            col1, col2 = st.columns([4, 1])

            with col1:
                # Header with chapter/section info
                header_parts = []
                if source.get("chapter"):
                    header_parts.append(source["chapter"])
                if source.get("section"):
                    header_parts.append(source["section"])

                if header_parts:
                    st.markdown(f"**{i}. {' > '.join(header_parts)}**")
                else:
                    st.markdown(f"**{i}. Source**")

                # Page number
                if source.get("page_number"):
                    st.caption(f"📄 Page {source['page_number']}")

                # Text snippet
                if source.get("text_snippet"):
                    st.markdown(
                        f"<div style='font-size: 0.9em; color: #666;'>{source['text_snippet']}</div>",
                        unsafe_allow_html=True,
                    )

            with col2:
                # Relevance score
                score = source.get("relevance_score", 0)
                if score > 0:
                    color = "#00cc66" if score > 0.7 else "#ffaa00" if score > 0.5 else "#ff6666"
                    st.markdown(
                        f"<span style='background-color: {color}; color: white; "
                        f"padding: 4px 8px; border-radius: 12px; font-size: 0.8em;'>"
                        f"{score:.0%}</span>",
                        unsafe_allow_html=True,
                    )

            st.divider()


def main():
    # Sidebar
    with st.sidebar:
        st.title("🎹 Ableton Assistant")
        st.markdown("Ask anything about **Ableton Live 12**")

        st.divider()

        # API health status
        health = check_api_health()
        if health and health.get("status") == "healthy":
            st.success("✅ API Connected")
            st.caption(f"📊 {health.get('vectors_count', 0):,} vectors indexed")
            st.caption(f"🤖 Model: {health.get('llm_model', 'unknown')}")
        else:
            st.error("❌ API Disconnected")
            st.caption("Make sure the backend is running:")
            st.code("uv run uvicorn src.api.main:app --reload")

        st.divider()

        # Example questions
        st.markdown("### 💡 Try asking:")
        example_questions = [
            "How do I set up sidechain compression?",
            "What are warp modes and when should I use each?",
            "How do I create a drum rack?",
            "What's the difference between Session and Arrangement view?",
            "How do I automate parameters?",
        ]
        for q in example_questions:
            if st.button(q, key=f"example_{q}", use_container_width=True):
                st.session_state.example_question = q

        st.divider()

        # Clear chat button
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # Main chat area
    st.title("Ableton Live 12 Assistant")
    st.markdown("Ask any question about Ableton Live 12 and get answers from the official manual.")

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and "sources" in message:
                render_sources(message["sources"])

    # Handle example question from sidebar
    if "example_question" in st.session_state:
        prompt = st.session_state.example_question
        del st.session_state.example_question
    else:
        prompt = st.chat_input("Ask a question about Ableton Live 12...")

    # Process user input
    if prompt:
        # Add user message to history
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get and display assistant response
        with st.chat_message("assistant"):
            with st.spinner("Searching the manual..."):
                response = send_message(prompt)

            if response:
                st.markdown(response["answer"])
                render_sources(response.get("sources", []))

                # Add assistant message to history
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response["answer"],
                        "sources": response.get("sources", []),
                    }
                )
            else:
                error_msg = "Sorry, I couldn't process your question. Please check the API connection."
                st.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg}
                )


if __name__ == "__main__":
    main()
