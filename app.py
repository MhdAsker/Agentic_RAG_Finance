import streamlit as st
from src.agent import build_workflow
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Financial Analyst Agent", page_icon="📈", layout="centered")

st.title("📈 Agentic RAG: Financial Analyst")
st.markdown("Ask me anything about Apple's 2023 10-K, or current news regarding the stock!")

# Initialize chat history and the LangGraph app in session state so it persists
if "messages" not in st.session_state:
    st.session_state.messages = []
    
if "agent_app" not in st.session_state:
    st.session_state.agent_app = build_workflow()

# Display historical chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        
# A dictionary mapping LangGraph node names to human-readable UI status strings
NODE_TO_STATUS = {
    "retrieve": "📚 Searching FAISS Vector Store for internal documents...",
    "grade_documents": "🔬 Evaluating retrieved documents for relevance...",
    "web_search": "🌍 Searching DuckDuckGo for live info...",
    "generate": "🤖 Synthesizing answer and using tools (Calculator, etc.)..."
}

# Chat input
if prompt := st.chat_input("E.g., What was Apple's gross margin in 2023?"):
    # Immediately render the user's prompt
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Render the assistant's response placeholder
    with st.chat_message("assistant"):
        # We use a status container to show the agent's thought process live
        with st.status("Agent is thinking...", expanded=True) as status:
            app = st.session_state.agent_app
            final_generation = ""
            
            # Stream events from LangGraph
            # .stream() yields a dictionary of the node name mapped to its output state
            for output in app.stream({"question": prompt}):
                for node_name, state_chunk in output.items():
                    # Update the UI with a bullet point for what the agent just did
                    ui_status_text = NODE_TO_STATUS.get(node_name, f"Entering node: {node_name}...")
                    st.write(f"- {ui_status_text}")
                    
                    # Capture the final generation if it exists in this chunk
                    if "generation" in state_chunk:
                        final_generation = state_chunk["generation"]
            
            status.update(label="Finished processing!", state="complete", expanded=False)
        
        # Once the stream is done and the status box collapses, render the final answer
        st.markdown(final_generation)
        st.session_state.messages.append({"role": "assistant", "content": final_generation})
