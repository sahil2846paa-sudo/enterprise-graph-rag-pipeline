import tempfile
import requests
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

st.set_page_config(page_title="Enterprise Graph-RAG", layout="wide")

st.title("🌐 Enterprise Graph-RAG Dashboard")

# --- Session State Initialization ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Keep track of submitted prompt to trigger via sidebar buttons or graph inspector
if "active_prompt" not in st.session_state:
    st.session_state.active_prompt = None

# --- Sidebar Configuration & Ingestion ---
st.sidebar.header("Settings")
api_url = st.sidebar.text_input("FastAPI Base URL", value="http://127.0.0.1:8000")

st.sidebar.divider()
st.sidebar.header("📄 Ingest Document")
uploaded_file = st.sidebar.file_uploader("Upload a PDF file", type=["pdf"])

if st.sidebar.button("Upload & Ingest", use_container_width=True):
    if uploaded_file is not None:
        with st.spinner("Processing PDF and updating databases..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                response = requests.post(f"{api_url}/ingest", files=files, timeout=180)
                
                if response.status_code == 200:
                    st.sidebar.success(f"Successfully ingested: {uploaded_file.name}")
                else:
                    st.sidebar.error(f"Ingestion failed ({response.status_code}): {response.text}")
            except Exception as e:
                st.sidebar.error(f"Failed to connect to backend: {e}")
    else:
        st.sidebar.warning("Please select a PDF file first.")

st.sidebar.divider()
if st.sidebar.button("Clear Chat History", use_container_width=True):
    st.session_state.messages = []
    st.session_state.active_prompt = None
    st.rerun()

# --- Sidebar: Recent Questions Quick-Access ---
user_questions = [m["content"] for m in st.session_state.messages if m["role"] == "user"]
# Deduplicate while preserving order
unique_questions = list(dict.fromkeys(user_questions))

if unique_questions:
    st.sidebar.subheader("📌 Recent Questions")
    for idx, q in enumerate(unique_questions):
        label = f"💬 {q[:28]}..." if len(q) > 28 else f"💬 {q}"
        if st.sidebar.button(label, key=f"recent_q_{idx}", use_container_width=True):
            st.session_state.active_prompt = q
            st.rerun()

# --- Main Interface Tabs ---
tab1, tab2 = st.tabs(["💬 Chat Assistant", "🕸️ Knowledge Graph Explorer"])

# ==========================================
# TAB 1: Multi-Turn Chat Assistant
# ==========================================
with tab1:
    st.markdown("Query your enterprise knowledge graph and vector context with multi-turn chat.")

    # Display Conversation History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "context" in msg and msg["context"]:
                with st.expander("🔍 View Retrieved Context"):
                    st.write(msg["context"])

    # Multi-Turn Streaming Generator Function
    def generate_response_stream(prompt_text: str):
        """Sends prompt + previous chat history to FastAPI for multi-turn context."""
        chat_history = [
            {"role": m["role"], "content": m["content"]} 
            for m in st.session_state.messages[:-1]
        ]

        payload = {
            "query": prompt_text,
            "history": chat_history,
            "top_k": 3
        }

        try:
            response = requests.post(
                f"{api_url}/query-stream",
                json=payload,
                stream=True,
                timeout=180
            )
            if response.status_code == 200:
                for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
                    if chunk:
                        yield chunk
            else:
                yield f"Error ({response.status_code}): {response.text}"
        except Exception as e:
            yield f"Failed to connect to FastAPI backend: {e}"

    # Capture User Input (Chat Input OR Sidebar/Graph Node Trigger)
    chat_input_val = st.chat_input("Ask a question about your documents...")
    prompt_to_process = chat_input_val or st.session_state.active_prompt

    if prompt_to_process:
        # Reset active prompt flag
        st.session_state.active_prompt = None

        # Save and display user message
        st.session_state.messages.append({"role": "user", "content": prompt_to_process})
        with st.chat_message("user"):
            st.markdown(prompt_to_process)

        # Render streaming assistant response with history context
        with st.chat_message("assistant"):
            answer_text = st.write_stream(generate_response_stream(prompt_to_process))

        # Save completed response to session history
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer_text
        })
        st.rerun()

# ==========================================
# TAB 2: Interactive PyVis Graph Explorer
# ==========================================
with tab2:
    st.header("🕸️ Extracted Entity Relationships")
    st.markdown("Explore entity nodes and 1-hop relationship triples stored in NetworkX.")

    if st.button("🔄 Refresh Graph View", use_container_width=True):
        st.rerun()

    try:
        res = requests.get(f"{api_url}/graph-data", timeout=10)
        if res.status_code == 200:
            graph_data = res.json()
            nodes = graph_data.get("nodes", [])
            edges = graph_data.get("edges", [])

            if nodes:
                # Extract entity labels for selector dropdown
                node_list = [n["label"] for n in nodes]

                col1, col2 = st.columns([2, 1])

                with col2:
                    st.subheader("🎯 Node Inspector")
                    selected_node = st.selectbox(
                        "Select an entity to inspect:",
                        options=["-- Choose an Entity --"] + node_list,
                        index=0
                    )

                    if selected_node and selected_node != "-- Choose an Entity --":
                        st.info(f"**Selected Node**: {selected_node}")

                        # Retrieve 1-hop connected triples
                        connected_edges = [
                            e for e in edges if e["from"] == selected_node or e["to"] == selected_node
                        ]

                        if connected_edges:
                            st.write("**Connected Relationships:**")
                            for edge in connected_edges:
                                st.caption(f"• `{edge['from']}` → *{edge['label']}* → `{edge['to']}`")
                        else:
                            st.write("No direct relationships found.")

                        # Ask Assistant Trigger Button
                        if st.button(f"💬 Ask Assistant about '{selected_node}'", use_container_width=True):
                            st.session_state.active_prompt = f"Tell me everything about {selected_node} based on the document."
                            st.rerun()

                with col1:
                    net = Network(height="600px", width="100%", bgcolor="#1e1e1e", font_color="white", directed=True)

                    for n in nodes:
                        is_selected = (selected_node == n["label"]) if 'selected_node' in locals() else False
                        node_color = "#FF9800" if is_selected else "#4CAF50"
                        node_size = 30 if is_selected else 20

                        net.add_node(
                            n["id"],
                            label=n["label"],
                            color=node_color,
                            size=node_size,
                            font={"size": 14, "color": "#FFFFFF"}
                        )

                    for e in edges:
                        net.add_edge(
                            e["from"],
                            e["to"],
                            title=e["label"],
                            label=e["label"],
                            font={"size": 10, "color": "#FFCC00", "align": "middle"},
                            arrows="to"
                        )

                    net.set_options(""" var options = {"physics":{"barnesHut":{"gravitationalConstant": -8000, "centralGravity": 0.3, "springLength": 150, "springConstant": 0.04}, "minVelocity": 0.75}, "edges":{ "smooth":{"type": "continuous"} } } """)

                    with tempfile.NamedTemporaryFile(delete=False, suffix=".html") as tmp_file:
                        net.save_graph(tmp_file.name)
                        with open(tmp_file.name, "r", encoding="utf-8") as f:
                            html_content = f.read()

                    components.html(html_content, height=620)
            else:
                st.info("No nodes in the Knowledge Graph yet. Upload and ingest a PDF to populate the graph!")
        else:
            st.error(f"Failed to fetch graph data ({res.status_code}): {res.text}")
    except Exception as e:
        st.error(f"Could not connect to FastAPI backend graph endpoint: {e}")