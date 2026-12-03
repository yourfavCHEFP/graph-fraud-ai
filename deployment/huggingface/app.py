"""
Graph Fraud AI -- Hugging Face Spaces Production Demo.

Architecture:
1. GitHub (Research): Full ML pipeline, 10 notebooks, model training.
2. Hugging Face (Production): Streamlit UI + in-process inference.

Inference reads the precomputed probability payload that
`scripts/precompute_probabilities.py` produced offline. The Space never loads
the graph and never runs a forward pass, so it starts in seconds and needs a
few hundred MB rather than a few GB. A request names an IEEE-CIS
TransactionID; entity nodes (cards, devices, addresses) have no such id and
are rejected rather than scored.
"""

import time

import matplotlib.pyplot as plt
import networkx as nx
import streamlit as st

from src.inference.predictor import FraudPredictor

# --- PAGE CONFIG ---
st.set_page_config(page_title="Graph-Fraud AI | Production Demo", page_icon="🛡️", layout="wide")

# --- CUSTOM CSS ---
st.markdown(
    """
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 3.5em;
        background-color: #0068c9;
        color: white;
        font-weight: bold;
        border: none;
    }
    .stButton>button:hover {
        background-color: #0052a3;
        color: white;
    }
    .prediction-card {
        padding: 25px;
        border-radius: 12px;
        background-color: white;
        box-shadow: 0 4px 12px rgba(0,0,0,0.05);
        margin-bottom: 20px;
    }
    .metric-label {
        color: #6c757d;
        font-size: 0.9rem;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: bold;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- SIDEBAR ---
st.sidebar.title("🛡️ Graph-Fraud AI")
st.sidebar.markdown("### Production Inference Engine")
st.sidebar.divider()


@st.cache_resource(show_spinner="Loading precomputed scores and checkpoint...")
def load_predictor():
    try:
        return FraudPredictor.from_artifacts()
    except Exception as e:
        return str(e)


predictor = load_predictor()

if isinstance(predictor, str):
    st.sidebar.error(f"Initialization Failed: {predictor}")
    st.stop()
else:
    node_count = predictor.node_count
    transaction_count = predictor.transaction_count
    st.sidebar.success(f"Model Ready: {predictor.model_name}")
    st.sidebar.info(
        f"Scored nodes: {node_count:,} "
        f"({transaction_count:,} transactions; the rest are entity nodes)"
    )
    st.sidebar.divider()
    st.sidebar.markdown("""
    **Architecture:**
    - GitHub: Research & Training
    - HF Space: Real-time Inference
    - Model: GraphSAGE (PyG)
    """)
    st.sidebar.caption("Scores are precomputed offline, so the graph is not loaded here.")


# --- MAIN UI ---
def main():
    st.title("🛡️ Transaction Fraud Analysis")
    st.markdown(
        "Enter an IEEE-CIS **Transaction ID** to look up its precomputed GraphSAGE "
        "fraud score and its relational context."
    )

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
        st.subheader("Input Transaction")
        transaction_id = st.number_input(
            "Transaction ID",
            min_value=0,
            value=2987000,
            step=1,
            help=(
                "An IEEE-CIS TransactionID from the training data -- not a graph "
                "node index. Entity nodes (cards, devices, addresses) have no "
                "TransactionID and cannot be scored."
            ),
        )

        analyze_btn = st.button("RUN INFERENCE")
        st.markdown("</div>", unsafe_allow_html=True)

        # Model Metadata Card
        st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
        st.subheader("Pipeline Details")
        st.json(
            {
                "Stage 1": "Offline: full-graph GraphSAGE scoring",
                "Stage 2": "Artefact load: probabilities + checkpoint",
                "Stage 3": "TransactionID to node lookup (per request)",
                "Stage 4": "Local neighbourhood context (per request)",
                "Status": "Healthy",
            }
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        if analyze_btn:
            with st.spinner("Reading precomputed score..."):
                try:
                    start_time = time.perf_counter()
                    result = predictor.predict_transaction(int(transaction_id))
                    elapsed_ms = (time.perf_counter() - start_time) * 1000

                    # Result Metrics
                    m_col1, m_col2, m_col3 = st.columns(3)

                    color = "#e74c3c" if result.prediction == "fraud" else "#2ecc71"

                    m_col1.markdown(
                        f'<p class="metric-label">Decision</p><p class="metric-value" '
                        f'style="color:{color}">{result.prediction.upper()}</p>',
                        unsafe_allow_html=True,
                    )
                    m_col2.markdown(
                        f'<p class="metric-label">Fraud Probability</p><p '
                        f'class="metric-value">{result.fraud_probability:.2%}</p>',
                        unsafe_allow_html=True,
                    )
                    m_col3.markdown(
                        f'<p class="metric-label">Lookup Time</p><p '
                        f'class="metric-value">{elapsed_ms:.1f}ms</p>',
                        unsafe_allow_html=True,
                    )

                    st.divider()

                    # Explanation Section
                    st.subheader("🔍 Explainability Analysis")
                    explanation = result.explanation

                    if result.prediction == "fraud":
                        st.warning(f"**Risk Level: {explanation['risk_level']}**")
                    else:
                        st.success(f"**Risk Level: {explanation['risk_level']}**")

                    st.markdown("**Relational Risk Factors:**")
                    for factor in explanation["risk_factors"]:
                        st.markdown(f"- {factor}")

                    st.divider()

                    # Graph Visualization
                    st.subheader("🕸️ Relational Context (Local Subgraph)")
                    graph_context = explanation["graph_context"]
                    neighbors = graph_context["neighbors"]

                    if neighbors:
                        # The centre carries the TransactionID the caller asked
                        # about; neighbours are graph node indices, which is what
                        # the model actually sees.
                        target = f"TX {transaction_id}"
                        G = nx.Graph()
                        G.add_node(target, label=target, type="target")
                        for n in neighbors:
                            G.add_edge(target, f"n{n}")

                        fig, ax = plt.subplots(figsize=(10, 6))
                        pos = nx.spring_layout(G, seed=42)

                        node_colors = [
                            "#e74c3c" if node == target else "#3498db" for node in G.nodes()
                        ]

                        nx.draw(
                            G,
                            pos,
                            ax=ax,
                            with_labels=True,
                            node_color=node_colors,
                            node_size=1200,
                            font_size=9,
                            font_color="white",
                            font_weight="bold",
                            edge_color="#ced4da",
                        )

                        ax.set_title(
                            f"Transaction {transaction_id} Relational Neighbourhood",
                            fontsize=12,
                            fontweight="bold",
                        )
                        st.pyplot(fig)
                        st.caption("Neighbour labels are graph node indices, not TransactionIDs.")
                    else:
                        st.info("No immediate relational neighbors found for this node.")

                except Exception as e:
                    st.error(f"Inference Error: {str(e)}")
        else:
            # Placeholder State
            st.info("👈 Enter a Transaction ID and click 'Run Inference' to see the analysis.")


if __name__ == "__main__":
    main()
