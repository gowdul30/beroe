import streamlit as st
import json
import os
import sys
import pandas as pd
from pathlib import Path

# Add project root to path so imports work correctly
project_root = Path(__file__).resolve().parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src.db.seed_database import seed_database
from src.rag.market_data import get_market_collection
from src.graph.workflow import build_procurement_graph

# Load environment variables
from dotenv import load_dotenv
load_dotenv(project_root / ".env")

# Initialize components on startup
@st.cache_resource
def initialize_system():
    seed_database(force=True)
    get_market_collection()
    return build_procurement_graph()

# ── Streamlit App ────────────────────────────────────────────────────────────

st.set_page_config(page_title="Beroe Analytics Dashboard", layout="wide", page_icon="📊")

# Custom CSS for cleaner KPI cards
st.markdown("""
<style>
div[data-testid="metric-container"] {
    background-color: #f0f2f6;
    border: 1px solid #e0e4eb;
    padding: 5% 5% 5% 10%;
    border-radius: 5px;
    color: rgb(30, 103, 119);
    overflow-wrap: break-word;
}
</style>
""", unsafe_allow_html=True)

st.title("📊 Beroe Analytics Dashboard")
st.markdown("Command center for autonomous market intelligence and supplier risk synthesis.")

graph = initialize_system()

# ── Command Center ────────────────────────────────────────────────────────────
st.markdown("### 🔎 Sourcing Command Center")

with st.form(key="sourcing_form"):
    query = st.text_input("Enter your sourcing request:", placeholder="E.g., What is the forecasted price of lithium and are our suppliers compliant?")
    submit_button = st.form_submit_button(label="Generate Insights 🚀")

if submit_button and query:
    # Reset dashboard state for new query
    st.session_state.current_risk_data = {}
    st.session_state.current_gathered_data = []
    st.session_state.final_report = ""

    progress_container = st.container()
    with progress_container:
        with st.spinner("⚙️ Orchestrating analytical swarm..."):
            initial_state = {
                "sourcing_request": query, 
                "gathered_data": [],
                "risk_data": {},
                "episodic_context": "",
                "iteration_count": 0,
                "sourcing_report": "",
            }
            try:
                for update in graph.stream(initial_state, stream_mode="updates"):
                    for node_name, state_update in update.items():
                        st.info(f"🟢 **{node_name}** executed.")
                        
                        if state_update and isinstance(state_update, dict):
                            if "risk_data" in state_update:
                                st.session_state.current_risk_data = state_update["risk_data"]
                            if "gathered_data" in state_update:
                                current = st.session_state.get("current_gathered_data", [])
                                st.session_state.current_gathered_data = current + state_update["gathered_data"]
                            if "sourcing_report" in state_update:
                                st.session_state.final_report = state_update["sourcing_report"]
            except Exception as e:
                st.error(f"❌ **Orchestrator Error:** `{str(e)}`")
                st.stop()
            
            st.success("✅ Insights Generated Successfully.")


# ── Render Dashboard ─────────────────────────────────────────────────────────

if st.session_state.get("final_report"):
    st.markdown("---")
    
    # Calculate KPIs
    risk_data = st.session_state.get("current_risk_data", {})
    total_suppliers = len(risk_data)
    high_risk_count = sum(1 for data in risk_data.values() if data.get("is_high_risk"))
    low_risk_count = total_suppliers - high_risk_count
    
    # Render KPI Row
    col1, col2, col3 = st.columns(3)
    col1.metric("Suppliers Analyzed", total_suppliers)
    col2.metric("High-Risk Suppliers", high_risk_count, delta=f"{high_risk_count} Alert(s)" if high_risk_count > 0 else None, delta_color="inverse")
    col3.metric("Low-Risk Suppliers", low_risk_count, delta="Safe" if low_risk_count > 0 else None, delta_color="normal")
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Render Tabbed Interface
    tab1, tab2, tab3 = st.tabs(["📄 Executive Summary", "⚠️ Supplier Risk Hub", "🗄️ Intelligence Logs"])
    
    with tab1:
        st.markdown(st.session_state.final_report)
        
    with tab2:
        if risk_data:
            # Prepare DataFrame for chart
            chart_data = {"Supplier": [], "Financial Risk Score": []}
            for supplier, data in risk_data.items():
                chart_data["Supplier"].append(supplier)
                chart_data["Financial Risk Score"].append(data.get("financial_risk_score", 0))
            
            df = pd.DataFrame(chart_data).set_index("Supplier")
            
            st.markdown("#### Financial Risk Scores")
            st.bar_chart(df, height=300)
            
            st.markdown("#### Detailed Compliance Metrics")
            for supplier, data in risk_data.items():
                color = "🔴 High Risk" if data.get("is_high_risk") else "🟢 Low Risk"
                if data.get("is_high_risk"):
                    st.error(f"**{supplier}** - {color}")
                else:
                    st.success(f"**{supplier}** - {color}")
                
                # Format a nice sub-metric line
                st.caption(
                    f"**Category:** {data.get('category', 'Unknown')} | "
                    f"**ESG Compliance:** {data.get('esg_compliance', 'Unknown')} | "
                    f"**Operational Risk:** {data.get('operational_risk', 'Unknown')} | "
                    f"**Last Audit:** {data.get('last_audit_date', 'Unknown')}"
                )
        else:
            st.info("No suppliers were identified or queried in this run.")
            
    with tab3:
        gathered = st.session_state.get("current_gathered_data", [])
        if gathered:
            for item in gathered:
                with st.expander("Raw Agent Output Log"):
                    st.markdown(item)
        else:
            st.info("No market intelligence logs generated.")
