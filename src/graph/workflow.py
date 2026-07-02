"""
Workflow Graph Assembly
========================
Assembles the full LangGraph StateGraph for the Beroe orchestrator.

Graph topology:
  START -> inject_episodic_context
        -> [conditional: route_after_entry]
             ├─ intelligence_agent -> [conditional: route_after_intelligence]
             │       ├─ risk_agent -> ...
             │       └─ sourcing_manager
             └─ risk_agent -> [conditional: route_after_risk]
                     ├─ intelligence_agent -> ...
                     └─ sourcing_manager
        -> sourcing_manager -> store_episodic_memory -> END
"""

from __future__ import annotations

import logging

from langgraph.graph import StateGraph, START, END

from src.state import ProcurementState
from src.memory.episodic import inject_episodic_context, store_episodic_memory
from src.nodes.intelligence_agent import intelligence_agent_node
from src.nodes.risk_agent import risk_agent_node
from src.nodes.sourcing_manager import sourcing_manager_node
from src.graph.router import (
    route_after_entry,
    route_after_intelligence,
    route_after_risk,
)

logger = logging.getLogger(__name__)


def build_procurement_graph() -> StateGraph:
    """
    Constructs and compiles the Beroe orchestrator graph.

    Returns:
        A compiled LangGraph runnable.
    """
    logger.info("[Graph] Building Beroe orchestrator workflow...")

    graph = StateGraph(ProcurementState)

    # ── Register Nodes ────────────────────────────────────────────────────
    graph.add_node("inject_memory", inject_episodic_context)
    graph.add_node("intelligence_agent", intelligence_agent_node)
    graph.add_node("risk_agent", risk_agent_node)
    graph.add_node("sourcing_manager", sourcing_manager_node)
    graph.add_node("store_memory", store_episodic_memory)

    # ── Entry Edge ────────────────────────────────────────────────────────
    graph.add_edge(START, "inject_memory")

    # ── Conditional: After memory injection -> first agent ─────────────────
    graph.add_conditional_edges(
        "inject_memory",
        route_after_entry,
        {
            "intelligence_agent": "intelligence_agent",
            "risk_agent": "risk_agent",
        },
    )

    # ── Conditional: After intelligence -> risk or manager ──────────────
    graph.add_conditional_edges(
        "intelligence_agent",
        route_after_intelligence,
        {
            "risk_agent": "risk_agent",
            "sourcing_manager": "sourcing_manager",
        },
    )

    # ── Conditional: After risk check -> intelligence or manager ────────
    graph.add_conditional_edges(
        "risk_agent",
        route_after_risk,
        {
            "intelligence_agent": "intelligence_agent",
            "sourcing_manager": "sourcing_manager",
        },
    )

    # ── Terminal Edges ────────────────────────────────────────────────────
    graph.add_edge("sourcing_manager", "store_memory")
    graph.add_edge("store_memory", END)

    # ── Compile ───────────────────────────────────────────────────────────
    compiled = graph.compile()
    logger.info("[Graph] Workflow compiled successfully.")

    return compiled
